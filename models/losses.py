from typing import Any, Tuple, Dict, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from models.trajectory_loss import trajectory_ranking_loss


IGNORE_LABEL_ID = -100


def s(x, epsilon=1e-30):
    return torch.where(
        x<0,
        1/(1-x+ epsilon),
        x + 1
    )


def log_stablemax(x, dim=-1):
    s_x = s(x)
    return torch.log(s_x/torch.sum(s_x, dim=dim, keepdim=True))


def stablemax_cross_entropy(logits, labels, ignore_index: int = -100):
    logprobs = log_stablemax(logits.to(torch.float64), dim=-1)

    valid_mask = labels != ignore_index
    transformed_labels = torch.where(valid_mask, labels, 0)
    prediction_logprobs = torch.gather(logprobs, index=transformed_labels.to(torch.long).unsqueeze(-1), dim=-1).squeeze(-1)

    return -torch.where(valid_mask, prediction_logprobs, 0)


def softmax_cross_entropy(logits, labels, ignore_index: int = -100):
    # Cast logits to f32
    # Flatten logits
    return F.cross_entropy(logits.to(torch.float32).view(-1, logits.shape[-1]), labels.to(torch.long).view(-1), ignore_index=ignore_index, reduction="none").view(labels.shape)


class HLLossHead(nn.Module):
    """R8a: TRM-recipe loss head for the H/L hierarchical model (urm_hl@HLModel).

    Training: forward(batch, carry=...) runs ONE supervision step (full backprop
    through all fL/fH evals within the step) and returns a DETACHED (h, l) carry.
    pretrain.train_batch_hl loops n_sup times, with backward + optimizer step per
    call (TRM deep supervision). Loss per step: CE on the single decode + Q-halt
    BCE (halt-only, no continue loss). No Q-halt early exit — compute is
    deterministic; the halt loss is trained but never gates execution.

    Eval: forward(batch) runs all n_sup supervision steps under the caller's
    no_grad, logging per-supervision-step exact accuracy (step_k_*) and Q-halt
    stopping metrics across the n_sup decodes.
    """
    is_hl = True

    def __init__(self, model: nn.Module, loss_type: str):
        super().__init__()
        self.model = model
        self.loss_fn = globals()[loss_type]
        self.n_sup = model.config.n_sup
        self.detach_carry = getattr(model.config, "hl_detach_carry", True)
        self.gram_enabled = getattr(model.config, "gram_enabled", False)
        self.current_step = 0

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        return_keys: Sequence[str] = (),
        carry: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[Any, torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor], torch.Tensor]:
        labels = batch["labels"]
        mask = labels != IGNORE_LABEL_ID
        loss_counts = mask.sum(-1)
        loss_divisor = loss_counts.clamp_min(1).unsqueeze(-1)
        valid = loss_counts > 0
        B = labels.shape[0]
        device = labels.device

        input_embeddings = self.model.input_embeddings(batch)

        if self.training:
            h, l = carry if carry is not None else self.model.initial_state(B)
            # R8c: pass labels so terminal GRAM draws from the posterior (training).
            # kl is None unless gram_enabled (then it's the terminal KL(q||p)).
            h, l, logits, q_logits, kl = self.model.forward_supervision_step(
                h, l, input_embeddings, labels=labels
            )

            recon_loss = (self.loss_fn(logits, labels, ignore_index=IGNORE_LABEL_ID) / loss_divisor).sum()
            with torch.no_grad():
                preds = torch.argmax(logits.detach(), dim=-1)
                tok_correct = mask & (preds == labels)
                seq_correct = tok_correct.sum(-1) == loss_counts
            qhalt_loss = F.binary_cross_entropy_with_logits(
                q_logits, seq_correct.to(q_logits.dtype), reduction="sum"
            )
            total_loss = recon_loss + 0.5 * qhalt_loss

            # R8c: terminal GRAM KL with linear warmup (per-supervision-step KL).
            gram_kl_val = None
            if kl is not None:
                cfg = self.model.config
                effective_beta = cfg.gram_beta
                if cfg.gram_kl_warmup_steps > 0:
                    effective_beta = cfg.gram_beta * min(1.0, self.current_step / cfg.gram_kl_warmup_steps)
                total_loss = total_loss + effective_beta * (kl * B)
                gram_kl_val = kl.detach()

            with torch.no_grad():
                metrics = {
                    "count": valid.sum(),
                    "accuracy": torch.where(valid, (tok_correct.to(torch.float32) / loss_divisor).sum(-1), 0).sum(),
                    "exact_accuracy": (valid & seq_correct).sum(),
                    "reconstruction_loss": recon_loss.detach(),
                    "q_halt_loss": qhalt_loss.detach(),
                    "q_halt_accuracy": (valid & ((q_logits >= 0) == seq_correct)).sum(),
                }
                if gram_kl_val is not None:
                    metrics["gram_kl"] = gram_kl_val * valid.sum()

            # TRM recipe detaches the carry between supervision steps (per-step
            # backward in train_batch_hl). R8b-e (hl_detach_carry=False) keeps the
            # graph so the caller can backward once through all n_sup steps.
            carry_out = (h.detach(), l.detach()) if self.detach_carry else (h, l)
            return carry_out, total_loss, metrics, {}, torch.tensor(True, device=device)

        # --- Eval: run all n_sup supervision steps ---
        # Single-shot metrics use the DETERMINISTIC decode (the mode), comparable
        # to R8a. GRAM diversity is measured separately via forward_gram_samples.
        N = self.n_sup
        h, l = self.model.initial_state(B)
        all_logits, all_q_logits, all_h = [], [], []
        for _ in range(N):
            h, l, logits, q_logits, _ = self.model.forward_supervision_step(
                h, l, input_embeddings, deterministic=True
            )
            all_logits.append(logits)
            all_q_logits.append(q_logits)
            all_h.append(h)

        final_logits = all_logits[-1]
        recon_loss = (self.loss_fn(final_logits, labels, ignore_index=IGNORE_LABEL_ID) / loss_divisor).sum()
        final_preds = torch.argmax(final_logits, dim=-1)
        final_correct = mask & (final_preds == labels)
        final_seq_correct = final_correct.sum(-1) == loss_counts
        qhalt_loss = F.binary_cross_entropy_with_logits(
            all_q_logits[-1], final_seq_correct.to(all_q_logits[-1].dtype), reduction="sum"
        )
        total_loss = recon_loss + 0.5 * qhalt_loss

        metrics = {
            "count": valid.sum(),
            "accuracy": torch.where(valid, (final_correct.to(torch.float32) / loss_divisor).sum(-1), 0).sum(),
            "exact_accuracy": (valid & final_seq_correct).sum(),
            "reconstruction_loss": recon_loss,
            "q_halt_loss": qhalt_loss,
            "q_halt_accuracy": (valid & ((all_q_logits[-1] >= 0) == final_seq_correct)).sum(),
        }

        # Per-supervision-step metrics (step_k_* names mirror the single-module
        # dashboards; here "step" = supervision step, k in 1..n_sup)
        step_exact_cols = []
        for t in range(N):
            step_preds_t = torch.argmax(all_logits[t], dim=-1)
            step_tok_correct = mask & (step_preds_t == labels)
            step_seq_correct = step_tok_correct.sum(-1) == loss_counts
            step_exact_cols.append(step_seq_correct)
            metrics[f"step_{t+1}_accuracy"] = torch.where(
                valid, (step_tok_correct.to(torch.float32) / loss_divisor).sum(-1), 0
            ).sum()
            metrics[f"step_{t+1}_exact_accuracy"] = (valid & step_seq_correct).sum()
            if t > 0:
                # Per-position L2 delta of h between supervision steps, summed
                # over batch (pretrain's /count yields the per-sample mean)
                metrics[f"step_{t+1}_delta_norm"] = (
                    (all_h[t] - all_h[t - 1]).norm(dim=-1).mean(dim=-1).sum()
                )

        # Q-halt stopping across the n_sup decodes (secondary metric)
        q_preds = torch.stack(all_q_logits, dim=1)  # [B, N]
        q_halt_mask = q_preds >= 0
        step_exact = torch.stack(step_exact_cols, dim=1)  # [B, N]
        q_any_halt = q_halt_mask.any(dim=1)
        q_first_halt = torch.where(
            q_any_halt,
            q_halt_mask.to(torch.float32).argmax(dim=1) + 1,
            torch.full((B,), N, device=device, dtype=torch.float32),
        )
        metrics["qhalt_stop_step"] = torch.where(valid, q_first_halt, 0).sum()
        q_stop_idx = (q_first_halt - 1).long().clamp(0, N - 1)
        q_stop_correct = step_exact.gather(1, q_stop_idx.unsqueeze(1)).squeeze(1)
        metrics["qhalt_stop_accuracy"] = (valid & q_stop_correct).sum()

        # --- R8c: terminal-GRAM multi-trajectory eval metrics ---
        # Separate path: M prior-sampled terminal decodes off the converged slow
        # state. Mirrors EnergyLossHead's GRAM block (perturbation-only diversity).
        if self.gram_enabled:
            cfg = self.model.config
            # Prior sigma: average exp(0.5*logvar_p) on the converged slow state.
            pooled = all_h[-1].mean(dim=1)
            _, logvar_p = self.model._gram_split(self.model.gram_prior_mlp(pooled))
            metrics["gram_sigma_mean"] = torch.exp(0.5 * logvar_p).mean() * valid.sum()

            M = cfg.gram_num_samples
            all_traj_preds, all_traj_q = self.model.forward_gram_samples(batch, M)  # [M,B,seq], [M,B]
            traj_correct = mask.unsqueeze(0) & (all_traj_preds == labels.unsqueeze(0))
            traj_seq_correct = traj_correct.sum(-1) == loss_counts.unsqueeze(0)  # [M, B]

            # Majority vote: per-position modal token across M trajectories.
            maj_preds = torch.mode(all_traj_preds, dim=0).values  # [B, seq]
            maj_correct = mask & (maj_preds == labels)
            maj_seq_correct = maj_correct.sum(-1) == loss_counts
            metrics["gram_majority_exact"] = (valid & maj_seq_correct).sum()

            # Q-halt best-of-N: pick the trajectory with the highest Q-halt logit.
            best_q_idx = torch.argmax(all_traj_q, dim=0)  # [B]
            bestq_seq_correct = traj_seq_correct.gather(0, best_q_idx.unsqueeze(0)).squeeze(0)
            metrics["gram_qhalt_bestof_exact"] = (valid & bestq_seq_correct).sum()

            # Posterior-leak probe: force posterior (label-conditioned) terminal decode.
            if cfg.gram_posterior_eval_probe:
                ph, pl = self.model.initial_state(B)
                post_logits = None
                for _ in range(N):
                    ph, pl, post_logits, _, _ = self.model.forward_supervision_step(
                        ph, pl, input_embeddings, labels=labels, force_posterior=True
                    )
                post_preds = torch.argmax(post_logits, dim=-1)
                post_correct = mask & (post_preds == labels)
                post_seq_correct = post_correct.sum(-1) == loss_counts
                metrics["gram_posterior_eval_exact"] = (valid & post_seq_correct).sum()

        # Final outputs for evaluators. No energy head in HL — zeros keep
        # arc.py's required_outputs contract; energy-ranked pass@K is meaningless.
        final_outputs = {
            "logits": final_logits,
            "preds": final_preds,
            "q_halt_logits": all_q_logits[-1],
            "current_energy": torch.zeros_like(all_q_logits[-1]),
        }
        returned_outputs = {k: final_outputs[k] for k in return_keys if k in final_outputs}

        return None, total_loss, metrics, returned_outputs, torch.tensor(True, device=device)


class EnergyLossHead(nn.Module):
    def __init__(self, model: nn.Module, loss_type: str, energy_loss_weight: float = 0.0, ranking_margin: float = 0.1,
                 shuffle_trajectory_quality: bool = False, detach_energy_hidden: bool = False,
                 ranking_noise_sigma: float = 0.0, cross_trajectory: bool = False):
        super().__init__()
        self.model = model
        self.loss_fn = globals()[loss_type]
        self.energy_loss_weight = energy_loss_weight
        self.current_step = 0
        self.ranking_margin = ranking_margin
        self.shuffle_trajectory_quality = shuffle_trajectory_quality  # A2 ablation
        self.detach_energy_hidden = detach_energy_hidden  # A3 ablation
        self.ranking_noise_sigma = ranking_noise_sigma  # R2g: noise energy head's view of hidden states
        self.cross_trajectory = cross_trajectory  # R2i: same-step cross-augmentation all-pairs

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        return_keys: Sequence[str] = (),
        return_raw_outputs: bool = False,
    ) -> Tuple[Any, torch.Tensor, Dict[str, torch.Tensor], Optional[Dict[str, torch.Tensor]], torch.Tensor]:
        """Run full trajectory with deep supervision.

        Training and eval use the same path. Returns (None, total_loss, metrics,
        returned_outputs, True) — carry placeholder is None, all_finished is always True.
        """
        N = self.model.config.loops
        labels = batch["labels"]
        all_logits, all_q_logits, all_hidden, input_embeddings, gram_kl, gram_effective_sigma = self.model.forward_trajectory(
            batch, N, labels=labels if self.training else None
        )
        P = self.model.inner.puzzle_emb_len

        mask = labels != IGNORE_LABEL_ID
        loss_counts = mask.sum(-1)
        loss_divisor = loss_counts.clamp_min(1).unsqueeze(-1)
        valid = loss_counts > 0
        B = labels.shape[0]
        device = labels.device

        # --- Deep supervision: weighted reconstruction + Q-halt loss at every step ---
        total_recon_loss = torch.tensor(0.0, device=device)
        total_qhalt_loss = torch.tensor(0.0, device=device)
        weight_sum = 0.0

        for t in range(N):
            w = (t + 1) / N
            step_loss = (self.loss_fn(all_logits[t], labels, ignore_index=IGNORE_LABEL_ID) / loss_divisor).sum()
            total_recon_loss = total_recon_loss + w * step_loss

            # Q-halt: predict whether step t's output is correct
            with torch.no_grad():
                step_preds = torch.argmax(all_logits[t].detach(), dim=-1)
                step_correct = (mask & (step_preds == labels)).sum(-1) == loss_counts

            qhalt_loss = F.binary_cross_entropy_with_logits(
                all_q_logits[t],
                step_correct.to(all_q_logits[t].dtype),
                reduction="sum",
            )
            total_qhalt_loss = total_qhalt_loss + w * qhalt_loss
            weight_sum += w

        lm_loss = total_recon_loss / weight_sum
        qhalt_loss_avg = total_qhalt_loss / weight_sum
        total_loss = lm_loss + 0.5 * qhalt_loss_avg

        # R2: Trajectory ranking loss for energy head co-training
        ranking_metrics = None
        if self.energy_loss_weight > 0:
            ranking_loss, ranking_metrics = trajectory_ranking_loss(
                self.model, all_hidden, all_logits, labels, input_embeddings, self.ranking_margin,
                shuffle_quality=self.shuffle_trajectory_quality, detach_hidden=self.detach_energy_hidden,
                ranking_noise_sigma=self.ranking_noise_sigma,
                cross_trajectory=self.cross_trajectory,
                training=self.training,
            )
            total_loss = total_loss + self.energy_loss_weight * ranking_loss

        # R7e: single terminal KL (was per-step mean in R7a-d)
        gram_kl_mean = None
        if gram_kl is not None and len(gram_kl) > 0:
            gram_kl_mean = torch.stack(gram_kl).mean()
            cfg = self.model.config
            effective_beta = cfg.gram_beta
            if cfg.gram_kl_warmup_steps > 0:
                effective_beta = cfg.gram_beta * min(1.0, self.current_step / cfg.gram_kl_warmup_steps)
            penalized_kl = gram_kl_mean
            if cfg.gram_free_bits > 0:
                penalized_kl = torch.clamp(gram_kl_mean, min=cfg.gram_free_bits)
            total_loss = total_loss + effective_beta * penalized_kl

        # --- Metrics (no_grad) ---
        with torch.no_grad():
            # Final-step aggregate metrics
            final_logits = all_logits[-1]
            final_preds = torch.argmax(final_logits, dim=-1)
            final_correct = mask & (final_preds == labels)
            final_seq_correct = final_correct.sum(-1) == loss_counts

            metrics = {
                "count": valid.sum(),
                "accuracy": torch.where(valid, (final_correct.to(torch.float32) / loss_divisor).sum(-1), 0).sum(),
                "exact_accuracy": (valid & final_seq_correct).sum(),
                "reconstruction_loss": lm_loss.detach(),
                "q_halt_loss": qhalt_loss_avg.detach(),
            }

            # Q-halt accuracy at final step
            final_q_pred = all_q_logits[-1] >= 0
            metrics["q_halt_accuracy"] = (valid & (final_q_pred == final_seq_correct)).sum()

            # Energy at final step. Return as sum-over-batch so that the
            # pretrain aggregation `sum_across_batches / count` recovers the
            # per-sample mean. Returning `.mean()` here (as the code used to)
            # under-reports by a factor of batch_size, because pretrain sums
            # per-batch means and divides by total valid samples, not by
            # num_batches.
            final_energy = self.model.compute_joint_energy(
                input_embeddings, all_hidden[-1][:, P:].detach()
            )
            metrics["current_energy"] = final_energy.sum().detach()

            # --- Per-step metrics (all steps) ---
            per_step_seq_correct = []
            for t in range(N):
                step_preds_t = torch.argmax(all_logits[t], dim=-1)
                step_tok_correct = mask & (step_preds_t == labels)
                step_seq_correct = step_tok_correct.sum(-1) == loss_counts
                per_step_seq_correct.append(step_seq_correct)

                metrics[f"step_{t+1}_accuracy"] = torch.where(
                    valid, (step_tok_correct.to(torch.float32) / loss_divisor).sum(-1), 0
                ).sum()
                metrics[f"step_{t+1}_exact_accuracy"] = (valid & step_seq_correct).sum()

                if t > 0:
                    # Per-position L2 delta norm, averaged over positions per
                    # sample, then summed across samples. After pretrain's
                    # `/count` aggregation this yields the mean per-position
                    # delta norm averaged across all eval samples. Returning
                    # a raw `.mean()` here would under-report by batch_size.
                    delta = (
                        (all_hidden[t] - all_hidden[t - 1]).norm(dim=-1).mean(dim=-1).sum()
                    )
                    metrics[f"step_{t+1}_delta_norm"] = delta

            # --- Hybrid MCMC metrics: improvement over URM endpoint + per-MCMC-step energy ---
            if self.model.config.refinement == "hybrid":
                mcmc_start = self.model.config.mcmc_start_step
                if 0 < mcmc_start < N:
                    urm_end_correct = per_step_seq_correct[mcmc_start - 1]
                    final_correct_mcmc = per_step_seq_correct[-1]
                    # Net change in correct count (sum of per-sample {-1,0,+1})
                    # — pretrain's /count yields the accuracy delta rate.
                    mcmc_improvement = (
                        (valid & final_correct_mcmc).to(torch.int64)
                        - (valid & urm_end_correct).to(torch.int64)
                    ).sum()
                    metrics["mcmc_improvement"] = mcmc_improvement

                    # Energy at URM endpoint and each MCMC step
                    urm_end_energy = self.model.compute_joint_energy(
                        input_embeddings, all_hidden[mcmc_start - 1][:, P:].detach()
                    )
                    # Per-MCMC-step energy (summed so /count gives mean)
                    for t in range(mcmc_start, N):
                        step_e = self.model.compute_joint_energy(
                            input_embeddings, all_hidden[t][:, P:].detach()
                        )
                        metrics[f"mcmc_step_{t+1}_energy"] = step_e.sum().detach()
                    metrics["mcmc_urm_end_energy"] = urm_end_energy.sum().detach()
                    metrics["energy_decrease"] = (final_energy - urm_end_energy).sum().detach()

            # --- Eval-only stopping metrics ---
            if not self.training:
                # Q-halt stopping: first step where q_logits >= 0
                # shape: [B, N]
                q_preds = torch.stack(all_q_logits, dim=1)  # [B, N]
                q_halt_mask = q_preds >= 0  # [B, N]

                # Per-sample exact accuracy at each step: [B, N]
                step_exact = torch.stack([
                    (mask & (torch.argmax(all_logits[t], dim=-1) == labels)).sum(-1) == loss_counts
                    for t in range(N)
                ], dim=1)  # [B, N]

                # Q-halt stop step (1-indexed, default N if never halts)
                q_any_halt = q_halt_mask.any(dim=1)
                q_first_halt = torch.where(
                    q_any_halt,
                    q_halt_mask.to(torch.float32).argmax(dim=1) + 1,
                    torch.full((B,), N, device=device, dtype=torch.float32),
                )
                metrics["qhalt_stop_step"] = torch.where(valid, q_first_halt, 0).sum()

                # Q-halt stop accuracy: accuracy at each sample's halt step
                q_stop_idx = (q_first_halt - 1).long().clamp(0, N - 1)
                q_stop_correct = step_exact.gather(1, q_stop_idx.unsqueeze(1)).squeeze(1)
                metrics["qhalt_stop_accuracy"] = (valid & q_stop_correct).sum()

                # Energy stopping: |E_t - E_{t-1}| < threshold
                energy_threshold = self.model.config.energy_threshold
                step_energies = torch.stack([
                    self.model.compute_joint_energy(
                        input_embeddings, all_hidden[t][:, P:].detach()
                    )
                    for t in range(N)
                ], dim=1)  # [B, N]

                energy_converged = torch.zeros(B, N, dtype=torch.bool, device=device)
                for t in range(1, N):
                    energy_converged[:, t] = torch.abs(step_energies[:, t] - step_energies[:, t - 1]) < energy_threshold

                e_any_conv = energy_converged.any(dim=1)
                e_first_conv = torch.where(
                    e_any_conv,
                    energy_converged.to(torch.float32).argmax(dim=1) + 1,
                    torch.full((B,), N, device=device, dtype=torch.float32),
                )
                metrics["energy_stop_step"] = torch.where(valid, e_first_conv, 0).sum()

                e_stop_idx = (e_first_conv - 1).long().clamp(0, N - 1)
                e_stop_correct = step_exact.gather(1, e_stop_idx.unsqueeze(1)).squeeze(1)
                metrics["energy_stop_accuracy"] = (valid & e_stop_correct).sum()

            # R2: Trajectory ranking metrics (scale by count for distributed reduction)
            if ranking_metrics is not None:
                for k, v in ranking_metrics.items():
                    metrics[k] = v * metrics["count"]

            # R7a: GRAM metrics
            if gram_kl_mean is not None:
                metrics["gram_kl"] = gram_kl_mean.detach() * metrics["count"]
            if self.model.config.gram_enabled:
                with torch.no_grad():
                    # Probe prior sigma at terminal state
                    k = self.model.config.gram_latent_dim
                    if k > 0:
                        pooled = all_hidden[-1].mean(dim=1)
                        prior_out = self.model.gram_prior_mlp(pooled)
                    else:
                        prior_out = self.model.gram_prior_mlp(all_hidden[-1])
                    _, logvar_p = self.model._gram_split(prior_out)
                    sigma_mean = torch.exp(0.5 * logvar_p).mean()
                    metrics["gram_sigma_mean"] = sigma_mean * metrics["count"]

            # R7a: GRAM multi-trajectory eval metrics
            if self.model.config.gram_enabled and not self.training:
                M = self.model.config.gram_num_samples
                all_traj_preds, all_traj_q = self.model.forward_gram_samples(batch, M)
                # all_traj_preds: [M, B, seq_len], all_traj_q: [M, B]

                # Majority vote: per-position modal token across M trajectories
                mode_preds, _ = torch.mode(all_traj_preds, dim=0)  # [B, seq_len]
                maj_correct = mask & (mode_preds == labels)
                maj_seq_correct = maj_correct.sum(-1) == loss_counts
                metrics["gram_majority_exact"] = (valid & maj_seq_correct).sum()

                # Q-halt best-of-N: pick trajectory with highest sigmoid(q_logit)
                best_traj_idx = all_traj_q.argmax(dim=0)  # [B]
                best_preds = all_traj_preds.gather(
                    0, best_traj_idx.unsqueeze(0).unsqueeze(-1).expand(1, B, all_traj_preds.shape[2])
                ).squeeze(0)  # [B, seq_len]
                bestq_correct = mask & (best_preds == labels)
                bestq_seq_correct = bestq_correct.sum(-1) == loss_counts
                metrics["gram_qhalt_bestof_exact"] = (valid & bestq_seq_correct).sum()

            # Posterior eval probe: run one pass with posterior forced on to confirm leak
            if self.model.config.gram_posterior_eval_probe:
                post_logits, _, _, _, _, _ = self.model.forward_trajectory(
                    batch, N, labels=labels, force_posterior=True
                )
                post_final_preds = torch.argmax(post_logits[-1], dim=-1)
                post_correct = mask & (post_final_preds == labels)
                post_seq_correct = post_correct.sum(-1) == loss_counts
                metrics["gram_posterior_eval_exact"] = (valid & post_seq_correct).sum()

        # --- Return outputs ---
        returned_outputs: Dict[str, torch.Tensor] = {}
        if return_raw_outputs:
            returned_outputs["raw_outputs"] = {
                "all_logits": all_logits,
                "all_q_logits": all_q_logits,
                "all_hidden": all_hidden,
            }

        # For evaluator compatibility: final step predictions and signals
        final_outputs = {
            "logits": final_logits.detach(),
            "preds": final_preds.detach(),
            "q_halt_logits": all_q_logits[-1].detach(),
            "current_energy": final_energy.detach(),
        }
        for k in return_keys:
            if k in final_outputs:
                returned_outputs[k] = final_outputs[k]

        return (
            None,  # carry placeholder (no longer used)
            total_loss,
            metrics,
            returned_outputs,
            torch.tensor(True, device=device),  # all_finished always True
        )