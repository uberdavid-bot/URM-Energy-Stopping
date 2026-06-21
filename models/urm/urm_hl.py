"""R8a: H/L hierarchical model (HRM/GRAM structure, TRM training recipe).

Two modules with SEPARATE parameters, each a full URM block stack:
  fL (low-level):  l = fL(l + h + e_x)   -- input injected at every L eval
  fH (high-level): h = fH(h + l)         -- input never injected into fH

One supervision step (one forward) =
    for t in 1..T:
        for k in 1..K: l = fL(l + h + e_x)
        h = fH(h + l)
Decode ONCE per supervision step from the final h: logits = lm_head(h).
fL is never decoded or directly supervised -- its gradient arrives via fH.

Deterministic by default: no noise injection anywhere. The deep-supervision outer
loop (carry detached between supervision steps, backward + optimizer step per
supervision step) lives in pretrain.train_batch_hl / losses.HLLossHead.

R8c: FAITHFUL terminal GRAM on the hierarchy (gram_enabled=True). GRAM noise is
injected ONLY on the slow high-level state, decoded terminally:
    h_decode = u_T + eps_T
where u_T is the deterministic post-fH state of the supervision step and eps_T is
a low-rank (k-dim bottleneck) perturbation drawn from a learned prior (eval) or
posterior (train). fL refinement stays fully deterministic -- noise is NEVER
injected into the fast loop (that would rebuild the flattened R7 failure). The
carry passed to the next supervision step is the CLEAN u_T; the perturbation
affects only the decode of that step (terminal-only, R7e-faithful). KL is on the
terminal transition only. With gram_enabled=False the module is bit-identical to
R8a; with gram_eps_scale=0.0 the GRAM decode collapses to the deterministic R8a
decode (the sigma->0 wiring guard).
"""
from typing import Optional, Tuple

import torch
from torch import nn
from pydantic import BaseModel

from models.common import trunc_normal_init_
from models.urm.urm_energy import ARCModelConfig, ARCBackbone, ARCBlock

IGNORE_LABEL_ID = -100


class HLModelConfig(BaseModel):
    batch_size: int
    seq_len: int
    puzzle_emb_ndim: int = 0
    num_puzzle_identifiers: int
    vocab_size: int
    num_layers: int
    hidden_size: int
    expansion: float
    num_heads: int
    pos_encodings: str
    attn_dropout: float = 0.0
    mlp_dropout: float = 0.0
    forward_dtype: str = "bfloat16"
    # Register tokens (kept at 0 for R8a/R8b/R8c; mirrors inner.config for eval-harness layout)
    num_registers: int = 0
    # Hierarchy schedule: one supervision step = hl_T cycles of (hl_K fL evals + 1 fH eval)
    hl_T: int = 2
    hl_K: int = 3
    # Deep supervision: supervision steps per batch (carry detached between steps)
    n_sup: int = 4
    # TRM recipe: detach (h, l) carry between supervision steps (per-step backward +
    # optimizer step). When False (R8b-e ablation), the carry is NOT detached: all
    # n_sup steps build one graph, a single backward + optimizer step per batch
    # (standard BPTT deep supervision). Default True reproduces R8a.
    hl_detach_carry: bool = True

    # --- R8c: terminal-fH GRAM stochastic latent transitions (on the slow state) ---
    # Faithful retest of the R7 "stochasticity redundant with augmentation" verdict,
    # now with the slow high-level carry GRAM's mechanism actually requires.
    gram_enabled: bool = False
    gram_beta: float = 0.1
    gram_logvar_min: float = -5.0
    gram_logvar_max: float = 2.0
    gram_mlp_hidden: int = 64
    # Per-example bottleneck dim k. MUST be > 0: R7a/R7b proved per-position full-H
    # eps leaks the target. k=16 was the leak-tight setting in R7c-R7e.
    gram_latent_dim: int = 16
    # Eval multi-trajectory sample count (terminal prior draws).
    gram_num_samples: int = 8
    # Detach posterior z from the reconstruction graph (KL-only posterior shaping).
    gram_detach_posterior_recon: bool = False
    # Linear KL warmup: ramp beta 0 -> gram_beta over N optimizer steps; 0 = off.
    gram_kl_warmup_steps: int = 0
    # sigma->0 wiring guard. eps is scaled by this; 0.0 forces eps=0 so the GRAM
    # decode collapses bit-exactly to the deterministic R8a decode. Default 1.0.
    gram_eps_scale: float = 1.0
    # Diagnostic: force posterior (label-conditioned) decode at eval to probe leak.
    gram_posterior_eval_probe: bool = False


class HLModel(nn.Module):
    """H/L hierarchical model. fL = self.inner.layers, fH = self.h_layers."""

    def __init__(self, config_dict: dict):
        super().__init__()
        self.config = HLModelConfig(**config_dict)

        # Reuse ARCBackbone for embeddings / lm_head / q_head / rotary.
        # Its `layers` ModuleList serves as fL.
        backbone_cfg = dict(config_dict)
        backbone_cfg.setdefault("loops", 1)  # required by ARCModelConfig, unused here
        self.inner = ARCBackbone(ARCModelConfig(**backbone_cfg))

        # fH: separate parameters, same block config as fL
        self.h_layers = nn.ModuleList(
            [ARCBlock(self.inner.config) for _ in range(self.config.num_layers)]
        )

        # h0: fixed random draw saved with the checkpoint (GRAM convention).
        # l0 reuses self.inner.init_hidden (same convention, also persistent).
        self.init_h = nn.Buffer(
            trunc_normal_init_(
                torch.empty(self.config.hidden_size, dtype=self.inner.forward_dtype), std=1
            ),
            persistent=True,
        )

        # R8c GRAM: per-example k-bottleneck prior/posterior + up-projection.
        if self.config.gram_enabled:
            assert self.config.gram_latent_dim > 0, \
                "R8c GRAM requires gram_latent_dim > 0 (per-position eps leaked in R7a/R7b)"
            H = self.config.hidden_size
            gh = self.config.gram_mlp_hidden
            k = self.config.gram_latent_dim
            dt = self.inner.forward_dtype
            self.gram_prior_mlp = nn.Sequential(
                nn.Linear(H, gh, dtype=dt), nn.SiLU(), nn.Linear(gh, 2 * k, dtype=dt),
            )
            self.gram_posterior_mlp = nn.Sequential(
                nn.Linear(2 * H, gh, dtype=dt), nn.SiLU(), nn.Linear(gh, 2 * k, dtype=dt),
            )
            self.gram_up_proj = nn.Linear(k, H, bias=False, dtype=dt)

    @property
    def puzzle_emb(self):
        return self.inner.puzzle_emb

    def initial_state(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fresh (h, l) carry, each [B, P+R+seq, H], broadcast from h0/l0."""
        total_len = (
            self.inner.config.seq_len
            + self.inner.puzzle_emb_len
            + self.inner.config.num_registers
        )
        h = self.init_h.expand(batch_size, total_len, -1).clone()
        l = self.inner.init_hidden.expand(batch_size, total_len, -1).clone()
        return h, l

    def input_embeddings(self, batch) -> torch.Tensor:
        return self.inner._input_embeddings(batch["inputs"], batch["puzzle_identifiers"])

    # --- GRAM helpers (mirror urm_energy.ARCModel) ---
    def _gram_reparam(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        logvar = logvar.clamp(self.config.gram_logvar_min, self.config.gram_logvar_max)
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(mu)

    def _gram_split(self, out: torch.Tensor):
        d = out.shape[-1] // 2
        mu, logvar = out[..., :d], out[..., d:]
        logvar = logvar.clamp(self.config.gram_logvar_min, self.config.gram_logvar_max)
        return mu, logvar

    def _gram_kl(self, mu_q, logvar_q, mu_p, logvar_p) -> torch.Tensor:
        """Closed-form KL(q || p) for diagonal Gaussians, summed over last dim."""
        return 0.5 * (
            logvar_p - logvar_q
            + (logvar_q.exp() + (mu_q - mu_p).pow(2)) / logvar_p.exp().clamp(min=1e-8)
            - 1.0
        ).sum(dim=-1)

    def _gram_pooled_label(self, labels: torch.Tensor) -> torch.Tensor:
        """Mean-pooled label embedding [B, H] for posterior conditioning."""
        safe = labels.clone()
        safe[safe == IGNORE_LABEL_ID] = 0
        emb = self.inner.embed_scale * self.inner.embed_tokens(safe.to(torch.int32))
        return emb.mean(dim=1)

    def _refine(self, h, l, input_embeddings):
        """Deterministic hl_T cycles of (hl_K fL evals + 1 fH eval). Returns (h, l)
        post-final-fH. fL is never perturbed; this is the only refinement path."""
        cos_sin = self.inner.rotary_emb()
        for _t in range(self.config.hl_T):
            for _k in range(self.config.hl_K):
                x = l + h + input_embeddings
                for layer in self.inner.layers:
                    x = layer(cos_sin=cos_sin, hidden_states=x)
                l = x
            x = h + l
            for layer in self.h_layers:
                x = layer(cos_sin=cos_sin, hidden_states=x)
            h = x
        return h, l

    def _decode(self, h):
        """Decode logits (output positions) and Q-halt logit from slow state h."""
        P = self.inner.puzzle_emb_len
        R = self.inner.config.num_registers
        logits = self.inner.lm_head(h)[:, P + R:]
        q_logits = self.inner.q_head(h[:, 0]).to(torch.float32).squeeze(-1)
        return logits, q_logits

    def _gram_terminal(self, u_T, labels, use_posterior):
        """Terminal GRAM on the slow state u_T. Returns (eps, kl).

        eps is a per-example k-bottleneck perturbation broadcast across positions;
        kl is the terminal KL(q||p) (posterior) or None (prior). u_T (and the
        returned carry) stay deterministic -- eps affects only the decode."""
        pooled = u_T.mean(dim=1)  # [B, H]
        mu_p, logvar_p = self._gram_split(self.gram_prior_mlp(pooled))

        if use_posterior:
            pooled_label = self._gram_pooled_label(labels)  # [B, H]
            mu_q, logvar_q = self._gram_split(
                self.gram_posterior_mlp(torch.cat([pooled, pooled_label], dim=-1))
            )
            z = self._gram_reparam(mu_q, logvar_q)
            if self.config.gram_detach_posterior_recon:
                z = z.detach()
            kl = self._gram_kl(mu_q, logvar_q, mu_p, logvar_p).mean()
        else:
            z = self._gram_reparam(mu_p, logvar_p)
            kl = None

        eps = self.config.gram_eps_scale * self.gram_up_proj(z).unsqueeze(1).expand_as(u_T)
        return eps, kl

    def forward_supervision_step(
        self,
        h: torch.Tensor,
        l: torch.Tensor,
        input_embeddings: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        force_posterior: bool = False,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """One supervision step: hl_T cycles of (hl_K fL evals + 1 fH eval), one decode.

        Full gradient flow through all fL/fH evals within the step; detaching
        between supervision steps is the caller's responsibility.

        When gram_enabled and not deterministic, terminal GRAM perturbs the decode
        (posterior during training or force_posterior, else prior). The returned
        carry (h, l) is always the CLEAN deterministic state -- noise affects only
        this step's decode.

        Returns (h, l, logits, q_logits, kl). kl is None unless a posterior draw ran.
        """
        h, l = self._refine(h, l, input_embeddings)

        if not self.config.gram_enabled or deterministic:
            logits, q_logits = self._decode(h)
            return h, l, logits, q_logits, None

        use_posterior = (self.training or force_posterior) and labels is not None
        eps, kl = self._gram_terminal(h, labels, use_posterior)
        logits, q_logits = self._decode(h + eps)
        # Carry the CLEAN u_T forward; perturbation is terminal-only (decode-only).
        return h, l, logits, q_logits, kl

    def _run_deterministic_trajectory(self, batch, N: Optional[int] = None):
        """Run N (default n_sup) deterministic supervision steps; return the final
        post-fH slow state u_N and input_embeddings. No GRAM perturbation.

        Named to match urm_energy.ARCModel so the shared three-arm parallel-decode
        eval harness (scripts/eval_parallel_decode.py) works unchanged for H/L."""
        N = N or self.config.n_sup
        emb = self.input_embeddings(batch)
        h, l = self.initial_state(batch["inputs"].shape[0])
        for _ in range(N):
            h, l = self._refine(h, l, emb)
        return h, emb

    def forward_gram_samples(self, batch, M: int, deterministic: bool = False):
        """Terminal-GRAM multi-trajectory eval: run the deterministic n_sup
        trajectory ONCE to the converged slow state u_N, then draw M terminal eps
        samples (prior). Mirrors urm_energy.ARCModel.forward_gram_samples.

        Returns (all_preds [M, B, seq], all_q_logits [M, B])."""
        u_N, _ = self._run_deterministic_trajectory(batch)
        P = self.inner.puzzle_emb_len
        R = self.inner.config.num_registers

        if deterministic or not self.config.gram_enabled:
            logits = self.inner.lm_head(u_N)[:, P + R:]
            preds = torch.argmax(logits, dim=-1)
            q = self.inner.q_head(u_N[:, 0]).to(torch.float32).squeeze(-1)
            return preds.unsqueeze(0), q.unsqueeze(0)

        pooled = u_N.mean(dim=1)
        mu_p, logvar_p = self._gram_split(self.gram_prior_mlp(pooled))
        all_preds, all_q = [], []
        for _ in range(M):
            z = self._gram_reparam(mu_p, logvar_p)
            eps = self.config.gram_eps_scale * self.gram_up_proj(z).unsqueeze(1).expand_as(u_N)
            h_final = u_N + eps
            logits = self.inner.lm_head(h_final)[:, P + R:]
            all_preds.append(torch.argmax(logits, dim=-1))
            all_q.append(self.inner.q_head(h_final[:, 0]).to(torch.float32).squeeze(-1))
        return torch.stack(all_preds, dim=0), torch.stack(all_q, dim=0)
