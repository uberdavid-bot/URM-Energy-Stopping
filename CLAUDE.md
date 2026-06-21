# Agent Workflow Rules
## Before Refactoring
- Before any structural refactor on a file >300 LOC, first remove dead props, unused exports, unused imports, and debug logs. Commit cleanup separately before the real work.

## Verification
- Never report a task as complete until you have run the project's available verification steps — type-checking, linting, unit tests, and E2E tests — and fixed all resulting errors. If a verification layer is not configured, state that explicitly rather than claiming success.

## Edit Safety
- Re-read any file immediately before editing it. After editing, read the file again to confirm the change applied correctly. Never batch more than 3 edits to the same file without a verification read.
- In long conversations (10+ messages), always re-read files before editing. Do not trust your memory of file contents.
- If any search or command returns suspiciously few results, re-run with narrower scope (single directory, stricter glob) and state when you suspect truncation.

## Renaming and Refactoring
When renaming or changing any function, type, or variable, search separately for:
- Direct calls and references
- Type-level references (interfaces, generics)
- String literals containing the name
- Dynamic imports and `require()` calls
- Re-exports and barrel file entries
- Test files and mocks
Do not assume a single grep caught everything.

## Code Quality
- Do not defend or patch around a workaround when the correct solution is straightforward. If data should be stored, store it — do not estimate it from derived values. If a schema change, new field, or additional table is the right fix, propose it directly rather than adding complexity to preserve a hack. When a fix feels "large," verify that assumption before pushing back — state the actual scope of the change. When in doubt, state the tradeoff plainly: "We could patch the formula, but storing the value directly is cleaner because X."

## Scope Management
- For tasks touching >5 independent files, use subagents.
- Flag architectural concerns when you see them. Propose fixes as separate tasks rather than silently expanding scope.

# Project Identity

## What We're Building
**Iterative refinement mechanisms for ARC-AGI on a shared transformer backbone** — a sequence of controlled chapters, each isolating one mechanism for iteratively improving predictions on discrete abstract reasoning. The original sub-thesis (chapter 1) was *implicit vs explicit* refinement: URM recurrence (implicit energy minimization via shared-weight transformer passes) vs EBT-style MCMC (explicit energy minimization via gradient descent on a learned energy function). That chapter closed **negative** (R2/R3). The study then broadened to backbone width scaling (R4/R5 — width is the lever), stochastic latent transitions (R7 GRAM — closed on the flattened arch), and hierarchical H/L structure (R8 — closed negative/neutral: at matched compute the hierarchy ties flat width on single-shot and loses on pass@K; the slow/fast split's lift is param-dependent, not free structure). The energy framing remains a documented, load-bearing sub-thesis, not the current headline.

The current project codebase is located at: https://github.com/uberdavid-bot/URM-Energy-Stopping

## One-Line Summary
On discrete abstract reasoning, which iterative-refinement mechanisms on a shared transformer backbone actually improve predictions on consumer hardware — and which (explicit energy/MCMC, stochastic latent noise) turn out redundant with simpler levers (width, input augmentation)?

## Research Goal
Characterize, mechanism by mechanism, what helps a small shared-backbone transformer iteratively refine ARC-AGI predictions. Each chapter isolates one mechanism on the same backbone and reports a clean result (positive or negative):
1. **Explicit vs implicit refinement (energy/MCMC)** — does a learned energy function with MCMC in hidden space beat URM recurrence at matched compute? **Closed, negative** (R2/R3): within-trajectory energy ranking never generalized cross-input; a create_graph-trained landscape descends orthogonally to decoding quality.
2. **Width scaling** — with energy ruled out, does the backbone have headroom? **Yes, and it is the only working architectural lever** (R4/R5).
3. **Attention architecture** — can attention-level changes lift per-step refinement at fixed width? **Planned, not yet run** (R6).
4. **Stochastic latent transitions (GRAM)** — does VAE-style hidden-space noise add useful diversity? **Closed on the flattened single-module arch — redundant with input augmentation** (R7); reopens with the hierarchy.
5. **Hierarchical H/L structure** — does a two-timescale slow/fast hierarchy with the TRM recipe beat the flat backbone at matched params? **Closed, negative/neutral** (R8a+R8b): at matched optimizer steps it ties flat h=192 on single-shot and loses on pass@K; at matched params it loses on single-shot. The split's lift over the small flat baseline is param-dependent, not free structure.

Secondary energy-specific questions from chapter 1 (answered, mostly negative): energy reranking vs Q-halt for pass@K (Q-halt wins), energy convergence vs Q-halt for stopping, and MCMC-as-second-stage complementarity (no improvement). See `docs_hypotheses.md` and `docs_strategy.md`.

## Hardware Environment
Single NVIDIA RTX 3090 (24GB VRAM), home lab. All experiments must fit in this envelope. Training budget: 80K steps per experiment (constant LR after 100-step warmup). Second-order gradients (create_graph=True) are tractable at this model scale. Current baseline: depth=1, h=64, exp=2, ~35K params, 10×10 grids, ~7 it/s, ~5.8GB VRAM.

## Success Criteria
- **Minimum (MET)**: Clear characterization of which refinement mechanisms help vs. when plain recurrence is sufficient. The energy chapter delivered a clean negative (energy reranking does NOT beat Q-halt; MCMC does not beat URM recurrence), which is itself a publishable result.
- **Width result (MET)**: A monotonic width-scaling curve (h=96→192, 15.59%→24.64% eval exact) establishing width as the effective lever and ruling out loops/attention-variant/regularization shortcuts at this scale.
- **Hierarchy target (NOT MET — corrected 2026-06-16 by R8b controls)**: R8a's apparent win was a compute/param artifact. At matched 320K optimizer steps, the H/L hierarchy (271K) only **ties** flat h=192 (301K) on single-shot (R8a 24.15–25.40% vs R8b-a 24.60–24.92%, overlapping 2-seed bands) and **loses** on pass@K (R8a 57.8–65.6% vs R8b-a 74.9–78.3%). At matched params the split loses on single-shot (R8b-f 202K = 18.5–20.2% < R4e 211K = 23.72%). The slow/fast split lifts over the *small* flat baseline (R4d) but the lift is param-dependent, not free structure. See `docs_hypotheses.md` "R8b results".
- **Stretch (energy chapter, NOT MET — documented negative)**: Pure EBT / energy gradients alone driving abstract reasoning. Did not work; preserved as a negative result.
- **Publishable result**: Controlled, reproducible-on-consumer-hardware ablation across refinement mechanisms (implicit recurrence, explicit energy/MCMC, stochastic latent noise, width, hierarchy) on discrete reasoning, with analysis of why each succeeds or fails. The negative chapters (energy, GRAM-on-flat) are first-class.

## Design Philosophy
Two durable principles govern every chapter; the next two are energy-chapter (R2/R3) principles, kept because the MCMC scaffolding still exists in `urm_energy.py` and the design is load-bearing for the negative-results narrative:
- **Shared backbone, isolated mechanism.** Every mechanism (URM recurrence, EBT MCMC, GRAM noise, H/L hierarchy) reuses the same transformer layers, embeddings, lm_head, and (where relevant) energy head. Only the refinement step changes. This isolates each comparison and is the throughline of the whole project, not just the energy chapter.
- **Right-size the model so it struggles.** The model must need most of its step budget to converge. If it plateaus in 1-2 steps, refinement has no room to help. (This is what motivated R1's scale search and deep supervision.)
- **Iterate fast at small scale.** 10×10 grids, ~35K–300K params, 80K steps per experiment.
- *(Energy chapter — completed)* **MCMC in hidden space.** Energy gradients operate on transformer hidden states directly — not soft-embedding space. The energy head and lm_head both expect hidden states; don't introduce distribution mismatches. Still enforced wherever EBT/hybrid mode runs.
- *(Energy chapter — completed)* **Train and test the same way.** MCMC at inference requires create_graph=True during training. No detaching between MCMC steps during training.

## Researcher Context
Solo research project by David Colmenares (CMU Robotics PhD, Research Scientist at Meta). Running overnight experiments on a home 3090. The agent should optimize for autonomous reliability over cleverness. When in doubt, run the simpler experiment.

## Key References
- URM paper: arXiv:2512.14693 (Gao et al., 2024)
- Energy-Based Transformers: arXiv:2507.02092 (Gladstone et al., 2025)
- ARC-AGI: arcprize.org (Chollet, 2019)

## Doc Pointers
- `docs_strategy.md` — Research direction, phasing, key decisions
- `docs_architecture.md` — System design: URM mode, EBT mode, shared components
- `docs_constraints.md` — Hardware limits, known failures, anti-patterns
- `docs_hypotheses.md` — Experiment log (R1–R8 series)

## Critical Implementation Notes

These are hard-won lessons. Violating any of these will waste experiment cycles.

### Claude Code prompt structure
When generating prompts for Claude Code: open with "read CLAUDE.md for project context", state the task, then the steps. Have it log the experiment in `docs_hypotheses.md`, run `conda activate urm && python -m pytest tests/ -v` and fix any failures, then `git commit` with a descriptive message.

### MCMC operates in hidden space (FIXED)
MCMC gradients are taken w.r.t. transformer hidden states directly — the output of the URM recurrence loop. Both compute_joint_energy and lm_head expect hidden states; never convert to soft-embeddings (logits → softmax → embed_tokens). Previous implementation was buggy; now fixed.

### No detach between MCMC steps during training (FIXED)
The energy head learns from multi-step MCMC trajectories via create_graph=True. Do not call `hidden.detach().requires_grad_(True)` inside the MCMC loop during training — this breaks the computational graph. Detach only at inference to save memory. Previous implementation was buggy; now fixed.

### Deep supervision is mandatory
Training uses deep supervision: every recurrence step t gets reconstruction loss weighted by `(t+1)/N` (linear ramp) plus Q-halt BCE with the same weighting. Gradients flow undetached through the full N-step trajectory. This is the primary mechanism for learning multi-step refinement — without it, each step trains independently as a single-pass model. Reference: TRM paper (Jolicoeur-Martineau, 2025).

### Legacy code removed
The codebase has been streamlined to only the active experiment pipeline:
- **Deleted models**: `models/hrm/`, `models/trm/`, `models/urm/urm.py` — the unified `models/urm/urm_energy.py` handles all modes via `ARCModelConfig.refinement`.
- **Deleted losses**: `models/dsm_loss.py`, `ACTLossHead` — DSM was unnecessary; contrastive-only caused energy collapse; ACTLossHead was the old carry-based loss head. Note: `models/trajectory_loss.py` was re-created for R2 (trajectory ranking loss for energy head co-training).
- **Deleted carry infrastructure**: `ModelCarry` dataclass, `ARCBackbone.forward()`, `ARCBackbone.empty_carry()`, `ARCBackbone.reset_carry()`, `ARCModel.forward()`, `ARCModel.initial_carry()`, per-sample halting logic. Replaced by `forward_trajectory()`.
- **MLP rounding fix**: `_find_multiple` granularity changed from 256 to 8 in `models/layers.py` to allow smooth capacity scaling at small model sizes (at h=64/exp=2, inter=88 instead of 256).
- **Active configs** (current: R4/R5 width series, R7 GRAM, R8 hierarchy):
  - Baselines + energy: `urm_r1_h96_baseline.yaml`, `urm_r2c_h96_pos_mlp.yaml`, `urm_r2g_h96_ranking_noise.yaml`, `urm_r2i_h96_cross_traj.yaml`, `urm_r3_hybrid_h96.yaml`, `urm_r3b_hybrid_h96.yaml`
  - Backbone probes at h=96: `urm_r4a_registers_h96.yaml`, `urm_r4b_xsa_h96.yaml`, `urm_r4c_loops16_h96.yaml`
  - Width sweep (best-performing axis): `urm_r4d_h128.yaml`, `urm_r4e_h160.yaml`, `urm_r4f_h128_regularized.yaml`, `urm_r5a_h192.yaml`, `urm_r5b_h128_loops16.yaml`, `urm_r5c_h160_long.yaml`
  - Attention architecture sweep at h=128: `urm_r6a_sink_h128.yaml`, `urm_r6b_temperature_h128.yaml`, `urm_r6c_registers_h128.yaml`, `urm_r6d_heads8_h128.yaml`, `urm_r6e_heads16_h128.yaml`, `urm_r6f_heads2_h128.yaml`, `urm_r6g_partial_rope_h128.yaml`, `urm_r6h_gqa_h128.yaml`
  - GRAM stochastic latent transitions: `urm_r7a_gram_h128.yaml` (leaked — documented negative), `urm_r7b_gram_predecode_h128.yaml` (two-pass leak — documented negative), `urm_r7c_gram_bottleneck_h128.yaml` (KL collapsed — documented), `urm_r7c2_gram_nodetach_warmup_h128.yaml` (anti-refining — documented negative), `urm_r7d_gram_deltacal_h128.yaml` (delta-norm σ — documented negative, α sweep: `urm_r7d_a01_gram_deltacal_h128.yaml`, `urm_r7d_a03_gram_deltacal_h128.yaml`), `urm_r7e_gram_cleandecode_h128.yaml` (terminal-only learned σ_θ — GRAM-faithful *per supervision-step* decode, drops R7d's non-GRAM delta-norm σ; documented negative). **Nuance:** R7e's terminal decode is GRAM-faithful, but the entire R7 series ran GRAM on a FLATTENED single-component backbone with no slow high-level carry to buffer the noise. R7's "redundant with augmentation" verdict is therefore a verdict on flattened GRAM; R8 restores the H/L hierarchy GRAM assumes, and a future R8c retests terminal noise in that native setting.
  - Hierarchical H/L (R8): `urm_r8a_hl_h128.yaml` (separate-param fL/fH at h=128, one decode per supervision step, detach-between-steps TRM recipe; ~271K params; deterministic; R8a complete — see corrected verdict below). R8b controls: `urm_r8b_a_single_h192_320k.yaml`, `urm_r8b_b_single_h128_320k.yaml`, `urm_r8b_c_hl_nsup1.yaml`, `urm_r8b_d_hl_nsup2.yaml`, `urm_r8b_e_hl_undetached.yaml`, `urm_r8b_f_hl_exp1.yaml` (Nsup=4 param control — superseded), `urm_r8b_f_hl_exp1_nsup1.yaml` (redesigned matched-param/step control: H/L exp=1 Nsup=1, 202K, 80K steps, vs R4e). R8b complete — results in `docs_hypotheses.md` "R8b results".
  - Legacy h=64: `urm_r1i_dropout.yaml`, `urm_r2_trajectory.yaml`, `urm_r2b_trajectory_dropout.yaml`, `urm_r2c_pos_mlp.yaml`, `ablation_a1/a2/a3/a4` variants
  - Legacy base: `urm_qhalt.yaml`, `ebt_energy.yaml`
- **Active scripts**: `scripts/train_r4_backbone_experiments.sh` (R4b + R4c), `scripts/train_r4d_width_sweep.sh` (R4d/e/f), `scripts/train_r5_scale_sweep.sh` (R5a/b/c), `scripts/train_r6_attention_sweep.sh` (R6a-h), `scripts/analyze_failure_modes.py` (failure bucketing diagnostic), `scripts/eval_qhalt_mcmc.py` (R3-diag), `scripts/eval_energy_ranking.py` (energy ranking comparison), plus legacy per-experiment scripts.

### Flat trajectory forward architecture
`ARCModel.forward_trajectory(batch, N)` is the primary entry point. Runs N recurrence steps in a single call with full gradient flow. `EnergyLossHead.forward(batch)` calls `forward_trajectory` and computes deep supervision loss, per-step metrics, and eval stopping metrics. No carry state, no per-sample halting, no outer loop.

**Return signature (6-tuple):**
```
(all_logits, all_q_logits, all_hidden, input_embeddings, gram_kl, gram_effective_sigma)
  - all_logits: list of N tensors [B, seq_len, vocab_size]
  - all_q_logits: list of N tensors [B]
  - all_hidden: list of N tensors [B, P+R+seq, H]
  - input_embeddings: [B, P+R+seq, H]
  - gram_kl: list of N scalars (training + gram_enabled) or None
  - gram_effective_sigma: list of per-step scalars (gram_sigma_alpha > 0) or None
```
All callers must unpack all 6 elements. When adding/removing return values, update: `models/losses.py`, all `tests/test_*.py`, all `scripts/*.py` that call `forward_trajectory`.

Three model config fields control behavior:
- **`refinement`**: `"urm"` (one transformer pass) | `"ebt"` (one MCMC gradient step) | `"hybrid"` (URM if step < mcmc_start_step, else MCMC) — what one step does.
- **`stopping`**: `"qhalt"` (learned halt signal) | `"energy"` (energy convergence) — eval-only stopping criterion.
- **`ranking`**: `"qhalt"` (Q-halt confidence) | `"energy"` (negative energy) — confidence signal for pass@K reranking.

Three model config fields control regularization (R1i+, A4+):
- **`attn_dropout`**: float (default 0.0). Dropout applied inside flash attention. Passed through `ARCBlock` → `Attention` → `flash_attn_func(dropout_p=...)`. Training only.
- **`mlp_dropout`**: float (default 0.0). Dropout applied after MLP output, before residual add in `ARCBlock`. Standard `nn.Dropout`.
- **`recurrence_noise`**: float (default 0.0). Additive Gaussian noise σ applied to hidden states after each URM transformer pass, training only. A4 experiments tested this as a dropout alternative — it did not help at σ=0.005 (R1h-equivalent) or σ=0.003+dropout=0.05 (below R1i). Documented negative. Dropout=0.1 remains the standard.

Five model config fields control attention architecture (R6):
- **`attention_sink`**: bool (default false). Per-head learnable sink logit in softmax denominator — allows attention weights to sum to <1. Falls back to manual softmax (no flash_attn). Mutually exclusive with `attention_temperature`.
- **`attention_temperature`**: bool (default false). Per-head learnable temperature `exp(t_h)` multiplied into query vectors, equivalent to scaling pre-softmax logits. Mutually exclusive with `attention_sink`.
- **`rope_fraction`**: float (default 1.0). Fraction of head_dim to apply RoPE to. The first `head_dim - rope_dims` dimensions do pure content-based attention. `rope_dims` is rounded to nearest even number.
- **`num_kv_heads`**: int (default None = `num_heads`, i.e., standard MHA). Number of KV heads for grouped-query attention. `num_heads` must be divisible by `num_kv_heads`. Flash_attn handles GQA natively.
- **`num_registers`**: int (default 0). Learnable register tokens prepended between puzzle_emb and input tokens. Participate in attention, excluded from reconstruction loss. Already existed from R4a.

Two model config fields control energy head architecture (R2c+):
- **`energy_head_type`**: `"linear"` (default, mean_pool→Linear(H,1), 65 params) | `"position_mlp"` (per-position MLP→sum, ~2K params at h=64 / ~3K at h=96) | `"position_conv_mlp"` (conv+MLP) | `"position_attn_mlp"` (attention+MLP). Implemented via `PositionEnergyHead` class.
- **`energy_head_hidden`**: int (default 32). Hidden dim for per-position MLP in non-linear energy heads.

Four loss config fields control energy head co-training (R2+/R2g/R2i):
- **`energy_loss_weight`**: float (default 0.0). When > 0, adds trajectory ranking loss to total loss. Weight 0.1 used in R2 series at h=64 and is now in the "starving reconstruction" regime at h=96. R2g uses 0.05.
- **`ranking_margin`**: float (default 0.1). Margin for pair ranking loss.
- **`ranking_noise_sigma`**: float (default 0.0). R2g: σ sampled per step ~ Uniform(0, ranking_noise_sigma), applied to hidden states before the energy head scores them. Reconstruction path uses clean hidden states. Training only. Breaks the step-index shortcut (R2g-h96: eval Spearman +0.007 → −0.227).
- **`cross_trajectory`**: bool (default False). R2i: replace within-trajectory ranking with [B, B] same-step all-pairs ranking across augmentations within a batch. When True, the within-trajectory loop in `trajectory_ranking_loss` is skipped entirely; `total_loss = recon + 0.5*qhalt + elw * cross_traj`. Documented negative at h=96 due to train (same-puzzle augs) ≠ eval (heterogeneous puzzles) distribution mismatch.

Ten model config fields control GRAM stochastic latent transitions (R7):
- **`gram_enabled`**: bool (default false). Enables GRAM prior/posterior VAE perturbation at every URM step. When false, `forward_trajectory` is unchanged.
- **`gram_beta`**: float (default 0.1). KL loss weight: `total_loss += gram_beta * mean_over_steps(KL_t)`.
- **`gram_logvar_min`**: float (default -5.0). Clamp floor for logvar output of prior/posterior MLPs.
- **`gram_logvar_max`**: float (default 2.0). Clamp ceiling for logvar.
- **`gram_mlp_hidden`**: int (default 64). Hidden width of prior/posterior MLPs (H→mlp_hidden→2H).
- **`gram_num_samples`**: int (default 8). Number of independent prior-sampled trajectories at eval for majority-vote and Q-halt best-of-N metrics.
- **`gram_latent_dim`**: int (default 0). R7c: per-example bottleneck dimension k. When >0, prior/posterior output [B, 2k] instead of [B, P+seq, 2H], z is sampled as [B, k], projected up via Linear(k→H) and broadcast across positions. When 0, uses R7a/R7b per-position full-H eps.
- **`gram_predecode`**: bool (default false). DEPRECATED in R7e — retained for backward-compat with old YAML configs but no longer read. R7e always decodes from clean u_t (the deterministic post-transformer state) before any perturbation.
- **`gram_detach_posterior_recon`**: bool (default false). When true, detaches eps_t for reconstruction loss so only KL shapes the posterior MLP. Guard against posterior encoding the answer via recon-loss gradients.
- **`gram_kl_warmup_steps`**: int (default 0). R7c2: linear ramp beta: 0 → gram_beta over N steps. 0 = no warmup.
- **`gram_free_bits`**: float (default 0.0). R7c2: per-batch nats floor for KL penalty. KL penalized as max(raw_kl, free_bits). 0 = off.
- **`gram_sigma_alpha`**: float (default 0.0). R7d: when >0, overrides learned sigma magnitude. Eps is normalized to unit norm per example and rescaled to α·‖Δ_t‖ (the deterministic update's per-position L2 norm, mean over positions). Provides calibration and automatic annealing. Logs `gram_sigma_effective`.
- **`gram_posterior_eval_probe`**: bool (default false). Diagnostic: run eval with posterior forced on (feeding labels) to confirm posterior leak. Logs `gram_posterior_eval_exact`.

Two pretrain config fields control gradient clipping:
- **`grad_clip_backbone`**: float (default 5.0). Max gradient norm for backbone parameters.
- **`grad_clip_energy_head`**: float (default 1.0). Max gradient norm for energy head parameters. Name-based filtering (`'energy_head' in param_name`) covers all energy head variants.

### Per-step metrics and step selection
Per-step metrics are computed inside `EnergyLossHead` for both train and eval: `step_k_accuracy`, `step_k_exact_accuracy`, `step_k_delta_norm`. Eval mode additionally computes stopping metrics: `qhalt_stop_step`, `qhalt_stop_accuracy`, `energy_stop_step`, `energy_stop_accuracy`.

**All primary eval metrics read final step N** (`all_logits[-1]`): `exact_accuracy`, `pass@k`, `maj@k`, `gram_majority_exact`, `gram_qhalt_bestof_exact`. Only `qhalt_stop_accuracy` and `energy_stop_accuracy` use cross-step selection (argmax across steps by confidence signal).

### Eval aggregation (evaluators/arc.py)
The N-augmentation loop lives OUTSIDE the model — the dataset provides 1000 augmentations per puzzle. `arc.py` collects predictions across augmentations:
1. Each prediction is inverse-augmented to canonical form and grid-hashed
2. Identical grids across augmentations are deduped; Q and energy confidence are averaged
3. **pass@K** (Q-based): sort unique grids by `(count, avg_q, max_q_log_prob, avg_energy_conf)` descending, check if ground truth is in top K
4. **pass@K** (energy-based): sort by `avg_energy_conf` descending
5. **maj@K**: Q-halt-weighted sampling (`softmax(logsigmoid(q))`), picks highest `q_log_prob` among the sample — this is NOT majority vote despite the metric name; it's Q-weighted best-of-N
6. **GRAM multi-trajectory eval** (`forward_gram_samples`) is a SEPARATE path that runs `M=gram_num_samples` extra forward passes per batch with independent prior samples — does NOT go through arc.py's augmentation dedup. Reports `gram_majority_exact` (per-position mode across M trajectories) and `gram_qhalt_bestof_exact` (trajectory with highest Q-halt)

### Standard backbone: R4e h=160 (single-module standard; best single-shot/pass@K depends on budget — see below)
**Standard single-module backbone** (cheapest fast-iteration baseline): depth=1, **h=160**, expansion=2, 8 steps, num_heads=4 (head_dim=40), attn_dropout=0.1, mlp_dropout=0.1. **~211K params**. `config/arch/urm_r4e_h160.yaml`. Results: **eval exact 23.72%** (step 8), **24.09% peak (step 6)**, train exact 56.25%, train/eval ratio 2.37×, pass@1 27.92%, pass@1000 48.05%. Runtime ~2h 38m on 3090. (At matched 320K optimizer steps the project's single-shot ceiling ~24–25.5% is a tie between H/L and flat h=192; **flat h=192 leads pass@K (pass@1000 74.9–78.3%)**. R8a is NOT the overall best — see the corrected hierarchy entry below.)

**Best single-shot (peak eval exact): R5a h=192** — 301K params, eval exact 24.64% (peak 24.86% @ step 7), pass@1000 53.25%. `config/arch/urm_r5a_h192.yaml`. Width-scaling returns are decelerating (0.73pp/sub-doubling here); h=256 would likely gain <0.5pp more.

**Best pass@K: R5c h=160 trained 120K steps** (vs 80K for R4e) — same 211K params, single-shot barely changes (23.89%) but **pass@1 33.12% / pass@100 55.84% / pass@1000 59.74%** — biggest ranked-metric jump in the project. Train/eval ratio widens 2.37× → 2.63×. `config/arch/urm_r5c_h160_long.yaml`, 1.5× training via CLI epochs=47385 + eval_interval=3159.

**Hierarchy (R8a) — CORRECTED 2026-06-16, NOT the overall best.** Separate-param fL/fH modules at h=128 (one decode per supervision step, detach-between-steps TRM recipe), **271K params**, 4× optimizer steps (320K) / 6h47m on 3090. `config/arch/urm_r8a_hl_h128.yaml`. R8a's raw numbers (seed 0: eval exact 25.40%, pass@1 32.47%, pass@1000 65.58%) initially read as a project record, **but the R8b controls showed both claims were compute/param artifacts:**
- **Single-shot: TIE at matched steps.** R8a 2 seeds (s0 25.40%, s2 24.15%; band 24.15–25.40) vs flat h=192 @ 320K steps (R8b-a, s0 24.60%, s1 24.92%; band 24.60–24.92) — overlapping bands = within seed noise.
- **pass@K: flat h=192 WINS at matched steps.** R8b-a pass@1000 74.9–78.3% vs R8a 57.8–65.6%. R8a's "record" was the 4× optimizer-step budget, not the architecture.
- **Not a fixed-param win.** Redesigned matched-param/step control R8b-f (H/L MLP-halved to 202K, Nsup=1, 80K steps) = 18.5–20.2% single-shot, *below* R4e h=160 (211K, 23.72%). (Original 137K-vs-R4d control was architecturally impossible — two attention stacks ≈131K alone.)
- **Decomposition (durable):** the H/L split is a single-shot lever (plateaus across Nsup: R8b-c/d/R8a = 25.46/25.74/25.40) and supervision-depth/opt-steps is a pass@K lever — 4th instance of "diversity helps voting, not the mode" (cf. loops=16, R5c, R4f).
- R8b-e detach ablation: unresolved (step-confounded), deprioritized. R8b-b (flat h=128 @ 320K = 20.36%): clean negative — extra steps don't rescue an under-width flat model.

R4e remains the cheapest single-module backbone for fast iteration. **R8c** (terminal GRAM noise on the hierarchy) is still worth running but as a *pass@K* experiment against the corrected bar (flat h=192 @ 320K, pass@1000 74.9–78.3%), not R8a's 65.58%. See `docs_hypotheses.md` "R8b results" (full) and the R8a correction banner.

**Width scaling curve (eval exact, single-shot, 80K steps)**: h=96 → 15.59%, h=128 → 21.25%, h=160 → 23.72%, h=192 → 24.64%. Decelerating but monotonic. pass@1000 scales faster than pass@1: h=96 40.91% → h=192 53.25%.

**h=96 is now legacy** — the R1-h96 checkpoint at `checkpoints/R1-h96-baseline-260414/step_80011.pt` was the "validated operating point" during R2/R3 but is dominated on every metric by R4e and above. Keep it for reproducibility/writeup reference only.

**h=64 (R1i) is deep legacy** — 35K params, 5.33% eval exact, 3.9× train/eval. Scaling h=64 → h=96 → h=160 delivered 5.33% → 15.59% → 23.72% eval exact at 35K → 76.6K → 211K params. Width is the effective lever on ARC-10×10.

**loops=16 is a trap at every width tested** (R4c h=96 and R5b h=128). Extended refinement produces clean delta-norm decay but polishes past the accuracy peak into worse fixed points — train/eval ratio widens substantially (2.73× at h=96, 2.81× at h=128), single-shot eval drops 2.21pp (h=96) or 0.85pp (h=128) vs loops=8 baseline. The pathology is width-modulated but not width-cured. Stay in loops=[6,10] unless the training signal changes. One partial upside: pass@1000 improves +3.24pp under loops=16 at h=128, consistent with "more trajectory degrees of freedom = more diverse candidates, worse single-shot."

### Scale-dependent findings (h=64 → h=96 inversion)
The R2 energy-head story at h=64 does NOT transfer to h=96:

1. **R2c inverted at scale.** At h=64, R2c (position_mlp energy head, elw=0.1) beat R1i by +1.6pp via multi-task regularization. At h=96, R2c-h96 LAGS R1-h96 by **−3.81pp** (11.78% vs 15.59%). Train exact also drops (36.3% → 34.0%), so the energy objective is consuming backbone capacity, not trading train for eval. The "structured multi-task regularization" benefit was a capacity-starvation crutch, not a universal mechanism.
2. **Ablation series A (A1/A2/A3) is still valid mechanistically** — random labels (A2) catastrophically destroy h=64 backbone, detach (A3) matches R1i baseline — but all A-series experiments were at h=64 and the conclusions about *strength* of regularization are scale-dependent.

### R4/R5 backbone probe findings (width wins, other axes don't)
After R2/R3 concluded that energy-based refinement doesn't help beyond URM, R4/R5 tested architectural axes on the backbone itself. Width was the only lever that worked.

1. **Failure mode analysis on R1-h96** (`logs/failure_modes_R1h96.txt`, `scripts/analyze_failure_modes.py`): 84% of wrong predictions "oscillating" (step-8 delta_norm > 0.003), ~0% stuck, 88% don't fire Q-halt. Q-halt is well-calibrated; R1-h96 doesn't sit in local minima.
2. **R4c reframed the "oscillation" finding.** At loops=16 on h=96, delta norms decay monotonically 5.32 → 0.17 (30× below the "oscillating" threshold). Hidden states are slowly relaxing toward fixed points, not cycling. The 0.003 threshold was too tight given the natural relaxation timescale. R5b confirmed the pathology generalizes: same shape at h=128, smaller magnitude.
3. **Delta norm ≠ correctness.** Wider models have *larger* step-8 delta norms but better accuracy (R1-h96 step-8 delta 0.52 / 15.59% exact; R4e h=160 step-8 delta 0.95 / 23.72% exact; R5a h=192 step-8 delta 1.22 / 24.64% exact). "Still moving at step 8" and "converged to the right answer" are orthogonal.
4. **XSA (R4b) neutral, registers (R4a) skipped, extended refinement (R4c/R5b) harmful.** The `num_registers` and `exclusive_attention` config fields exist and default to no-op; retained as documented architectural options.
5. **Regularization at h=128 (R4f) doesn't move eval.** Dropout 0.1→0.15, wd 0.1→0.15 produces tiny train-fit reduction and zero eval gain. pass@1000 does improve +1.94pp — heavier dropout = more diverse candidates.
6. **Longer training at h=160 (R5c) saturates single-shot but keeps boosting pass@K.** 80K → 120K steps gains +0.17pp on final eval exact but +5.20pp on pass@1, +9.74pp on pass@100, +11.69pp on pass@1000. Train/eval widens 2.37× → 2.63×. Productive memorization that surfaces through voting, not overfitting collapse. Q-halt accuracy actually dropped 83% → 80%, so the pass@K gain is not from better ranking — it's from a richer top-1 distribution across augmentations.
7. **Single-shot saturation point: h≈160-192 at 80K steps, ~24-25% eval exact.** No cheap lever (attention variant, loops, dropout, wd) breaks this ceiling. The two axes that still pay: wider model (decelerating) and longer training (pass@K only).

### Energy head training status — ranking noise is the mechanism; cross-trajectory is dead; trained energy function needed for MCMC
R2/R2b/R2c (h=64) and R2c-h96/R2g-h96/R2i-h96 (h=96) comprehensively tested trajectory ranking loss for energy head co-training. The story is now complete:

1. **Within-trajectory ranking has a step-index shortcut.** The head learns "step 6 > step 1" without inspecting hidden state quality. Train Spearman → −1.0, eval Spearman ≈ 0 at h=96 (+0.007). A3 (detach) confirmed: when gradient flow is blocked, eval Spearman is *better* (−0.264) — coupling drags the head toward step-identity features.
2. **Scale does not break the shortcut.** h=64 → h=96 made eval Spearman *worse* (−0.069 → +0.007). More head capacity just overfits the within-trajectory ordering harder.
3. **Ranking noise breaks the shortcut (R2g-h96).** Adding σ ~ U[0, 0.01] Gaussian noise to hidden states before the energy head scores them (reconstruction path unchanged) drove eval Spearman to **−0.227** — the first meaningful cross-input generalization in the project. Backbone cost 13.59% vs R1-h96's 15.59% (−2.0pp); energy pass@100 reached 5.84% but still below Q-halt's 31.82%. R2g is the mechanism; elw/σ sweeps at h=96 are the obvious next step if the energy head matters.
4. **Cross-trajectory ranking fails due to train/eval distribution mismatch (R2i-h96).** `puzzle_dataset._sample_batch` fills each training batch with 512 augmentations of ONE puzzle. Cross-trajectory ranking teaches within-puzzle augmentation discrimination, which anti-aligns with cross-puzzle eval ranking (eval Spearman +0.118, worse than R2c-h96). Clean negative result — structural shortcut removal without distribution matching is not enough. Fixing requires dataloader re-plumbing.
5. **Q-halt cannot serve as an energy function for MCMC (R3-diag).** Eval-only MCMC using `∂q_head(transformer(h + input_emb))/∂h` on R1-h96 shows: (a) no condition improves over URM-M exact accuracy (best delta +0.0001), (b) Q-halt is adversarially optimizable — at step_size=1.0 normalized, q shifts from −3.749 to +5.368 (sigmoid 0.023 → 0.996) while exact accuracy *drops*. Q-halt's gradient direction is orthogonal or adversarial to lm_head's decoding direction. A trained energy function with MCMC in the loop (second-order grads, dual reconstruction loss) is required.

**Implication for R3:** R3 must train a dedicated energy head *with MCMC in the training loop* (create_graph=True for second-order grads; dual reconstruction loss on both pre-MCMC and post-MCMC states). Reusing Q-halt as energy does not work. The EBT refinement mode in `models/urm/urm_energy.py` (`_mcmc_step`, `compute_joint_energy`) is the existing scaffolding for this.

## Setup

```bash
conda create -n urm python=3.10
conda activate urm
pip install -r requirements.txt
```

### Data preparation
Raw ARC-AGI JSON files live in `kaggle/combined/` (gitignored). To regenerate datasets at different grid sizes:
```bash
# 10x10 grids (100 tokens)
python -m data.build_arc_dataset \
  --input-file-prefix kaggle/combined/arc-agi \
  --output-dir data/arc1concept-aug-1000-size-10 \
  --subsets training evaluation concept \
  --test-set-name evaluation \
  --num-aug 1000 \
  --max-grid-size 10

# 15x15 grids (225 tokens)
python -m data.build_arc_dataset \
  --input-file-prefix kaggle/combined/arc-agi \
  --output-dir data/arc1concept-aug-1000-size-15 \
  --subsets training evaluation concept \
  --test-set-name evaluation \
  --num-aug 1000 \
  --max-grid-size 15
```

### Running tests
```bash
conda activate urm && python -m pytest tests/ -v
```

### Script boilerplate patterns
When writing smoke tests or one-off scripts:
- **Metadata**: `json.load(open(os.path.join(DATA_PATH, "train", "dataset.json")))` → `PuzzleDatasetMetadata(**data)`. There is no `.load()` method.
- **Dataset split names**: `"train"`, not `"training"`
- **Model loading**: `load_model_class("urm.urm_energy@ARCModel")` — not `load_model_class(get_model_source_path(...))`
- **DataLoader yields tuples**: `(set_name, batch, global_batch_size)`, not bare batches. Unpack with `_, batch, _ = next(dataloader)`.