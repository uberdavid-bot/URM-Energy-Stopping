# Experiment Hypotheses Log

## Prior Experiments (archived — conducted under previous project framing)

These experiments used an over-parameterized model (hidden=128) on 10×10 grids where URM converged in 1-2 steps. MCMC was implemented incorrectly in soft-embedding space with detached gradients between steps. Results are preserved for reference but should not directly inform expectations for the redesigned experiments.

- **Exp 0 (Baseline URM, hidden=128)**: 15.9% composite at 10K steps, 48.2% converged. Strong baseline, but model converges too fast for refinement to help.
- **Exp 1 (Contrastive-only energy)**: Energy gap collapsed to ~0. Contrastive loss alone is insufficient.
- **Exp 2 (DSM)**: Superseded. DSM trains on wrong distribution; unnecessary given tractable second-order gradients.
- **Exp 3a (MCMC refined-only loss)**: 0% accuracy. Refined-only reconstruction loss destroys URM learning. Dual loss is mandatory.
- **Exp 3b (MCMC dual loss)**: mcmc_improvement=0. But MCMC was in soft-embedding space with detached gradients — two critical bugs.
- **Exp 4 (Trajectory supervision)**: Energy gap stable at 0.85 but trajectory quality spread collapsed as URM converged too fast.

See `docs_hypotheses_archived.md` for full details of prior experiments.

---

## New Experiment Series — Implicit vs Explicit Iterative Refinement

### Critical bug fix: inner/outer loop simplification (2026-04-10/11)

Experiments R1a–R1g used `loops=8` which controlled BOTH the inner recurrence loop in `ARCBackbone.forward()` AND the outer halting threshold in `ARCModel.forward()`. This meant each puzzle got 8×8=64 total recurrence passes, and per-step metrics only captured the last 8 (passes 57–64), which appeared flat because the model had already converged.

**Fix**: Simplified to one step per `forward()` call for all modes (URM, EBT, hybrid). Removed the inner loop entirely — `ARCBackbone.forward()` now does a single transformer pass. The outer loop in pretrain.py calls `forward()` repeatedly until halted, computing per-step exact accuracy and delta norms at each step. All three modes use the same halting logic, making per-step metrics directly comparable. All R1a–R1g results are invalid and are being re-run.

### Root cause of flat per-step accuracy + deep supervision fix (2026-04-11)

Root cause of flat per-step accuracy: `ARCBackbone.forward()` detached hidden states between carry-based steps (`hidden_states.detach()` at line 171), preventing cross-step gradient flow. Each step was independently trained as a single-pass model with shared weights — there was no learning signal for "produce intermediate representations that later steps can improve."

**Fix**: Replaced carry-based outer loop with flat `forward_trajectory()` that runs all N steps in a single call with NO `.detach()` between steps. Gradients flow through the full trajectory. Added deep supervision: every step t gets reconstruction loss weighted by `(t+1)/N` (linear ramp), plus Q-halt BCE loss at every step. This gives the model a direct signal to improve across steps — earlier steps produce coarser representations, later steps refine them.

Key changes:
- `ARCModel.forward_trajectory(batch, N)` — new primary entry point, runs N recurrence steps with full gradient flow
- `EnergyLossHead.forward(batch)` — computes deep supervision loss over the full trajectory in a single call
- Carry-based loop removed entirely (ModelCarry, initial_carry, ARCBackbone.forward(), halting logic)
- Stopping criteria (Q-halt convergence, energy convergence) are evaluated post-hoc on the full trajectory at eval time — not used during training
- Per-step metrics (accuracy, exact accuracy, delta norm) computed inside EnergyLossHead for both train and eval
- Reference: TRM paper (Jolicoeur-Martineau, 2025) found deep supervision to be the single largest contributor to recurrence benefit, doubling accuracy

### Experiment R1 — Right-sizing the backbone (R1a–R1g + grid sweep + R1-full) — SUPERSEDED by R1h

R1a–R1g and the grid-size sweep were a search for a scale at which URM recurrence showed multi-step convergence (a per-step accuracy ramp from step 1→N). **Every configuration produced a flat per-step curve** (1–4% variation) regardless of capacity or problem difficulty:
- **Capacity axis**: R1a (h=64, 0.6% pass@1 — too small), R1b (h=96), R1c (h=128 exp=2, 0% pass@1), R1e (h=128 exp=2 @80K, flat at every checkpoint), R1f (depth=1 h=128 exp=2, flat). Reducing hidden size, expansion, or depth all hit a capacity cliff (near-zero pass@1) without producing the convergence curve.
- **Difficulty axis (grid sweep, h=128/exp=4)**: R1d (15×15, too hard) plus grids 10–14. Harder grids dropped pass@K steadily but never produced the ramp (see table).
- **Training budget**: R1-full (h=128/exp=4/depth=2, 80K steps) reached **25.3% pass@1 / 85.9% token acc** — strong and fully trained — but the per-step curve was *even flatter* (0.6% variation). Undertraining was not the cause. That model was 15× larger (530K params) and converged in 1 step.

### Grid Sweep Summary

| Grid | seq | Token acc | Step variation | Peak step | pass@1 | pass@100 |
|------|-----|-----------|---------------|-----------|--------|----------|
| 10×10 | 100 | 58.5% | 2.1% | 5 | 0.0% | 14.9% |
| 11×11 | 121 | 63.4% | 1.0% | 7 | 0.0% | 14.6% |
| 12×12 | 144 | 61.2% | 2.4% | 7 | 0.9% | 12.7% |
| 13×13 | 169 | 60.5% | 1.4% | 5 | 0.7% | 8.0% |
| 14×14 | 196 | 59.6% | 2.1% | 6 | 0.0% | 7.2% |
| 15×15 | 225 | 55.1% | 3.8% | 6 | 0.0% | 4.2% |

**Root cause — resolved by R1h (below).** The flat curves were NOT a capacity or difficulty problem. They were caused by the `.detach()` between carry-based recurrence steps (see "Root cause of flat per-step accuracy + deep supervision fix" above). Each step trained independently as a shared-weight single-pass model, so there was no learning signal to "produce intermediate representations that later steps improve." R1h replaced the carry-based outer loop with `forward_trajectory()` (no detach, deep supervision) and the monotonic per-step ramp appeared immediately. All R1a–R1g numbers are superseded — they stand only as the negative control that motivated deep supervision. R1g (the carry-based d=1/h=64 run) was never completed; R1h reran the same config under the fixed code.

---

### Experiment R1h — depth=1, h=64, exp=2, deep supervision (first run with cross-step gradient flow)
Date: 2026-04-11
Script: `scripts/train_r1h_deep_sup.sh`
Config: `config/arch/urm_r1g_d1_h64.yaml` — depth=1, h=64, 4 heads (head_dim=16), expansion=2, 8 recurrence steps, batch 512, 10×10 grids, 80K steps (31590 epochs), constant LR (3e-4) after 100-step warmup, EMA 0.999. MLP inter=88 (granularity=8). ~35K transformer params. eval_interval=2106 epochs (15 checkpoints). stablemax_cross_entropy, bfloat16.

**This is the first run with deep supervision + cross-step gradient flow.** All prior R1 experiments (R1a–R1g) used the old carry-based outer loop that detached hidden states between steps — each step was independently trained as a single-pass model with shared weights. R1h uses `forward_trajectory()` which runs all 8 steps in a single call with NO `.detach()` between steps. Deep supervision applies weighted reconstruction loss at every step (linear ramp `(t+1)/N`) plus Q-halt BCE at every step.

Hypothesis: Deep supervision provides a per-step learning signal and cross-step gradient flow enables the model to learn to distribute computation across steps. Unlike the old detached training where each step had identical behavior (producing flat per-step curves), gradients from later steps now flow into earlier steps, creating a direct learning signal for "produce intermediate representations that later steps can improve." We expect to see a monotonic accuracy ramp from step 1 to step 8, unlike all prior R1 experiments which showed 0.3–3.8% variation (flat).

Expected outcome: Per-step accuracy should show clear monotonic improvement from step 1 to step 8. The step-8 accuracy should exceed what R1g achieves (TBD — R1g not yet run with old code). If the ramp emerges, this validates that the flat curves were caused by detached gradients, not architectural limitations, and opens the path to R2/R3 refinement comparisons.

Reference: R1g (same config, old carry-based code) — pending. TRM paper (Jolicoeur-Martineau, 2025) found deep supervision to be the single largest contributor to recurrence benefit, doubling accuracy.

### Result
**Deep supervision works — monotonic per-step accuracy ramp confirmed. Phase 1 complete.** 35,275 params. Wandb: `R1h-deepsup-d1-h64-260411` ([link](https://wandb.ai/uberdavid-personal/arcagi/runs/tyn03n4l))

**Eval per-step accuracy (final checkpoint, 80K steps):**

| Step | Token Acc | Exact Acc | Delta Norm |
|------|-----------|-----------|------------|
| 1 | 66.8% | 0.13% | — |
| 2 | 74.7% | 0.38% | 0.0080 |
| 3 | 77.3% | 1.43% | 0.0042 |
| 4 | 78.4% | 3.04% | 0.0027 |
| 5 | 78.8% | 3.61% | 0.0018 |
| 6 | **78.9%** | **3.76%** | 0.0014 |
| 7 | 78.9% | 3.61% | 0.0011 |
| 8 | 78.7% | 3.16% | 0.0009 |

**12.1% token accuracy gain step 1→6. 29× exact accuracy improvement (0.13% → 3.76% peak at step 6).** Monotonically increasing through step 6, slight decline at 7–8. Prior R1 experiments had <2% step variation.

Train per-step exact accuracy (final batch): 3.9% → 8.6% → 12.3% → 17.2% → 19.9% → 19.5% → 20.7% → 19.1%. Train overfits significantly vs eval (20.7% vs 3.76% peak exact).

pass@K (Q-halt): 5.2% @1, 5.8% @2, 10.4% @5, 15.6% @10, 22.7% @100, 24.0% @1000.
pass@K (energy): 0% @1, 0% @10, 1.9% @100, 14.3% @1000. Energy ranking far worse — energy head is untrained in URM mode.

Stopping metrics: qhalt_stop_step=7.5 (2.6% acc), energy_stop_step=6.3 (3.2% acc). Energy stopping is measuring hidden state convergence (via shared backbone layers), not learned energy structure.

**Conclusion:** Deep supervision + cross-step gradient flow is the fix for flat per-step curves. The model learns to distribute computation across 8 steps, with clear monotonic improvement from step 1 through step 6. The slight decline at steps 7–8 suggests the model may benefit from fewer steps or that the linear weight ramp over-weights late steps where overfitting occurs. The train/eval gap (20.7% vs 3.76% exact) indicates significant overfitting at this model size — a capacity increase or regularization may help generalization. Phase 1 is complete: we have a validated architecture and training setup where multi-step convergence emerges, enabling Phase 2 (energy training via trajectory supervision).

---

### Experiment R1i — Dropout regularization (prerequisite for R2 retry)
Date: 2026-04-11
Script: `scripts/train_r1i_dropout.sh`
Config: `config/arch/urm_r1i_dropout.yaml` — same as R1h (d=1, h=64, exp=2, 8 steps) + attn_dropout=0.1, mlp_dropout=0.1.
Hypothesis: Dropout closes the train/eval exact accuracy gap (23.2% vs 2.9% in R1h / 3.8% in R1h eval peak). The energy head's failure to generalize in R2 was caused by backbone overfitting, not energy head design. With a regularized backbone, trajectory ranking should produce eval Spearman correlation closer to train.
Expected outcome: Train exact accuracy decreases (expected with dropout). Eval exact accuracy increases or stays similar. Train/eval gap shrinks substantially. Per-step monotonic improvement preserved.
Success criterion: Train/eval exact accuracy ratio < 3:1 (vs ~8:1 in R1h). If met, re-run R2 on this backbone.
Fallback: If dropout=0.1 kills learning (eval accuracy drops below R1h), retry with dropout=0.05. If that also fails, scale to h=96 with dropout.

### Result
**Dropout closes the gap — eval exact accuracy 5.33% (vs 3.76% without dropout).** 35,210 params. Wandb: `R1i-dropout-d1-h64-260411` ([link](https://wandb.ai/uberdavid-personal/arcagi/runs/lmzfasu2))

| Step | Token Acc | Exact Acc | Delta Norm |
|------|-----------|-----------|------------|
| 1 | 67.4% | 0.06% | — |
| 2 | 74.8% | 0.26% | 0.0075 |
| 3 | 78.0% | 1.91% | 0.0040 |
| 4 | 79.1% | 4.02% | 0.0024 |
| 5 | 79.6% | 5.04% | 0.0016 |
| 6 | **79.7%** | **5.33%** | 0.0011 |
| 7 | 79.7% | 5.32% | 0.0009 |
| 8 | 79.6% | 5.12% | 0.0007 |

Train exact accuracy: 19.7% (vs R1h 19.1%). Train/eval ratio: 3.9:1 (vs R1h 6.0:1). Per-step monotonic improvement preserved. pass@K (Q-halt): 5.2% @1, 16.2% @10, 21.4% @100, 22.1% @1000.

**Conclusion:** Dropout=0.1 successfully reduces overfitting without hurting learning. Eval exact accuracy improved 42% (3.76% → 5.33%). Train/eval ratio compressed from 6:1 to 3.9:1. This is the new standard backbone for energy experiments.

---

### Experiment R2 — Energy verifier via trajectory ranking (first-order)
Date: 2026-04-11
Script: `scripts/train_r2_trajectory.sh`
Config: `config/arch/urm_r2_trajectory.yaml` — Same backbone as R1h (d=1, h=64, exp=2, 8 steps). Co-train energy head alongside URM using trajectory ranking loss. First-order only — no MCMC, no create_graph=True. All-pairs weighted margin loss across URM trajectory steps: quality_gap * F.relu(E(better) - E(worse) + margin). energy_loss_weight=0.1, ranking_margin=0.1. Separate gradient clipping: energy head max_norm=1.0, backbone max_norm=5.0.
Hypothesis: The energy head, trained via trajectory ranking on URM hidden states, learns to assign lower energy to better hidden states (higher reconstruction accuracy). This produces a verifier that outperforms Q-halt for pass@K reranking — without requiring any MCMC or second-order gradients.
Expected outcome: Energy-accuracy Spearman correlation > 0.5 throughout training. Active ranking pairs stay > 30% of 28 total. Energy reranking improves pass@K over Q-halt at some K values.
Key diagnostics to log:
- `trajectory_quality_first`, `trajectory_quality_last`, `active_pairs` (from step 0)
- Energy-accuracy Spearman correlation per eval
- Cosine similarity between ∇_hidden E and direction toward best trajectory hidden state (R3 readiness signal — does energy gradient point toward better states?)
Inspired by: Exp 4 (trajectory supervision worked when quality spread existed), EBT paper Section 2.1 (verification easier than generation).
Risk: Shared backbone means trajectory ranking gradients modify URM weights — monitor for URM regression. Quality spread on training data may collapse faster than on eval data due to train/eval gap (20.7% vs 3.76% exact in R1h).

### Result
**Energy head learns correct ordering — Spearman ρ = -0.48, all 28 pairs active. URM NOT regressed. Energy reranking far worse than Q-halt.** 35,210 params. Wandb: `R2-trajectory-d1-h64-260411` ([link](https://wandb.ai/uberdavid-personal/arcagi/runs/m3fzbof3))

**Eval per-step accuracy (final checkpoint, 80K steps):**

| Step | Token Acc | Exact Acc | Delta Norm |
|------|-----------|-----------|------------|
| 1 | 66.9% | 0.10% | — |
| 2 | 74.6% | 0.35% | 0.0080 |
| 3 | 77.4% | 1.38% | 0.0043 |
| 4 | 78.5% | 3.25% | 0.0026 |
| 5 | 78.9% | 3.89% | 0.0018 |
| 6 | **79.0%** | **3.87%** | 0.0014 |
| 7 | 78.9% | 3.57% | 0.0011 |
| 8 | 78.8% | 2.93% | 0.0009 |

**No URM regression vs R1h baseline.** Per-step accuracy curve is nearly identical to R1h (66.8%→78.9% vs 66.9%→78.8% token acc; 0.13%→3.76% vs 0.10%→3.87% peak exact). The trajectory ranking loss at weight=0.1 does not interfere with URM training. Training speed: 7.0 it/s (R1h: ~5.8 it/s — faster due to different batch scheduling).

**Energy head diagnostics (training):**

| Metric | Step 336 | Step 7K | Step 39K | Step 78K |
|--------|----------|---------|----------|----------|
| Spearman ρ | -0.22 | -0.69 | -0.98 | -1.00 |
| Active pairs | 28/28 | 28/28 | 28/28 | 28/28 |
| Cosine sim | -0.12 | -0.05 | -0.10 | -0.11 |

Train Spearman rapidly reaches -0.98 to -1.0 (perfect negative correlation: lower energy = higher quality). All 28 pairs remain active throughout training. Cosine similarity is consistently negative (-0.05 to -0.12), indicating energy gradients point toward better hidden states (R3 favorable).

**Energy head diagnostics (eval):**

| Checkpoint | Spearman ρ | Active | Cosine | Energy pass@100 | Energy pass@1K |
|------------|-----------|--------|--------|-----------------|----------------|
| 1 (5.3K) | -0.13 | 28 | +0.01 | 2.6% | 4.5% |
| 3 (16K) | -0.57 | 28 | -0.01 | 1.3% | 7.8% |
| 6 (32K) | -0.55 | 28 | -0.02 | 2.6% | 14.9% |
| 9 (48K) | -0.52 | 28 | -0.01 | 1.3% | 13.0% |
| 12 (64K) | -0.50 | 28 | -0.01 | 1.3% | 12.3% |
| 15 (80K) | -0.48 | 28 | -0.01 | 1.3% | 12.3% |

Eval Spearman stabilizes at -0.48 to -0.55 (moderately negative). Significantly weaker than training (-0.98), indicating the energy head generalizes poorly to eval data. Cosine similarity is near zero on eval (vs -0.10 on train), suggesting the energy gradient signal doesn't generalize well.

**pass@K comparison (final checkpoint):**

| K | Q-halt | Energy |
|---|--------|--------|
| 1 | 5.8% | 0% |
| 10 | 16.9% | 0% |
| 100 | 22.7% | 1.3% |
| 1000 | 26.0% | 12.3% |

Energy reranking is **dramatically worse** than Q-halt at all K values. At pass@100: 22.7% vs 1.3%. At pass@1000: 26.0% vs 12.3%. The energy head learns the correct ordering on training data (ρ = -1.0) but doesn't generalize to eval — this is a verification overfitting problem.

**Stopping comparison:**
- Q-halt stop: step 7.4, accuracy 2.68%
- Energy stop: step 7.1, accuracy 3.07%

Energy stopping slightly outperforms Q-halt stopping (3.07% vs 2.68%) by stopping earlier (7.1 vs 7.4 steps). This is marginal.

**Conclusion:** The trajectory ranking loss successfully trains the energy head without regressing URM performance. On training data, the energy head achieves near-perfect correlation with hidden state quality (ρ → -1.0). However, the energy head **overfits badly** to training trajectories — eval Spearman is only -0.48, and energy reranking is far worse than Q-halt for pass@K. The shared backbone architecture means the energy head sees training-specific hidden state patterns that don't transfer to eval.

Key finding: verification via trajectory ranking works mechanistically (the energy head learns to rank steps correctly) but doesn't generalize across puzzles. The energy function doesn't capture abstract quality — it memorizes training-specific patterns. This suggests trajectory ranking alone is insufficient; the energy head needs exposure to diverse hidden states (which MCMC in R3 would provide by generating varied trajectories) or a different training signal that encourages generalization (e.g., puzzle-independent features).

The cosine similarity diagnostic is weakly negative on train (-0.10) and near-zero on eval, suggesting MCMC gradients would provide marginal directional signal at best. R3 may still be worth trying because MCMC training would give the energy head a fundamentally different training distribution (gradient-optimized hidden states vs fixed URM trajectories).

---

### Experiment R2b — Energy verifier via trajectory ranking (dropout backbone)
Date: 2026-04-12
Script: `scripts/train_r2b_trajectory_dropout.sh`
Config: `config/arch/urm_r2b_trajectory_dropout.yaml` — same as R2 + attn_dropout=0.1, mlp_dropout=0.1 from R1i.
Hypothesis: R2's energy head overfitting (train Spearman -1.0 vs eval -0.48) was caused by backbone overfitting (train/eval exact accuracy ratio 6:1). R1i reduced this to 3.7:1 via dropout. With a regularized backbone, the energy head should learn more generalizable quality features, improving eval Spearman and energy pass@K.
Expected outcome: Eval Spearman correlation improves from -0.48 toward -0.7+. Energy pass@K becomes competitive with Q-halt at some K values. URM eval metrics match or exceed R1i (5.3% exact accuracy). Active pairs remain high.
Success criterion: Energy reranking improves pass@K over Q-halt at some K values (R2.5 gate). Eval Spearman < -0.6.
Risk: Dropout may not be sufficient — energy head generalization may require fundamentally different architecture (separate parameters from backbone) rather than just backbone regularization.

### Result
**Eval Spearman improved to -0.585 (vs R2's -0.484). Energy ranking still fails. URM matches R1i baseline.** 35,210 params. Wandb: `R2b-traj-dropout-d1-h64-260412` ([link](https://wandb.ai/uberdavid-personal/arcagi/runs/d21szemv))

| Step | Token Acc | Exact Acc | Delta Norm |
|------|-----------|-----------|------------|
| 1 | 67.4% | 0.04% | — |
| 2 | 75.2% | 0.60% | 0.0076 |
| 3 | 78.2% | 2.27% | 0.0040 |
| 4 | 79.3% | 4.72% | 0.0024 |
| 5 | 79.6% | 5.41% | 0.0016 |
| 6 | **79.7%** | **5.49%** | 0.0011 |
| 7 | 79.7% | 5.35% | 0.0009 |
| 8 | 79.6% | 5.04% | 0.0007 |

Train/eval ratio: 3.9:1 (matches R1i). Eval Spearman: -0.585 (improved from R2's -0.484). Train Spearman: -0.905. Cosine similarity: -0.013 (eval), -0.057 (train). pass@K (Q-halt): 3.9% @1, 19.5% @10, 22.7% @100, 24.7% @1000. pass@K (Energy): 0% @1, 0% @10, 1.3% @100, 11.7% @1000.

**Conclusion:** Dropout improved eval Spearman modestly (-0.484 → -0.585) but energy pass@K is still dramatically worse than Q-halt. The energy head can rank within-trajectory steps but cannot discriminate across different inputs/puzzles. Dropout helped the backbone but didn't solve the fundamental energy ranking problem.

#### R2b Energy Ranking Strategy Comparison (eval-only)
Tested alternative eval-time ranking signals from R2b checkpoint (step 80K):

| Ranking Strategy | pass@1 | pass@2 | pass@5 | pass@10 | pass@100 | pass@1000 |
|---|---|---|---|---|---|---|
| Q-halt | 12.3% | 12.3% | 16.9% | 20.8% | 23.4% | 23.4% |
| -E_final (current) | 0.6% | 0.6% | 1.9% | 1.9% | 14.9% | 23.4% |
| Energy drop (E1-E8) | 0.6% | 0.6% | 0.6% | 0.6% | 15.6% | 23.4% |
| -E_step6 (best step) | 0.0% | 0.0% | 1.9% | 1.9% | 14.9% | 23.4% |

**Interpretation:** All energy ranking strategies converge at pass@1000 (23.4%, same as Q-halt) — the energy head doesn't filter out correct predictions, it just can't rank them. Q-halt dominates at all practical K values (12.3% pass@1 vs 0.0-0.6%). Energy drop (E1-E8) is slightly better at pass@100 (15.6% vs 14.9%) but no better otherwise. The energy head with trajectory ranking doesn't learn a useful ranking signal regardless of which step's energy we use. The problem isn't which energy value to use — it's that the energy function doesn't capture prediction quality in a generalizable way.

---

### Experiment R2c/d/e — Position-aware energy head cascade
Date: 2026-04-12

Cascade of increasing energy head complexity. Run in order, stop when energy pass@K beats Q-halt.

**Root cause of R2/R2b failure:** The energy head is `mean_pool -> Linear(64,1)` (65 params). Mean pooling destroys spatial information critical for ARC — whether a prediction is correct depends on *which positions* are wrong, not the average hidden state. Alternative eval-time ranking strategies (energy drop, best-step energy) confirmed this isn't a calibration issue — the features themselves lack discriminative power.

**R2c — Per-position MLP -> sum (~2K new params)**
Config: `urm_r2c_pos_mlp.yaml`. Replace mean_pool -> linear with per-position `Linear(64,32) -> SiLU -> Linear(32,1)` then sum across positions. Tests whether spatial preservation plus nonlinearity is sufficient.
energy_head_type: position_mlp

**R2d — Conv1d + per-position MLP (`urm_r2d_pos_conv.yaml`, `position_conv_mlp`)** — SKIPPED, see R2c decision.
**R2e — Dedicated attention + per-position MLP (`urm_r2e_pos_attn.yaml`, `position_attn_mlp`)** — SKIPPED, see R2c decision.

Success criterion (same for all): Energy pass@K > Q-halt pass@K at any K.
Key diagnostics: eval Spearman, energy pass@K, URM per-step accuracy (monitor for regression).

### Result
**R2c: Best URM yet (6.95% eval exact) but energy ranking still fails. Eval Spearman collapsed to -0.069.** 37,258 params. Wandb: `R2c-pos-mlp-d1-h64-260412` ([link](https://wandb.ai/uberdavid-personal/arcagi/runs/rbbrk0fh))

| Step | Token Acc | Exact Acc | Delta Norm |
|------|-----------|-----------|------------|
| 1 | 67.3% | 0.07% | — |
| 2 | 75.2% | 0.57% | 0.0076 |
| 3 | 78.3% | 3.18% | 0.0041 |
| 4 | 79.5% | 5.86% | 0.0024 |
| 5 | 79.8% | 6.80% | 0.0016 |
| 6 | **79.9%** | **6.95%** | 0.0011 |
| 7 | 79.9% | 6.87% | 0.0009 |
| 8 | 79.8% | 6.51% | 0.0007 |

Train/eval ratio: 3.3:1 (best yet). Eval Spearman: **-0.069** (collapsed vs R2b's -0.585). Train Spearman: -0.958. pass@K (Q-halt): 4.5% @1, 20.1% @10, **26.0%** @100, **29.2%** @1000. pass@K (Energy): 0% @1, 0% @10, 2.6% @100, 16.2% @1000.

**Paradox:** The position-aware energy head produces the best backbone (6.95% eval exact, Q-halt pass@100=26.0% vs R2b's 22.7%) while completely failing at its intended job (eval Spearman near zero). The energy co-training gradient helps as a multi-task regularizer even though the energy function doesn't generalize. Energy pass@K improved slightly (16.2% vs 11.7% at pass@1000) but is still far from Q-halt (29.2%).

**Decision:** Energy ranking has failed across linear (R2/R2b) and position-aware (R2c) heads. The within-trajectory ranking signal (Spearman) doesn't transfer to cross-input ranking (pass@K). R2d/R2e are unlikely to change this — more energy head capacity makes the Spearman *worse* on eval (more overfitting). The cascade should stop here.

R2d: Skipped — R2c showed more capacity worsens eval Spearman.
R2e: Skipped — same reasoning.

---

### Experiment R2.5 — Energy reranking + stopping (eval only)
Date: TBD
Config: No new training. Use R2-trained checkpoint. Score URM pass@K candidates by energy. Compare to Q-halt ranking and stopping.
Hypothesis: Learned energy function is a better confidence signal than Q-halt for selecting among multiple URM predictions.
Expected outcome: Energy reranking improves pass@K over Q-halt on at least some K values. Energy convergence stopping selects a step closer to peak accuracy than Q-halt stopping.
Success criterion: This is the first publishable result if it works — "learned energy verification beats learned halting for iterative reasoning."
Gate for R3: If energy reranking shows no improvement AND cosine similarity diagnostic from R2 is low (energy gradients don't point toward better states), skip R3 (MCMC won't help either). If reranking works but cosine similarity is low, energy is a good verifier but not a good landscape — R3 may still fail.

### Result
TBD

---

### Experiment R3 — MCMC refinement: hybrid URM + MCMC (conditional on R2.5)
Date: TBD
Config: M URM steps + K MCMC steps at matched total compute (M+K = N). Start with M = N-2 (most URM, little MCMC) and decrease M. Second-order gradients via create_graph=True. EBT-style regularization: Langevin noise during training (drop at inference), step size annealing, randomized step count. Dual reconstruction loss (unrefined + refined) — non-negotiable per Exp 3a.
Hypothesis: MCMC refinement in hidden space, guided by the energy landscape trained in R2, provides complementary optimization that improves predictions beyond what additional URM steps achieve. The energy landscape, now trained through both trajectory ranking (R2) and MCMC optimization (R3), develops smooth gradient structure.
Expected outcome: mcmc_improvement > 0. Hybrid accuracy > pure URM accuracy at matched total steps.
Inspired by: EBT paper Section 3.3 (energy landscape regularization), IREM (initialization matters for energy minimization). All prior experiments showed MCMC fails on fully-converged URM; M < N ensures URM is not converged when MCMC starts.
Risk: Second-order gradients may cause training instability. MCMC may be a worse version of additional URM steps — same hidden space but without attention's inductive bias.

### Result
TBD

---

### Experiment R3b — Pure EBT ablation (optional, contingent on R3)
Date: TBD
Config: All MCMC steps, no URM. Use 1 URM step as initialization (counted in budget) since cold start from input_embeddings unlikely to work on discrete ARC grids.
Hypothesis: Pure energy minimization alone cannot solve ARC — attention-based processing provides essential inductive biases for spatial pattern recognition.
Expected outcome: Pure EBT << URM accuracy. This is an ablation for the paper, not a primary experiment.

### Result
TBD

---

### Ablation Series A — Why does energy co-training improve the backbone?

R2c discovered that energy co-training with trajectory ranking improves the backbone by 30% (6.95% vs 5.33% eval exact) even though the energy function itself doesn't generalize (0% energy pass@10, eval Spearman -0.069). These ablations isolate the mechanism.

**Hypothesis:** The trajectory ranking loss provides useful gradient diversity through the shared backbone layers, acting as multi-task regularization. This is tested by varying the loss weight (A1), replacing the signal with random noise (A2), and blocking gradient flow to the backbone (A3).

#### A1 — Energy loss weight sweep
Configs: `ablation_a1_elw001.yaml` (0.01), `ablation_a1_elw005.yaml` (0.05), `ablation_a1_elw020.yaml` (0.2), `ablation_a1_elw050.yaml` (0.5). R2c used 0.1.
Question: Is there a sweet spot for `energy_loss_weight`, or does the backbone improvement scale monotonically? If flat across a wide range → gradient direction matters, not magnitude. If peaked → optimal regularization strength exists. If monotonically increasing → more energy gradient = more regularization.

#### A2 — Random auxiliary head (shuffled quality labels)
Config: `ablation_a2_random.yaml`. Same as R2c but quality labels randomly permuted each forward pass.
Question: Does the backbone improvement require *correct* trajectory ordering, or does *any* auxiliary gradient through the energy head help? If backbone improves similarly → mechanism is pure gradient diversity / multi-task regularization. If backbone improvement disappears → the trajectory ordering signal specifically helps.

#### A3 — Frozen energy head (detached hidden states)
Config: `ablation_a3_detach.yaml`. Same as R2c but hidden states detached before energy head — energy head trains but gradients don't flow into backbone.
Question: Does the backbone improvement require gradient flow from the energy head *into* the backbone? If backbone improvement disappears → the mechanism is gradient flow through shared layers (the energy loss modifies backbone weights). If backbone still improves → having extra parameters / forward computation alone helps (unlikely but would be surprising).

#### Expected interpretation matrix:

| A1 shape | A2 result | A3 result | Interpretation |
|----------|-----------|-----------|---------------|
| Peaked ~0.1 | A2 < R2c | A3 ≈ R1i | Trajectory-specific gradient regularization at optimal strength |
| Flat | A2 ≈ R2c | A3 ≈ R1i | Any auxiliary gradient through energy head helps; not trajectory-specific |
| Flat | A2 < R2c | A3 ≈ R1i | Trajectory ordering needed, but robust to weight |
| Any | A2 ≈ R2c | A3 ≈ R2c | Extra parameters help (not gradient flow) — very unlikely |

### Results

#### A1 — Energy loss weight sweep (partial: A1a–A1c complete, A1d running)

| Experiment | elw | Eval Exact | Train Exact | Train/Eval | Spearman | Q-halt pass@1 | Q-halt pass@10 | Q-halt pass@100 |
|-----------|-----|-----------|------------|-----------|----------|--------------|---------------|----------------|
| R1i (baseline) | 0.0 | 5.33% | 20.8% | 3.9x | — | — | — | 22.1% |
| A1a | 0.01 | 6.17% | 20.90% | 3.39x | -0.189 | 5.19% | 22.08% | 26.62% |
| A1b | 0.05 | 6.06% | 22.46% | 3.71x | -0.087 | 6.49% | 20.13% | 24.68% |
| R2c (baseline) | 0.1 | 6.95% | 22.9% | 3.3x | -0.069 | — | — | 29.2% |
| A1c | 0.2 | 6.80% | 21.88% | 3.22x | +0.050 | 5.19% | 20.13% | 25.97% |
| A1d | 0.5 | **4.67%** | 14.84% | 3.17x | +0.213 | 7.79% | 15.58% | 20.13% |

**A1 interpretation (complete):** The A1 sweep reveals an **inverse-U shape** with a peak around elw=0.1–0.2:
- **elw ∈ [0.01, 0.2]**: Broad plateau at 6.06–6.95% eval exact, all above R1i's 5.33%. Even 0.01 weight helps substantially (+16% over R1i).
- **elw = 0.5**: Catastrophic regression to 4.67% — below R1i baseline. Train exact also collapses (14.8% vs 20–23% at lower weights). The energy loss dominates and starves the reconstruction objective.
- **Energy Spearman flips sign** across the sweep: -0.189 (0.01) → -0.087 (0.05) → -0.069 (0.1, R2c) → +0.050 (0.2) → +0.213 (0.5). Higher weight actively anti-aligns energy with quality on eval, even though train Spearman stays near -1.0 — classic memorization without generalization.
- **A1d energy pass@100 jumped to 12.3%** (vs ~1–3% elsewhere). Interesting because the backbone is worse overall — suggests extreme weight forces some energy structure at the cost of LM quality.
- **Conclusion:** R2c's choice of elw=0.1 was near-optimal. The mechanism is genuine regularization with a finite capacity budget, not a direction you can push arbitrarily.

#### A2 — Random auxiliary head (shuffled quality labels, elw=0.1)

| Metric | R1i (baseline) | R2c (real labels, elw=0.1) | **A2 (random labels, elw=0.1)** |
|---|---|---|---|
| Eval exact | 5.33% | 6.95% | **1.31%** |
| Train exact | 20.8% | 22.9% | 6.25% |
| Train/eval ratio | 3.9x | 3.3x | 4.8x |
| Pass@1 / @10 / @100 / @1000 | — | — / — / — / 29.2% | 0.65% / 11.0% / 14.9% / 15.6% |
| Train Spearman | — | ~-1.0 | +0.167 |
| Eval Spearman | — | -0.069 | -0.029 |
| Energy pass@1 / @5 / @100 / @1000 | — | ~0 / 0 / ~0 / ~0 | 0 / 0 / 0.013 / 0.156 |
| Q-halt accuracy (eval) | — | — | 98.5% |

**A2 interpretation: catastrophic regression.** Random trajectory labels don't just fail to help — they actively destroy the backbone. Eval exact collapses to 1.31% (75% below R1i), train exact collapses to 6.25%, and pass@1000 drops to 15.6% (below R1i's 22.1%). The random-label gradient injects destructive noise into shared backbone features that the reconstruction objective cannot fully correct over 80K steps. This cleanly rules out the "any auxiliary gradient helps" hypothesis — maps to the `A2 < R2c` row of the interpretation matrix.

#### A3 — Frozen energy head (detached hidden states, elw=0.1)

| Metric | R1i (baseline) | R2c (coupled, elw=0.1) | **A3 (detached, elw=0.1)** |
|---|---|---|---|
| Eval exact | 5.33% | 6.95% | **5.67%** |
| Train exact | 20.8% | 22.9% | 21.3% |
| Train/eval ratio | 3.9x | 3.3x | 3.76x |
| Pass@1 / @10 / @100 / @1000 | — / — / — / 22.1% | — / — / — / 29.2% | 5.19% / 17.5% / 24.7% / 28.6% |
| Train Spearman | — | ~-1.0 | -0.976 |
| Eval Spearman | — | -0.069 | -0.264 |
| Energy pass@1 / @5 / @100 / @1000 | — | ~0 / 0 / ~0 / ~0 | 0 / 0 / 0.013 / 0.162 |
| Q-halt accuracy (eval) | — | — | 92.5% |

**A3 interpretation: eval exact snaps back to R1i baseline.** Detaching hidden states before the energy head eliminates R2c's backbone gain — eval exact drops from 6.95% to 5.67% (within noise of R1i's 5.33%), and train/eval ratio returns to baseline. The energy head still learns its within-trajectory ranking task near-perfectly (train Spearman -0.976) using frozen backbone features, confirming the detach is working as designed. Notable secondary finding: **eval Spearman is actually better when detached** (-0.264 vs R2c's -0.069) — coupling to the backbone drags the energy head toward puzzle-specific features the backbone is learning, hurting cross-input generalization. Still not discriminative enough to recover energy pass@1/5 > 0. Asterisk: pass@1000 stays high at 28.6% (between R1i's 22.1% and R2c's 29.2%), suggesting the detached auxiliary still perturbs Q-halt dynamics slightly — worth caveating as a secondary effect on one seed.

#### Combined A1/A2/A3 conclusion

The three ablations together give a tight mechanistic explanation for R2c's ~1.6pp eval-exact gain over R1i:

| Alternative hypothesis | Ruled out by |
|---|---|
| "Wrong weight, just retune" | **A1** — inverse-U peaked at elw=0.1–0.2; elw=0.5 collapses the backbone |
| "Any auxiliary gradient regularizes" | **A2** — random-label gradient drops eval exact 75% (5.33% → 1.31%) |
| "Extra parameters / independent head helps" | **A3** — detached head matches R1i, not R2c |

**Conclusion: energy co-training is *structured* multi-task regularization.** It requires both (a) a correctly-ordered trajectory ranking signal and (b) that signal flowing as gradient into the shared backbone at roughly the right strength. The trajectory-ordering task shapes backbone features in a way generic auxiliary losses cannot, but only when the backbone is on the receiving end of that gradient. This is the `A2 < R2c | A3 ≈ R1i | Peaked A1` row of the interpretation matrix — the tightest possible story.

---

### Experiment A4 — Recurrence noise as backbone regularizer

Dropout=0.1 improved eval exact from 3.76% to 5.33% (R1i). This tests whether additive Gaussian noise in the recurrence loop is an alternative or complementary mechanism.

**Motivation:** Dropout zeros random features; noise perturbs all features continuously. Noise also has a connection to Langevin dynamics — if the recurrent process is implicitly minimizing an energy landscape, noise injection regularizes that landscape. This may have downstream benefits for energy head training if we later add trajectory ranking.

#### A4a — Recurrence noise only (no dropout)
Config: `ablation_a4a_noise.yaml`. σ=0.005, attn_dropout=0, mlp_dropout=0. No energy head.
Hypothesis: Recurrence noise provides regularization comparable to dropout by preventing the model from relying on precise hidden state features that don't generalize.
Success criterion: Eval exact accuracy > 4.5% (within 85% of R1i's 5.33%).

#### A4b — Recurrence noise + dropout (reduced strength)
Config: `ablation_a4b_noise_dropout.yaml`. σ=0.003, attn_dropout=0.05, mlp_dropout=0.05. No energy head.
Hypothesis: Noise and dropout are complementary — dropout regularizes individual features, noise regularizes the trajectory dynamics. Combined at reduced individual strength, they should outperform either alone.
Success criterion: Eval exact accuracy > 5.33% (beats R1i).

#### Hyperparameter rationale
- **A4a σ=0.005**: R1h delta norms range from 0.008 (step 2) to 0.0009 (step 8), averaging ~0.004 at mid-trajectory. σ=0.005 means noise magnitude is comparable to one refinement step — enough to regularize without overwhelming the signal.
- **A4b combined**: Both mechanisms reduced to half-ish of full strength. dropout=0.05 (half of R1i's 0.1), noise=0.003 (60% of A4a's 0.005). Splits the regularization budget between two complementary mechanisms.

#### Key metrics
- Eval exact accuracy (peak step and step 8)
- Train/eval ratio
- Per-step accuracy curve shape (is the monotonic ramp preserved?)
- Delta norms (does noise change convergence dynamics?)

### Results

Both A4 experiments completed at 80K steps, 35,210 params.

| Config | σ noise | Dropout | Eval exact (step 8) | Peak eval exact | Train exact | T/E ratio | Pass@1000 |
|--------|---------|---------|--------------------|-----------------|-----------  |-----------|-----------|
| R1h (no reg) | 0 | 0 | 3.76% | — | ~22.6% | 6.0× | — |
| A4a (noise only) | 0.005 | 0 | 3.34% | 3.96% (step 6) | 22.27% | 6.67× | 23.38% |
| A4b (noise+dropout) | 0.003 | 0.05 | 4.19% | 4.80% (step 6) | 21.29% | 5.08× | 28.57% |
| R1i (dropout only) | 0 | 0.1 | 5.33% | — | 20.8% | 3.9× | 22.1% |

Per-step eval exact (monotonic ramp preserved, peak at step 6 for both):

| Step | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|------|---|---|---|---|---|---|---|---|
| A4a | 0.14% | 0.37% | 1.26% | 3.26% | 3.85% | 3.96% | 3.72% | 3.34% |
| A4b | 0.08% | 0.36% | 2.28% | 4.49% | 4.75% | 4.80% | 4.61% | 4.19% |

Delta norms essentially unchanged from R1h — noise at σ=0.005 doesn't disrupt convergence dynamics.

**Conclusion: Noise is not a useful backbone regularizer at this scale.** A4a (noise only) performs at or below the unregularized R1h baseline. A4b (noise + reduced dropout) sits between R1h and R1i but below R1i — trading dropout strength for noise is a net loss. Dropout=0.1 remains the standard backbone regularizer.

**Key secondary finding: A4b pass@1000 = 28.6%** — matching A3's 28.6% and approaching R2c's 29.2%, despite worse single-shot eval exact than R1i. This is the second time (after A3) that adding stochasticity to hidden states improves candidate diversity under Q-halt reranking without improving the mode. Pass@K and single-shot accuracy respond to different regularization mechanisms — a useful finding for the paper.

**Important distinction: A4 does NOT test ranking noise.** A4 asked "does noise in the recurrence loop regularize the backbone?" — answer: no, dropout is better. The ranking noise idea (R2g) asks a different question: "does noising hidden states before the energy head scores them break the step-index shortcut in trajectory ranking?" That's about the energy head's training signal, not backbone regularization. The energy head never existed in A4. The step-index shortcut (confirmed by A3's better eval Spearman when decoupled: -0.264 vs R2c's -0.069) is a property of how the ranking loss interacts with deterministic trajectories. Ranking noise remains untested and its motivation is fully intact.

The Langevin-dynamics analogy for backbone regularization is dead. But noise injection into the energy head's view of hidden states (ranking noise) is a separate mechanism targeting a different failure mode and should be tested after scaling experiments confirm the capacity story.

---

### Experiment R1-h96 — Scaled baseline (h=96, depth=1, dropout=0.1)
Date: 2026-04-14
Script: `scripts/train_h96_scale.sh`
Config: `config/arch/urm_r1_h96_baseline.yaml` — d=1, h=96, 4 heads (head_dim=24, flash-attn verified), exp=2, 8 steps, attn_dropout=0.1, mlp_dropout=0.1. No energy head. **~76.6K params (2.2× R1i's 35K)**. VRAM at batch=512 smoke-tested at 3.64 GB — well within budget.

**Motivation:** A1d showed the energy head can learn cross-input ranking at h=64 but only by sacrificing reconstruction quality (eval exact 4.67% vs 6.95% at elw=0.1). The 35K-param model can't do both tasks. Scaling to h=96 (~80K params) tests whether additional capacity resolves this trade-off.

**Critical gate:** Must show multi-step convergence (monotonic per-step accuracy ramp, >5% variation step 1→6). R1f showed h=128/d=1 (without deep supervision) one-step converged. h=96/d=1 with deep supervision is untested — if it one-step converges, R2c-h96 is pointless (no trajectory to rank) and we'll need h=80 or more steps or reduced expansion.

Hypothesis: h=96 with deep supervision maintains multi-step convergence (like h=64) while achieving higher absolute accuracy due to increased capacity. Expected eval exact > 7% (scaling from R1i's 5.33%).

Key measurements: per-step exact accuracy curve, eval exact (peak and step 8), pass@K, VRAM usage, throughput (it/s).

### Result
**Massive scaling win — eval exact 15.59%, pass@1000 40.91%.** 76K params. Runtime: 1h 42m.

| Step | Token Acc | Exact Acc | Delta Norm |
|------|-----------|-----------|------------|
| 1 | 67.58% | 0.24% | — |
| 2 | 78.89% | 5.44% | 0.0105 |
| 3 | 82.43% | 11.60% | 0.0055 |
| 4 | 83.47% | 13.97% | 0.0034 |
| 5 | 83.79% | 15.22% | 0.0023 |
| 6 | 83.83% | 16.08% | 0.0016 |
| 7 | 83.75% | **16.09%** | 0.0012 |
| 8 | 83.61% | 15.59% | 0.00098 |

Multi-step convergence confirmed: +15.85pp exact accuracy step 1→7. Train exact: 36.33%. Train/eval ratio: 2.33× (best yet — overfitting decreased at larger scale). pass@K (Q-halt): 20.78% @1, 31.17% @10, 34.42% @100, 40.91% @1000.

**Conclusion:** h=96 is the validated operating point. 2.2× params (35K → 76K) → 2.9× eval exact (5.33% → 15.59%). The capacity ceiling at h=64 was real and severe. All future experiments should use h=96 as the baseline.

---

### Experiment R2c-h96 — Trajectory ranking at h=96 (position-aware energy head)
Date: 2026-04-14
Script: `scripts/train_h96_scale.sh` (second experiment)
Config: `config/arch/urm_r2c_h96_pos_mlp.yaml` — same backbone as R1-h96 + energy_loss_weight=0.1, position_mlp energy head, energy_head_hidden=32.

**Contingent on R1-h96 showing multi-step convergence.**

Hypothesis: At 2× capacity, the model can serve both reconstruction and energy ranking without the trade-off seen at h=64. Energy pass@K should be non-trivial (>5% at pass@100) while eval exact matches or exceeds R2c's 6.95%.

**Key comparison:**
- vs R2c (h=64): Does energy ranking improve with more capacity?
- vs A1d (h=64, elw=0.5): Does scaling resolve the capacity trade-off that A1d exposed?

Success criteria (ordered by importance):
1. Eval exact ≥ R2c's 6.95% (capacity helps reconstruction)
2. Energy pass@100 > 5% (first practical cross-input energy ranking)
3. Eval Spearman < -0.3 (energy head generalizes better than R2c's -0.069)
4. Per-step monotonic ramp preserved

Key diagnostics: eval exact, energy pass@K, eval Spearman, train Spearman, backbone eval vs R1-h96 (isolate energy co-training effect at new scale).

### Result
**Energy co-training HURTS at h=96 — eval exact 11.78% vs R1-h96's 15.59%.** 80K params. Runtime: 4h 39m.

| Step | Exact Acc |
|------|-----------|
| 1 | 0.12% |
| 2 | 4.73% |
| 3 | 10.47% |
| 4 | 11.93% |
| 5 | **12.50%** |
| 6 | 12.42% |
| 7 | 12.20% |
| 8 | 11.78% |

Train exact: 33.98%. Train/eval ratio: 2.88×. pass@K (Q-halt): 18.18% @1, 29.87% @10, 34.42% @100, 35.71% @1000. Energy pass@100: 4.55% (vs R2c h=64 ~1.3%). Eval Spearman: +0.007 (statistically independent of quality, worse than R2c's -0.069).

**Inversion finding:** At h=64, R2c beat R1i by +1.6pp. At h=96, R2c-h96 lags R1-h96 by -3.8pp. The trajectory ranking benefit was a capacity-starvation effect — the auxiliary loss provided gradient regularization that helped an underpowered backbone, but at h=96 where the backbone has sufficient capacity, the energy objective actively competes for representational budget. Train exact ALSO drops (36.33% → 33.98%), confirming the energy head isn't trading train for eval — it's consuming capacity that would otherwise serve reconstruction. This is NOT a universal multi-task regularization mechanism; it was a crutch for a capacity-starved model.

**Energy head still fails:** Eval Spearman moved from -0.069 (h=64) to +0.007 (h=96). More capacity gave the energy head more parameters to overfit the within-trajectory ranking without transferring to cross-input quality. The step-index shortcut is robust to scale.

**Implication:** elw=0.1 at h=96 is in the "starving reconstruction" regime (like elw=0.3-0.5 at h=64). The trajectory ranking training signal itself needs to change — either ranking noise to break the shortcut, or cross-trajectory pairs where the shortcut doesn't apply.

---

### Experiment R2g-h96 — Ranking noise at h=96
Date: 2026-04-14
Script: `scripts/train_r2g_r2i_h96.sh`
Config: `config/arch/urm_r2g_h96_ranking_noise.yaml` — h=96 backbone + trajectory ranking with `ranking_noise_sigma=0.01`, `energy_loss_weight=0.05`, position_mlp energy head.

**Motivation:** The step-index shortcut (confirmed by A3, unchanged at h=96) lets the energy head learn "step 6 > step 1" without inspecting hidden state quality. Ranking noise adds Gaussian noise to hidden states before the energy head scores them, corrupting the precise features that encode step identity while preserving coarse quality differences. The energy head is forced to learn noise-invariant quality features.

**Key design choices:**
- σ ~ Uniform(0, 0.01) per step (fresh sample each step): average σ=0.005, comparable to mid-trajectory delta norms (0.003-0.01 at h=96).
- Noise only affects energy head inputs — reconstruction loss, Q-halt loss, and quality labels all use the clean hidden states.
- elw=0.05 (half of R2c-h96's 0.1) to limit reconstruction impact in a regime where any energy weight already hurts.
- Quality labels computed from the clean forward pass — noise doesn't change the ranking targets, only the features used to predict them.

Hypothesis: Ranking noise breaks the step-index shortcut, forcing the energy head to learn features that generalize across inputs. Eval Spearman should improve significantly from R2c-h96's +0.007.

Success criteria:
1. Eval exact ≥ 14% (backbone not significantly hurt)
2. Eval Spearman < -0.2 (energy head generalizes)
3. Energy pass@100 > 10% (first practical cross-input energy ranking)

### Result
**Ranking noise partially works — first-ever meaningful cross-input energy generalization.** 79,650 params. Runtime: 4h 40m.

| Step | Exact Acc |
|------|-----------|
| 1 | 0.29% |
| 2 | 3.29% |
| 3 | 10.27% |
| 4 | 12.83% |
| 5 | 13.62% |
| 6 | **13.88%** |
| 7 | 13.82% |
| 8 | 13.59% |

Train exact: 32.62%. Train/eval ratio: 2.40× (nearly matches R1-h96's 2.33×, much better than R2c-h96's 2.88×). pass@K (Q-halt): 16.23% @1, 28.57% @10, 31.82% @100, 37.01% @1000. Energy pass@K: 0 @1, 0 @5, 0 @10, **5.84% @100**, 25.97% @1000. Train Spearman: −0.958. **Eval Spearman: −0.227** (vs R2c-h96's +0.007).

**Success criterion scorecard:**
- ✅ Eval Spearman < −0.2 (achieved −0.227 — the mechanism works)
- ❌ Eval exact ≥ 14% (achieved 13.59%, missed by 0.4pp)
- ❌ Energy pass@100 > 10% (achieved 5.84%, short of the "practical ranking" bar)

**Interpretation:** Ranking noise is directionally correct and measurably breaks the step-index shortcut — the first energy head in the project with meaningful negative eval Spearman at h=96. But at σ=0.01 / elw=0.05 the backbone still pays −2.0pp vs R1-h96 (on training capacity, not overfitting — train exact also drops from 36.3% to 32.6%), and the ranking precision is still well below Q-halt. Energy pass@K stays below practical reranking thresholds because the negative Spearman is weak (−0.23 vs Q-halt's implicit strong ordering).

**What this unlocks:** A tighter elw sweep (0.02, 0.03, 0.05-done, 0.075) at h=96 should find a setting where the backbone recovers to R1-h96 levels while preserving the negative Spearman. A σ sweep (0.005, 0.01-done, 0.02, 0.03) could sharpen the ranking at the cost of more backbone noise. R2g is the most promising energy-head follow-up in the R2 series.

---

### Experiment R2i-h96 — Cross-trajectory ranking at h=96 (cross-traj only, no within-traj)
Date: 2026-04-14
Script: `scripts/train_r2g_r2i_h96.sh` (second experiment)
Config: `config/arch/urm_r2i_h96_cross_traj.yaml` — h=96 backbone + `cross_trajectory=true`, `energy_loss_weight=0.1`, position_mlp energy head.

**Motivation:** Cross-trajectory ranking creates pairs where step index is held constant by construction. For the same recurrence step t, compare hidden state quality across different augmentations of the same puzzle. The energy head literally cannot use step depth as a shortcut because both items in every pair share the same step.

**Cross-trajectory only — within-trajectory ranking is dropped entirely.** Deep supervision in the reconstruction path already teaches step-wise improvement (weighted per-step reconstruction + Q-halt losses with `(t+1)/N` linear ramp). The within-trajectory ranking term is redundant for the backbone AND is precisely the source of the step-index shortcut diagnosed in A3 and R2c-h96 (eval Spearman +0.007 despite perfect train Spearman). Keeping within-traj alongside cross-traj would re-inject the shortcut the cross-traj term is designed to avoid. So R2i runs cross-trajectory as the *only* energy-head training signal.

**Why elw bumped to 0.1 (from the initial R2g setting of 0.05):** Cross-trajectory gradients are constructive — they push the backbone toward features that discriminate quality across same-depth augmentations, which is aligned with the reconstruction objective (same-depth augmentations that solve the puzzle should look different from augmentations that don't, regardless of step). Within-trajectory gradients at h=96 competed for capacity (R2c-h96 inversion), but cross-trajectory gradients should reinforce rather than compete. The higher weight pushes harder on the cross-traj signal when it's the only ranking term in play.

**Pipeline finding that makes this free:** `puzzle_dataset._sample_batch` already fills each training batch with augmentations of a single puzzle (batch=512, num_aug=1000, append_size=512 on the first iteration, loop exits). So intra-batch same-step pairs are naturally same-puzzle cross-augmentation pairs. No dataloader change, no extra forward passes — cross-trajectory pairs reuse the per-example energies already computed for the within-trajectory ranking loss. VRAM cost is a [B, B]=512² pairwise matrix per step (negligible vs the transformer forward pass).

**Implementation:** At each step t, compute the [B, B] all-pairs quality-diff and energy-diff matrices. For every `quality_diff > 0` pair, penalize `F.relu(energy_diff + margin)`, weighted by `quality_diff` as the gap. Mean over valid pairs per step, then mean over active steps. In the code path, when `cross_trajectory=True` the within-trajectory loop in `trajectory_ranking_loss` is skipped entirely — `total_loss = recon_loss + 0.5 * qhalt_loss + elw * cross_traj_loss`.

**Why this is orthogonal to ranking noise:** Ranking noise corrupts shortcut features but keeps the same within-trajectory pairs (step i vs step j). Cross-trajectory creates entirely new same-step pairs where the shortcut doesn't apply. If hidden states genuinely lack quality-discriminative features at matched depth, both fail. But A3's eval Spearman of -0.264 with the detached head suggests discriminative features DO exist in natural hidden states — the coupled head just doesn't learn to use them because the shortcut is easier.

**Key design choices:**
- Cross-trajectory only, no within-trajectory ranking.
- [B, B] all-pairs at each step. At B=512 this is ~131K potential pairs per step × 8 steps. Most will be ties or small gaps; `quality_diff > 0` filters strict pairs, `quality_diff` weights them.
- elw=0.1 (higher than R2g's 0.05) — cross-trajectory gradients are constructive so the bigger weight should help, not hurt.
- Quality measured against each augmentation's own ground truth.
- Diagnostics logged: `cross_traj_active_pairs` (strictly-beaten pair count) and `cross_traj_quality_std` (std of quality across the B augmentations per step, averaged across steps). If `cross_traj_quality_std` ≈ 0 across training, augmentations have nearly identical quality and the signal is empty — kill early.

Hypothesis: Cross-trajectory pairs force the energy head to learn quality features that transfer across inputs, since the step-index shortcut is structurally eliminated.

Success criteria: same as R2g-h96.

### Result
**Cross-trajectory-only fails via train/eval distribution mismatch — eval Spearman +0.118 (anti-aligned).** 79,650 params. Runtime: 4h 40m.

| Step | Exact Acc |
|------|-----------|
| 1 | 0.21% |
| 2 | 3.69% |
| 3 | 10.08% |
| 4 | 11.38% |
| 5 | 12.46% |
| 6 | **12.84%** |
| 7 | 12.57% |
| 8 | 11.99% |

Train exact: 33.40%. Train/eval ratio: 2.79×. pass@K (Q-halt): 18.18% @1, 29.87% @10, 34.42% @100, 37.01% @1000. Energy pass@K: 0 @1, 0 @5, 0 @10, **2.60% @100**, 17.53% @1000. Train cross_traj_active_pairs per forward: 962K. Train cross_traj_quality_std per forward: 0.113. Eval cross_traj_active_pairs: 807K. Eval cross_traj_quality_std: 0.065. **Eval Spearman: +0.118** (worse than R2c-h96's +0.007 — the head is anti-aligned with eval quality).

**Mechanism working but misdirected.** All diagnostic evidence shows the cross-trajectory mechanism ran as designed: within_active_pairs = 0 (within-trajectory correctly disabled), cross_traj_active_pairs ≈ 962K/forward at train and 807K at eval, cross_traj_quality_std > 0 at both train and eval (there IS real quality variance across augmentations to train on). Train-time diagnostics look fine. The problem is not implementation — it's distribution.

**Root cause: train ≠ eval distribution for the energy head.** `puzzle_dataset._sample_batch` fills each *training* batch with 512 augmentations of one puzzle. Cross-trajectory ranking teaches the head "within this puzzle's augmentation family, which augmentation is better-solved at this step?" — features that discriminate rotations/reflections of one specific puzzle can be highly puzzle-specific. Eval batches, however, contain heterogeneous puzzles, and `energy_accuracy_spearman` ranks across *different* inputs. The features the head learned (within-puzzle augmentation discriminators) do not transfer to cross-puzzle quality discrimination, and at +0.118 they actively *anti*-align.

**Success criterion scorecard:**
- ❌ Eval exact ≥ 14% (achieved 11.99%, essentially tied with R2c-h96's 11.78%)
- ❌ Eval Spearman < −0.2 (achieved +0.118 — worse than baseline R2c-h96)
- ❌ Energy pass@100 > 10% (achieved 2.60% — regression from R2c-h96's 4.55%)

**Interpretation:** Cross-trajectory ranking is a **clean negative result** for the paper. It demonstrates that structural shortcut removal is insufficient when the training distribution is narrower than the eval distribution. Fixing the distribution mismatch requires re-plumbing `_sample_batch` to mix multiple puzzles per training batch, which (a) halves effective examples-per-puzzle and (b) is a substantial data pipeline change. The elw=0.1 bump (based on the "cross-traj gradients are constructive" hypothesis) did not help — train exact also dropped by 2.9pp vs R1-h96, confirming cross-traj gradients are no more constructive than within-trajectory gradients when the train distribution is wrong.

**Comparison to R2g-h96**: maps cleanly to the interpretation matrix row "noise works, cross-traj doesn't" → R2g is the mechanism for breaking the shortcut. Cross-trajectory is dead without a dataloader change.

---

### Experiment R3-diag — Eval-only MCMC diagnostic using Q-halt as energy function
Date: 2026-04-15
Script: `scripts/eval_qhalt_mcmc.py`
Checkpoint: R1-h96-baseline-260414 (step 80011, EMA weights — the best backbone: 15.59% eval exact)
Results TSV: `results/qhalt_mcmc_eval.tsv`

**Motivation:** The energy head failed as a verifier (R2 series). But Q-halt already provides a well-calibrated pointwise quality signal — so rather than training a new energy landscape, use Q-halt's pre-sigmoid logit as the energy function for MCMC. Take gradient of Q-halt confidence w.r.t. hidden states, step toward higher confidence. This isolates the MCMC-refinement question from the energy-training question: does *any* gradient-based hidden-space optimization improve predictions beyond URM recurrence, using the best available quality signal?

**Grid:** M ∈ {4, 5, 6} URM steps, K ∈ {1, 2, 4} MCMC steps, step_size ∈ {1e-4, 1e-3, 1e-2, 0.1, 0.3, 1.0}, ±normalized gradient. 108 conditions total.

**Two implementation issues that had to be resolved before the grid ran:**
1. **Gradient localization.** A naive `grad(q_head(hidden[:, 0]).sum(), hidden)` gives a gradient nonzero only at position 0 (the puzzle-embedding slice). `lm_head(hidden)[:, P:]` then discards position 0, so the MCMC update cannot change decoded tokens by construction — the literal spec produces zero change in predictions regardless of step size (verified in a 5-batch sanity run). **Fix:** route Q-halt through one transformer probe at each MCMC step: `grad(q_head(transformer(hidden + input_emb)[:, 0]).sum(), hidden)`. Autograd propagates the gradient through attention back to every position, so the update reaches the token positions lm_head decodes. One forward per MCMC step, preserving matched compute with (M+K) URM.
2. **Step-size grid too small.** Initial sanity run with the spec grid {1e-4, 1e-3, 1e-2} flipped 0.05% of tokens at the largest value — far below anything that can move exact accuracy. The gradient magnitude was still dominated by position 0 (L2 = 18.9) and only weakly leaked to token positions (L2 = 0.38). Extended to {1e-4, 1e-3, 1e-2, 0.1, 0.3, 1.0} to find the regime where predictions actually change. 1.0 with normalized gradient flips ~2.6% of tokens.

### Result
**Q-halt is not a useful energy function for MCMC refinement.** The failure criterion was hit exactly as specified:

- **Best delta vs URM-M (does MCMC improve the starting point?): +0.0001 exact.** Across all 108 conditions, no configuration improves over M-step URM by more than a single puzzle. Most conditions produce 0.0000 or negative deltas.
- **Best delta vs URM-(M+K) (matched-compute): +0.0203 at M=6, K=4, step_size=0.1, norm=0.** This is a **red herring, not an MCMC win**. URM-10 exact (0.1406) is worse than URM-6 (0.1608) because R1-h96 peaks at step 6 and degrades at steps 7–8+ (confirmed in the R1-h96 per-step table). So MCMC at M=6 "wins" vs URM-(6+4) only by *failing to move the hidden state* — it effectively freezes at step 6 while pure URM runs past the peak. Not a refinement effect.
- **Adversarial Q-halt optimization confirmed.** At large step sizes, Q-halt confidence soars while exact accuracy drops:

| M | K | step_size | norm | q_before → q_after | exact_before → exact_after |
|---|---|---|---|---|---|
| 4 | 4 | 1.0 | 1 | −3.749 → **+5.368** | 0.1397 → **0.1303** |
| 5 | 4 | 1.0 | 1 | −3.626 → **+5.491** | 0.1522 → **0.1440** |
| 6 | 4 | 1.0 | 1 | −3.601 → **+5.539** | 0.1608 → **0.1534** |

At step_size=1.0 K=4 normalized, Q-halt's sigmoid moves from ~0.023 to ~0.996 — a 40× increase in stated confidence — while exact accuracy drops ~0.7–0.9pp. Q-halt is being successfully fooled into high confidence in regions of hidden-state space where lm_head decoding is equal or worse.

- **The "sweet spot" is no movement.** The smallest step sizes (1e-4, 1e-3) produce 0.0000 delta because the hidden state barely changes; step_size=0.1 is approximately neutral; step_size ≥ 0.3 begins hurting. There is no regime where Q-halt-directed MCMC helps.

**Key diagnostic evidence on the two failure modes:**
- **Gradient imbalance:** Even with the transformer probe, gradient L2 at position 0 (puzzle-emb slice, ~18.9) is ~50× larger than at token positions (~0.38). Attention leaks signal to token positions but weakly. Normalized gradient fixes the per-position magnitude but the *direction* at token positions is still dominated by features optimized for Q-halt rather than lm_head decoding.
- **Manifold mismatch:** Q-halt's gradient direction does not align with the direction that improves lm_head decoding. Q-halt was trained to predict "is this hidden state's argmax correct?" pointwise — it reads out from the puzzle-emb token after a full URM step. The features that make Q-halt confident are NOT the features that make lm_head decode the correct answer. Optimizing Q-halt's readout is orthogonal (or adversarial) to improving the decoded prediction.

### Conclusion

**Pure Q-halt gradient MCMC does not improve predictions at any (M, K, step_size) condition on the R1-h96 backbone.** The literal failure criterion from the experiment spec is satisfied: MCMC accuracy ≤ URM accuracy at all conditions AND Q-halt confidence increases adversarially as step size grows. This rules out the cheapest version of hidden-space refinement using the existing quality signal.

**What this means for R3.** R3 (trained MCMC with dual loss and second-order gradients) is NOT obviated by this result — the failure here is specifically about using a *pointwise classifier trained on unmoved hidden states* as an energy function after-the-fact. An energy function trained *with MCMC in the loop* (create_graph=True, dual reconstruction loss) would be co-adapted to its own gradient direction, which is exactly the property Q-halt lacks. The docs_architecture MCMC design (energy head + dual loss) is the right path; the shortcut of "reuse Q-halt as energy" does not work.

**What this tells us about R1-h96's trajectory.** The best step is step 6 (0.1608 exact) and the model degrades over steps 7–8. The fact that Q-halt-optimized MCMC can't recover this suggests the degradation isn't fixable by staying in the same "quality" basin — moving toward higher Q-halt confidence takes you *away* from the lm_head decoding optimum. The degradation is a fundamental backbone issue (likely: later steps over-refine into puzzle-specific features that lose generality), not an off-manifold wandering that MCMC could reverse.

**Recommendation:** Do not pursue Q-halt-gradient MCMC further. If R3 is pursued, it must train a dedicated energy function with MCMC in the training loop. Otherwise, focus on R2g-series extensions (elw/σ sweeps) or accept that the energy-refinement path is paper-ready as a negative result with clean ablations.

---

### Experiment R3 — Hybrid URM + MCMC training at h=96
Date: 2026-04-15
Script: `scripts/train_r3_hybrid_h96.sh`
Config: `config/arch/urm_r3_hybrid_h96.yaml` — depth=1, h=96, 4 heads, expansion=2, 8 total steps (5 URM + 3 MCMC), dropout=0.1. Linear energy head (mean pool → Linear(96, 1)). MCMC step_size=0.01 (normalized, randomized per training step in [step/3, step]). Langevin noise σ=0.003 during training only. No trajectory ranking loss (`energy_loss_weight=0.0`) — energy head trained purely through MCMC reconstruction loss via `create_graph=True`. Separate gradient clipping: backbone=5.0, energy_head=1.0.

**This is the core experiment of the project.** Every prior energy-head failure had a specific, diagnosable cause:
1. Contrastive collapse (Exp 1) → solved by trajectory ranking / deep supervision.
2. Step-index shortcut (R2c/R2c-h96) → not applicable, no trajectory ranking.
3. Train/eval distribution mismatch (R2i-h96) → not applicable, no cross-trajectory ranking.
4. Position-0 gradient bottleneck (R3-diag) → solved by full-sequence `compute_joint_energy` (mean pool over all positions, not the puzzle-emb token alone).
5. Manifold mismatch between Q-halt readout and lm_head decoding (R3-diag) → solved by `create_graph=True` training on MCMC-moved states, which forces the energy landscape to be co-adapted to its own gradient direction.

R3 addresses all five by construction. The energy head learns through its own optimization process: reconstruction loss on MCMC-refined predictions flows back through `create_graph` into the energy head, forcing it to learn a landscape where gradient descent produces better hidden states.

**Training signal flow:**
- Steps 1–5 (URM): standard deep supervision (reconstruction + Q-halt BCE, weighted by `(t+1)/8`). First-order gradients only. These steps are protected from MCMC interference.
- Steps 6–8 (MCMC): hidden states are refined by energy gradient descent with `create_graph=True`. Deep supervision applies reconstruction loss at each MCMC step. This reconstruction loss has a computational graph that includes the energy head — backpropagation through this graph trains the energy head to produce a landscape where descent improves predictions.
- Dual loss is automatic: URM steps get their own reconstruction loss (protecting URM learning), and MCMC steps get separate reconstruction loss (training the energy landscape). No explicit dual loss term needed.

**Implementation notes:** `_mcmc_step` now takes `mcmc_langevin_noise` and `mcmc_random_step_size` from config. Training path: `effective_step = step * Uniform(1/3, 1)` when random, then `hidden = hidden - effective_step * normalized(grad) + langevin_noise * randn`. Eval path: deterministic step, no noise, detach between steps to save memory. `EnergyLossHead` gained hybrid-only metrics: `mcmc_improvement` (Δ exact accuracy from URM endpoint to final MCMC step), `mcmc_urm_end_energy`, `energy_decrease` (final energy − URM endpoint energy), and per-MCMC-step energy `mcmc_step_{k}_energy`.

**VRAM safety:** 5-batch smoke test at batch 512 completed one train-eval cycle without OOM. Full-run estimate: ~8–12 GB based on create_graph overhead. Fallback config (batch 256, epochs 63180, eval_interval 4212) documented in the training script header if OOM appears mid-run.

Hypothesis: The energy head, trained through MCMC optimization (`create_graph=True`), learns a landscape where gradient descent in hidden space improves predictions beyond what URM recurrence achieves at matched total steps.

Expected outcome: `mcmc_improvement > 0` — accuracy after 3 MCMC steps exceeds accuracy at URM step 5. Per-MCMC-step energy should decrease monotonically (landscape is being optimized). URM steps 1–5 should not degrade vs R1-h96 (dual loss protection).

Key comparison: R3 per-step accuracy at steps 6–8 vs R1-h96 per-step accuracy at steps 6–8. R1-h96 peaks at step 7 (16.09%) and slightly degrades at step 8 (15.59%). If R3's MCMC steps maintain or improve beyond step 6, explicit refinement helps.

Success criterion: `mcmc_improvement > 0` AND eval exact at step 8 ≥ R1-h96's step 7 peak (16.09%).
Partial success: `mcmc_improvement > 0` but eval exact < 16.09% — MCMC helps but not enough to beat best URM step.
Failure: `mcmc_improvement ≤ 0` — MCMC degrades predictions, energy landscape is not useful for optimization.

Risk: Second-order gradients may cause training instability (gradient explosion through energy head). Monitored via separate gradient clipping and energy value tracking. MCMC may also be a worse version of additional URM steps — same hidden space but without attention's inductive bias.

### Result
**MCMC is a no-op at step_size=0.01 — updates too small relative to URM step magnitude, NOT a precision issue.** Killed at step 37,775/80,011 (47%, ~5.5h of 11h ETA) once the diagnosis was clear.

Per-step exact accuracy at eval #7 (step 37.5K, pre-kill): 0.33% → 1.00% → 4.94% → 7.87% → **8.40%** (URM end) → 8.39% → 8.39% → 8.39% (MCMC). mcmc_improvement = −7.2e-5 (statistical noise, one puzzle). Reconstruction loss: 0.973 → 0.506 across 7 evals (URM backbone training healthy). Q-halt pass@100 25.97%; energy pass@100 1.95%.

**Energy head learned a directionally correct landscape.** Strictly monotonic energy decrease across MCMC steps at every single eval: urm_end → mcmc_6 → mcmc_7 → mcmc_8 descending by ~0.002-0.003 per step at every checkpoint. `create_graph=True` training through MCMC reconstruction loss works as designed — the landscape descent is real.

**Initial diagnosis (BF16 underflow) was wrong.** Reported `step_6_delta_norm = 1.6e-5` vs `step_5_delta_norm = 2.8e-3` made it look like MCMC updates were rounding to zero in BF16. Verification by running `EnergyLossHead` directly on R3's step_37486 checkpoint with a real eval batch showed the raw per-batch-mean `step_6_delta_norm = 0.00818` (post-aggregation) — essentially the designed `step_size = 0.01`. The small reported value was a metric aggregation bug in `pretrain.py`: `delta_norm` was a per-batch `.mean()` but the eval loop sums-then-divides-by-count, under-reporting by ~batch_size. Fixed in a separate commit.

**The real diagnosis: step_size=0.01 is a ~150× negligible perturbation.** URM step 5 per-position delta is ~1.5 on R3's partially-trained backbone; MCMC step_size=0.01 produces ~0.01-per-position updates. The ratio (≈150:1) means MCMC can't flip any argmax that URM's previous pass didn't already move.

Q-halt reranking: pass@1 3.90%, pass@100 25.97%, pass@1000 27.27%. Energy reranking: pass@1 0%, pass@100 1.95%, pass@1000 16.23%.

**Key finding:** Trained energy-gradient MCMC at create_graph=True produces a directionally correct descent landscape, but a step_size of 0.01 is too small to compete with URM's natural step magnitude. R3b tests step_size=0.1.

**Metric aggregation bug:** `step_k_delta_norm` and `current_energy` were under-reported by ~batch_size (~512×) across ALL prior experiments. Fixed in the commit immediately preceding R3b. Historical values in this log for these two metrics should be multiplied by ~512 for correct magnitudes. Accuracy, reconstruction loss, Q-halt, exact_accuracy, and trajectory ranking metrics were unaffected.

---

### Experiment R3b — Meaningful MCMC magnitude (step_size=0.1)
Date: 2026-04-15
Script: `scripts/train_r3b_hybrid_h96.sh`
Config: `config/arch/urm_r3b_hybrid_h96.yaml` — identical to R3 except `mcmc_step_size=0.1` (was 0.01). With `mcmc_random_step_size=true`, training samples from [0.033, 0.1]; eval uses the fixed 0.1. All other fields unchanged: depth=1, h=96, 4 heads, expansion=2, 8 total steps (5 URM + 3 MCMC), dropout=0.1, linear energy head, Langevin noise σ=0.003 during training, `energy_loss_weight=0.0` (no trajectory ranking), grad clips 5.0 / 1.0.

**Motivation.** R3 proved the energy head learns a directionally correct landscape (monotonic descent at every eval) but step_size=0.01 produces ~0.01-per-position updates vs URM step 5's ~1.5 per-position — a ~150× negligible perturbation. At step_size=0.1, per-position updates become ~0.1 vs URM's ~1.5, i.e. ~7% of URM magnitude. That's the regime where MCMC can actually flip argmax decisions.

**R3-diag context.** R3-diag showed Q-halt gradient MCMC going adversarial at step_size ≥ 0.3 on R1-h96. But Q-halt had position-0 gradient concentration (50× imbalance) and was never trained for MCMC. R3b's energy head operates on the full sequence (no position-0 bottleneck) and is trained through `create_graph=True` on MCMC-moved hidden states (no manifold mismatch). step_size=0.1 is the first honest test of a co-adapted energy landscape at a meaningful magnitude.

**Hypothesis:** The create_graph-trained energy landscape directs hidden states toward decoding quality. At step_size=0.1, the landscape's descent produces accuracy improvements rather than adversarial degradation.

Success criterion: `mcmc_improvement > 0` AND eval exact at step 8 ≥ R1-h96's step 7 peak (16.09%).
Partial success: `mcmc_improvement > 0` but eval exact < 16.09%.
Failure mode A (adversarial): `mcmc_improvement < 0` with `energy_decrease < 0` — landscape direction doesn't align with decoding quality.
Failure mode B (collapse): energy values flat across MCMC steps — head collapsed under larger gradient magnitudes.
Failure mode C (instability): NaN or divergent training — second-order grads at 10× step size overwhelm gradient clipping.

Risk: 10× step size means the energy head's gradient is sent through a 10× louder signal, which could destabilize training. Mitigations: grad clip at 1.0 on energy head params, randomized step size during training, Langevin noise, `ema_rate=0.999` for eval.

### Result
**Clean negative: energy landscape descends correctly but orthogonally to decoding quality. MCMC at step_size=0.1 produces meaningful hidden perturbations but zero accuracy improvement.** 76,610 params. Runtime: 12h 11m.

Per-step exact accuracy (final eval, step 80K):

| Step | Exact Acc | Phase |
|------|-----------|-------|
| 1 | 0.31% | URM |
| 2 | 3.24% | URM |
| 3 | 10.54% | URM |
| 4 | 12.97% | URM |
| 5 | **13.15%** | URM endpoint |
| 6 | 13.14% | MCMC |
| 7 | 13.14% | MCMC |
| 8 | 13.13% | MCMC |

Train exact: 32.03%. Train/eval ratio: 2.44×. pass@1: 16.88%, pass@100: 35.71%, pass@1000: 38.31%. Energy pass@100: 3.25%, energy pass@1000: 20.13%. `mcmc_improvement = −0.000204` (−0.02%, 17 puzzles worse). `energy_decrease = −0.158` (monotonic at all 15 evals).

**Success criterion scorecard:**
- ❌ mcmc_improvement > 0 (achieved −0.02% — slightly negative, not improving)
- ❌ Eval exact ≥ 16.09% (achieved 13.15% — 2.94pp below R1-h96 peak, backbone capacity cost)
- ✅ No training instability (clean 80K run, no NaN)
- ✅ Energy landscape monotonically descending at every eval (energy_decrease −0.145 to −0.158)
- ✅ MCMC delta_norm = 0.10 ≈ step_size (meaningful perturbation at 7% of URM magnitude)

**Failure mode: A (orthogonal landscape).** Energy descent ≠ decoding improvement. mcmc_improvement oscillated across 15 evals: 4 positive, 9 negative, median −0.016%. The energy head learns to minimize a function of hidden states, but the minimum-energy direction in the 96-dim hidden space does not point toward better lm_head argmax. This is not adversarial (would show large negative mcmc_improvement) — it's orthogonal (small random perturbation effect).

**Backbone cost:** R3b's URM (13.15% step 5) lags R1-h96 (15.59% step 8, 16.09% peak at step 7) by 2.94pp. The second-order gradient signal from MCMC steps consumes backbone capacity. Energy co-training is a net negative: backbone pays 2.94pp cost, MCMC provides no compensating accuracy improvement. Compare to R2c-h96 where energy co-training also cost backbone accuracy (−3.81pp vs R1-h96 at h=96) — the "structured multi-task regularization" benefit seen at h=64 does not survive at h=96 regardless of training method.

**What R3 + R3b prove together:**
1. `create_graph=True` through MCMC successfully trains the energy head to produce a descending landscape (R3 at step_size=0.01 showed −0.008 descent, R3b at 0.1 showed −0.158 descent — both strictly monotonic at every eval).
2. The descent direction is not aligned with reconstruction quality at either step size. At 0.01: updates are too small to test (R3's metric bug finding). At 0.1: updates are meaningful (delta_norm = 0.1, 7% of URM magnitude) but don't flip argmax in the quality-improving direction.
3. The energy head, even when co-adapted to its own gradient through second-order training, does not learn a landscape where gradient descent in hidden space improves lm_head decoding. The fundamental obstacle is that the energy surface and the reconstruction quality surface are different functions of hidden states with different critical points.

### Experiment R4 — Backbone architecture probes at h=96

Motivation: R2/R3 concluded that energy-based refinement cannot compete with transformer recurrence at matched compute. Next question: does the URM backbone itself have headroom?

**Failure mode analysis (pre-experiment diagnostic, complete).** Bucketed all R1-h96 eval items:
- Correct: 16.08%
- Oscillating (wrong + step-8 delta_norm > 0.003): 83.92%
- Stuck (wrong + converged, qhalt didn't fire): ~0%
- Halted early (wrong + qhalt fired): small
- 88% of wrong predictions correctly don't fire Q-halt — Q-halt is well-calibrated
- Top ~20 puzzles wrong on ~2000 augs each (systematically un-learned patterns)

See `logs/failure_modes_R1h96.txt`. This diagnosis redirected the R4 plan: oscillation, not stuck-minima, is the dominant failure mode.

### R4a — Learnable register tokens [SKIPPED]
Config: `config/arch/urm_r4a_registers_h96.yaml` (committed but not run).
Mechanism: extra scratchpad capacity to escape local minima.
Rationale for skipping: Failure mode analysis showed ~0% of wrong predictions are stuck-in-minima. The mechanism registers target doesn't match the observed failure distribution. Code changes retained (num_registers defaults to 0, no-op) as documented architectural option for future work.

### R4b — Exclusive self-attention (XSA)
Config: `config/arch/urm_r4b_xsa_h96.yaml`. Self-attention diagonal masked (a_ii = -inf); each token attends exclusively to other tokens.
Hypothesis: removing self-attention concentration allows attention heads to do more context-integration work per step, sharpening hidden state representations. Softer motivation post-failure-mode-analysis (still plausibly attacks self-reinforcing attention patterns that could drive oscillation).
Success criterion: eval exact > 16.1%.
Implementation: SDPA fallback (flash_attn doesn't support arbitrary masks). ~10-20% throughput hit acceptable at this scale. No registers (clean isolation: test XSA independently first).

### Result
**NULL (2026-04-17).** Final eval exact 15.35% vs R1-h96 baseline 15.59% (−0.24pp). Peak 15.71% at step 6 vs 16.09% at step 7 baseline. pass@1000 drops 1.3pp (39.61% vs 40.91%). Per-step accuracy trajectory shape closely matches R1-h96; peak sits one step earlier and ~0.4pp lower. Delta norms decay 5.28 → 0.52 across 8 steps (same ballpark as baseline). Train exact 33.59% (−2.7pp), eval nearly unchanged — train/eval ratio compresses from 2.33× to 2.19×, so XSA mildly regularizes without lifting eval.

Interpretation: the "self-attention concentration sharpens hidden states" hypothesis is unsupported at this scale. Removing the attention diagonal neither helps nor meaningfully hurts — self-loops were not load-bearing in URM refinement on 10×10 ARC. Runtime 1h48m (13.4 it/s) — SDPA fallback cost was smaller than expected (~7% vs flash_attn).

### R4c — Doubled refinement budget (loops=16)
Config: `config/arch/urm_r4c_loops16_h96.yaml`. Identical to R1-h96 baseline except loops=16 (was 8) and min_steps=16. Zero code changes.
Hypothesis: If oscillation at step 8 is slow-convergence (refinement-limited), doubling the budget should contract delta norms and lift accuracy. If oscillation is a genuine limit cycle (capacity-limited), step-16 behavior will mirror step-8 and accuracy will plateau.
Expected outcomes (diagnostic, not pass/fail):
  - Convergence scenario: step-16 delta_norm < 0.001, eval exact > 20%
  - Limit-cycle scenario: step-16 delta_norm ≈ step-8 delta_norm, accuracy flat
  - Mixed: partial decay, modest accuracy gain
Runtime note: ~20-22h at loops=16 (vs ~10-12h at loops=8). Primary diagnostic (delta_norm trajectory) visible at first eval (~1.5h), so early kill is viable if the limit-cycle scenario is clearly in play.

### Result
**Diagnostic null (2026-04-17), with a more interesting finding than expected.** Final eval exact 13.38%, peak 13.89% at step 13 vs R1-h96 baseline 15.59% (−2.21pp final, peak-to-peak −2.20pp).

The diagnostic itself was unambiguous — delta norms decayed monotonically across all 16 steps:
`5.32 → 3.23 → 2.09 → 1.46 → 1.07 → 0.82 → 0.64 → 0.51 → 0.42 → 0.34 → 0.29 → 0.25 → 0.21 → 0.19 → 0.17`

At step 16, delta_norm is 0.17 — **30× smaller than R1-h96's step-8 value of 0.52**, which the failure mode analysis had labeled "oscillating" (threshold > 0.003). This overturns the oscillation framing. The hidden state was not cycling; it was slowly relaxing toward a fixed point. The step-8 threshold was too tight given the natural relaxation timescale of this architecture.

Q-halt tracked the per-trajectory peak correctly (mean qhalt_stop_step=13.45, matching the step-13 peak). Q-halt is doing its job — the peak is just in a worse place.

Train/eval signature: train exact 36.52% ≈ R1-h96's 36.33% (matched), eval 13.38% vs 15.59% (−2.21pp). Train/eval ratio widens 2.33× → 2.73×. The model learns the training distribution as well as R1-h96 did, then spends the extra 8 refinement steps relaxing toward a fixed point that generalizes worse.

Revised interpretation: URM on ARC-10×10 relaxes smoothly toward fixed points. At h=96 those fixed points are systematically wrong on held-out puzzles the model didn't learn patterns for. Additional refinement budget doesn't find correct attractors — it polishes representations toward wrong ones, on eval. This reframes R1-h96's failure mode as "slow relaxation to wrong basins" rather than "oscillation," and points the next experiment at width (R4d) rather than step budget.

### R4d — Width scaling: h=128, loops=8

Motivation: R4c showed h=96 is not refinement-limited — delta norms contract cleanly with more loops. Generalization collapses instead. The canonical next lever is width. h=128 matches the capacity of Exp 0's original baseline (which hit 15.9% composite at 10K steps, before deep supervision was introduced) — this tests whether h=128 + deep supervision + dropout lifts the ceiling R1-h96 is sitting on.

Config: `config/arch/urm_r4d_h128.yaml`. d=1, h=128, exp=2, loops=8, dropout=0.1 (attn+mlp), weight_decay=0.1 — all identical to R1-h96 except hidden_size=128.
Hypothesis: At h=128, per-step representations have enough capacity that the generalizing fixed point is meaningfully closer to the correct fixed point on eval. Eval exact should exceed 16.1%.
Success criterion: Eval exact > 17% (>1pp over R1-h96 step-6 peak).
Diagnostic value if null: "no axis of this architecture unlocks further gains on ARC-10×10 at 80K training steps" becomes a strong writeup framing — depth, width, refinement steps, attention variants all tested.

### Result
**PASS (2026-04-17).** 136,978 params (1.8× R1-h96). Final eval exact **21.25%**, peak **21.44%** at step 7 (+5.66pp over R1-h96's 15.59% final, +5.35pp over R1-h96's step-7 peak of 16.09%). Clears the 17% bar by >4pp. Runtime 2h 05m. Train exact 47.66%, train/eval ratio **2.24×** (slightly compressed vs R1-h96's 2.33×) — the wider model fits train better AND generalizes better. pass@1000 43.51% (+2.60pp), pass@1 24.03% (first pass@1 measurement above 20% in the project). Per-step trajectory shape matches R1-h96 (delta 6.67 → 0.75 over 8 steps, peak at step 7, small decay at step 8); the whole curve is shifted up ~5pp. Q-halt well-calibrated (q_halt_accuracy 86.8%, qhalt_stop_step mean 6.6 = near step-7 peak).

Interpretation: h=96 was the ceiling. The R4b/R4c negatives (XSA neutral, more loops makes it worse) were all symptoms of insufficient per-step capacity, not architectural problems. 1.8× params delivers 36% relative improvement in eval exact with zero algorithmic change.

### R4e — Width scaling: h=160, loops=8

Motivation: Conditional on R4d. If h=128 helps, a further width bump establishes the scaling trend. If h=128 doesn't help, R4e runs anyway for the blog post — two width points make "width doesn't help" a stronger claim than one.

Config: `config/arch/urm_r4e_h160.yaml`. Identical to R4d except hidden_size=160.
Hypothesis: If width is the correct lever, the eval exact curve continues climbing from R4d.
Runtime note: h=160 is ~1.7× the forward compute of h=96. Expect ~2h runtime on the 3090, same 80K steps.

### Result
**PASS (2026-04-17).** 210,890 params (2.75× R1-h96, 1.54× R4d). Final eval exact **23.72%**, peak **24.09%** at step 6 (+8.13pp over R1-h96, +2.47pp over R4d). Runtime 2h 38m. Train exact **56.25%** (+9pp over R4d), so train/eval ratio widens to **2.37×** — the backbone has more capacity than the train set can usefully consume. pass@1 **27.92%** (+3.89pp over R4d, first pass@1 above 25% in the project). pass@1000 **48.05%** (+7.14pp over R1-h96). pass@100 46.10%. Per-step trajectory: delta 7.64 → 0.95 over 8 steps, peak shifted one step earlier to step 6 (higher-capacity model converges faster). qhalt_stop_step mean 6.21, aligning with the step-6 peak. Q-halt accuracy 83.0% (slightly below R4d's 86.8%).

Scaling-efficiency summary: h=96 → h=128 gave +5.66pp at +1.8× params (3.14pp per doubling). h=128 → h=160 gives +2.47pp at +1.54× params (1.91pp per sub-doubling). Returns are decelerating but still real, pointing to h=192 as the next informative sweep point.

### R4f — Regularization probe at h=128

Motivation: R4c's finding (same train fit, −2.2pp eval, 2.73× train/eval ratio) looks like generalization collapse under extended inference-time refinement. This could be addressed by stronger regularization at train time even without changing the refinement schedule. Tests whether the h=128 backbone responds to higher dropout and weight decay — if yes, the R4c story is "fixed by regularization" and future experiments should sweep those knobs before (or alongside) scaling width.

Config: `config/arch/urm_r4f_h128_regularized.yaml`. Identical to R4d except attn_dropout=0.15, mlp_dropout=0.15, weight_decay=0.15.
Hypothesis: Higher dropout + weight decay narrows the train/eval gap relative to R4d, with eval exact at least matching R4d (and possibly exceeding it).
Success criterion: Eval exact > R4d's eval exact OR train/eval ratio < 2.0× with eval exact within 1pp of R4d.

### Result
**NULL (2026-04-17).** Same 136,978 params as R4d. Final eval exact **20.81%** vs R4d 21.25% (−0.44pp). Peak 21.27% at step 6 vs R4d 21.44% at step 7 (−0.17pp). Train exact 46.09% vs R4d 47.66% (−1.57pp — higher dropout does reduce train fit, as expected). Train/eval ratio **2.22×** vs R4d 2.24× (basically identical). Runtime 2h 05m.

The regularization hypothesis fails: higher dropout + weight decay at h=128 produces the tiny train-fit reduction you'd expect without any eval gain. The train/eval gap at h=128 is not materially regularizable by this knob at this strength.

One informative wrinkle: pass@1000 **45.45%** vs R4d's 43.51% (+1.94pp). Heavier dropout makes per-augmentation predictions more diverse without improving single-shot accuracy — consistent with the dropout-as-stochastic-ensemble view. If the downstream goal is pass@K rather than pass@1, stronger dropout at fixed width is a small free win; if pass@1 is what matters, standard regularization (R4d settings) is better.

### R4 series summary

Width is the lever that works on ARC-10×10 at 80K steps with this architecture. The scaling curve (eval exact): h=96 → 15.59%, h=128 → 21.25%, h=160 → 23.72%. XSA, extended refinement, and heavier regularization all fail to help beyond width. This closes the "is there a cheap architectural win on this backbone" question. The R4c delta-norm diagnostic is retired — wider models have *larger* step-8 delta norms but better accuracy (R4e step-8 delta 0.95, R1-h96 step-8 delta 0.52), so "still moving at step 8" and "converged to correct" are orthogonal.

---

## R5 series — scaling curve completion and single-run strengthening

### R5a — Width scaling: h=192, loops=8

Motivation: R4d/R4e scaling returns are decelerating but still meaningful. h=192 fills the gap between h=160 and the next natural power-of-2 (h=256), adding a third in-trend data point to nail down whether the curve is saturating or still climbing.

Config: `config/arch/urm_r5a_h192.yaml`. Identical to R4d/R4e template except hidden_size=192.
Hypothesis: Eval exact continues climbing from R4e's 23.72% with positive but further-decelerated slope. If h=192 gains <1pp over h=160, width is saturating at this problem size and 80K-step budget.
Success criterion: Eval exact > 24.5% (>0.8pp over R4e).
Diagnostic value if null (eval exact within noise of R4e): "width saturates by h=160 on ARC-10×10" — a concrete ceiling finding for the writeup.
Runtime note: h=192 ≈ 1.44× the forward memory of h=160. Expect ~3-3.5h at batch 512 on the 3090 (still well within 24GB headroom).

### Result
**PASS (marginal, 2026-04-17).** 300,674 params (1.43× R4e). Final eval exact **24.64%**, peak **24.86%** at step 7 (+0.92pp final / +0.77pp peak-to-peak over R4e). Clears the 24.5% bar at final step and exceeds at peak. Train exact 61.52% (+5.27pp over R4e), train/eval ratio **2.50×** (vs R4e 2.37×, R1-h96 2.33×) — starting to widen. pass@1 **29.22%** (+1.30pp), pass@1000 **53.25%** (+5.20pp). Delta norms 8.52 → 1.22 over 8 steps, still moving at step 8 (peak at step 7). qhalt_stop_step mean 6.03, slightly early vs step-7 peak. Runtime 3h 03m.

Scaling-efficiency summary (eval exact, per ~doubling of params):
- h=96 → h=128 (+1.8×): +5.66pp (3.14pp/doubling)
- h=128 → h=160 (+1.54×): +2.47pp (1.91pp/sub-doubling)
- h=160 → h=192 (+1.43×): +0.92pp (0.73pp/sub-doubling equivalent)

Returns are clearly decelerating. pass@1000 gains haven't decelerated as fast (+7.14pp, +5.20pp, +5.20pp at the three steps), suggesting the capacity headroom for voting/diverse answers outlasts the capacity headroom for single-shot accuracy. One more width point (h=256) would establish whether single-shot saturates fully; current data suggests the returns drop below 0.5pp by h=256.

### R5b — Loops=16 at h=128

Motivation: R4c (loops=16 at h=96) showed −2.21pp eval vs R1-h96 with clean delta-norm relaxation — the model polished toward worse fixed points because h=96 had no better ones nearby. R5b re-runs the same extended-refinement diagnostic at h=128. If accuracy climbs with extra steps at h=128, R4c's pathology was specifically h=96 capacity failure; refinement-budget investment becomes viable at larger widths. If it still regresses, something more fundamental about long-refinement is at play.

Config: `config/arch/urm_r5b_h128_loops16.yaml`. Identical to R4d except loops=16, min_steps=16.
Hypothesis: At h=128, extended refinement produces at least as good eval exact as loops=8 (R4d 21.25%), possibly higher.
Success criterion: Eval exact > R4d's 21.25% AND step-16 exact > step-8 exact (strict improvement from added steps).
Partial: Eval exact within 0.5pp of R4d — confirms "loops=16 is not catastrophic at sufficient width" even if no net gain.
Failure: Eval exact < R4d by >1pp — the R4c pathology generalizes and extra refinement hurts at all widths.
Runtime note: loops=16 at h=128 ≈ 2× compute per step vs R4d. Expect ~4h.

### Result
**Diagnostic: R4c pathology is real and width-modulated, not width-cured (2026-04-17).** Final eval exact **20.40%** vs R4d 21.25% (−0.85pp). Peak **20.86%** at step 12 vs R4d 21.44% at step 7 (−0.58pp). Fails both the primary success criterion and the partial criterion (drops more than 0.5pp). Train exact **57.23%** (+9.57pp over R4d — more training fit from more refinement steps), train/eval ratio widens to **2.81×** vs R4d 2.24×. Delta norms decay monotonically 6.68 → 0.25. qhalt_stop_step mean 12.31 (correctly tracks the step-12 peak). Runtime 3h 55m.

Same qualitative shape as R4c: smooth delta-norm relaxation, accuracy peaks mid-trajectory (step 12 here, step 13 at h=96), mild degradation into more refinement steps, train/eval ratio widens. The drop magnitude shrank with width (−2.21pp at h=96, −0.85pp at h=128), so there's a width-mitigation factor — probably because wider fixed points are closer to correct answers so the "polishing drift" costs less. But the phenomenon itself survives.

Interesting side finding: pass@1000 **46.75%** vs R4d 43.51% (+3.24pp). Extended refinement hurts pass@1 but helps pass@K, similar to the R4f dropout result — extra degrees of freedom in the trajectory produce more diverse correct candidates even as they hurt single-shot accuracy.

**Conclusion: loops=16 is not a viable lever at any width tested.** The URM+deep-supervision training signal under these settings systematically produces fixed points worse than the natural peak at step 6-8. Future loops-sweeps should stay in the [6, 10] range unless a structural change (e.g. trajectory-aware regularization) is added.

### R5c — Longer training at h=160

Motivation: R4e's train exact (56.25%) substantially outpaces its eval exact (23.72%), but the train/eval ratio (2.37×) is at parity with R1-h96's 2.33× — the model hasn't overfit, it just hasn't finished training. Extending training past 80K steps tests whether the h=160 curve has headroom to keep climbing. Secondary goal: pass@1 at h=160 is already 27.92% (best pass@1 in the project to date); a longer run is the cleanest way to push that further for a demo/writeup figure.

Config: `config/arch/urm_r5c_h160_long.yaml` — arch identical to R4e. Training hyperparameters modified at command line: epochs=47385 (1.5× R4e's 31590 = 120K optimizer steps). Initial launch failed with `AssertionError: Eval interval must be a divisor of total epochs` because 47385/2106=22.5; fixed to eval_interval=3159 (47385/15, same 15-eval cadence as R4e).
Hypothesis: Eval exact climbs past R4e's 23.72% with additional training. Train/eval ratio stays near R4e's 2.37× (not collapsing into overfitting).
Success criterion: Eval exact > 25%.
Partial: Eval exact within 0.5pp of R4e — saturated, no benefit to extra training.
Failure: Train/eval ratio widens substantially (>3×) — overfitting regime, indicates 80K was already the right budget at this width.
Runtime note: 1.5× R4e runtime ≈ 4h on the 3090.

### Result
**PARTIAL on single-shot, STRONG on pass@K (2026-04-18).** Final eval exact **23.89%** vs R4e 23.72% (+0.17pp — within noise). Peak **24.46%** at step 6 vs R4e 24.09% at step 6 (+0.37pp). Misses the 25% success bar by 1.1pp at final. Falls into "partial: within 0.5pp of R4e" — single-shot eval saturated at h=160 by 80K steps. Train/eval ratio widens 2.37× → **2.63×** (train exact climbs +6.45pp to 62.70% while eval is flat), approaching but not crossing the 3× overfitting threshold. Runtime 3h 55m.

**Pass@K tells a completely different story.** pass@1 **33.12%** (+5.20pp vs R4e, +17.5% relative — biggest single pass@1 jump in the project). pass@10 42.86% (+1.95pp). pass@100 **55.84%** (+9.74pp, +21% relative). pass@1000 **59.74%** (+11.69pp, +24% relative). These are all larger than the pass@K gains from the h=96→h=160 width sweep combined.

**Interpretation.** Single-shot per-augmentation accuracy (`all.exact_accuracy`) saturates quickly: wider models lift it (R5a +0.92pp), longer training barely touches it (R5c +0.17pp). But the voting/ranked metrics keep improving because longer training teaches the model more patterns — they just don't all become "the" top prediction for a single augmentation, so per-augmentation accuracy plateaus. When you aggregate across 1000 augmentations, the extra patterns surface.

This shifts the demo/writeup story: if the evaluation metric you care about is "solve the puzzle given reasonable inference-time compute" (pass@K), longer training at h=160 dominates everything tried so far. If it's "solve the puzzle with a single forward pass" (pass@1 without augmentation), width gains plateau around h=160-192 at 24-25% and there's no clear lever left.

Secondary finding: Q-halt accuracy dropped 83.0% → 80.0% with longer training. The ranking signal that pass@K relies on got *worse*, yet pass@K got much better — so the mechanism isn't "Q-halt picks winners better." It's that the distribution of top-1 predictions across augmentations shifted toward including the correct answer more often, regardless of how Q-halt ranks them. Worth investigating whether a different ranker (energy head? longer-training–aware calibration?) could push pass@1 further.

### R5 series summary

| Experiment | params | Eval exact (final / peak) | pass@1 | pass@1000 | Train exact | T/E ratio | Runtime |
|---|---|---|---|---|---|---|---|
| R1-h96 baseline | 76.6K | 15.59% / 16.09% | — | 40.91% | 36.33% | 2.33× | ~3h |
| R4d h=128 | 137K | 21.25% / 21.44% | 24.03% | 43.51% | 47.66% | 2.24× | 2h 05m |
| R4e h=160 | 211K | 23.72% / 24.09% | 27.92% | 48.05% | 56.25% | 2.37× | 2h 38m |
| **R5a h=192** | **301K** | **24.64% / 24.86%** | 29.22% | 53.25% | 61.52% | 2.50× | 3h 03m |
| R5b h=128 loops=16 | 137K | 20.40% / 20.86% (s12) | 25.32% | 46.75% | 57.23% | 2.81× | 3h 55m |
| **R5c h=160 @120K** | 211K | 23.89% / 24.46% | **33.12%** | **59.74%** | **62.70%** | 2.63× | 3h 55m |

Best per metric: R5a for single-shot exact (24.64% / 24.86%), R5c for ranked pass@K at all K (33.12% / 42.86% / 55.84% / 59.74%).

R5 proves three things:
1. **Width scaling is real but decelerating.** Clean monotonic curve h=96→192; returns shrink from 3.14pp/doubling at the low end to 0.73pp/sub-doubling at the high end. h=256 would likely gain <0.5pp on single-shot but possibly another few points on pass@K.
2. **loops>8 is a trap at every width tested.** The R4c pathology is general, not h=96-specific. Until the training signal or regularization is changed, stay in the loops=[6,10] range.
3. **Training longer keeps paying, but in pass@K rather than pass@1.** The per-augmentation distribution keeps improving past 80K steps; the single-shot answer doesn't. This is the cleanest writeup hook: "URM trained 1.5× longer produced 59.74% pass@1000 on ARC-10×10, from a 211K-parameter, depth-1 transformer on a consumer 3090."

---

## Lessons Carried Forward
1. **Dual reconstruction loss is mandatory** for MCMC training (Exp 3a).
14. **Energy gradient is orthogonal to decoding quality** (R3/R3b). A create_graph-trained energy head learns a monotonically descending landscape, but the descent direction doesn't improve lm_head argmax. MCMC at step_size=0.1 produces 0.1-per-position perturbations that are meaningful in magnitude but neutral-to-negative for accuracy. The energy surface and reconstruction quality surface have different geometries in hidden space.
15. **Metric aggregation matters** (R3 → R3b). Batch-mean metrics (delta_norm, current_energy) divided by sample-count in pretrain.py were under-reported by ~batch_size (~512×). This caused a multi-hour diagnostic detour (false BF16 underflow hypothesis). Fixed by returning batch-sums instead.
2. **Contrastive loss alone causes energy collapse** (Exp 1). Use trajectory ranking as primary energy training signal (first-order, R2). MCMC reconstruction provides second-order signal in R3.
3. **Right-size the model for the problem.** The model must struggle enough that refinement has room to help.
4. **MCMC must operate in hidden space**, not soft-embedding space.
5. **Don't detach between MCMC steps during training.** Energy head needs multi-step trajectory gradients.
6. **Budget in steps, not epochs.**
7. **Deep supervision is the fix for flat per-step curves** (R1h). Without cross-step gradient flow, each recurrence step trains independently and convergence is flat. Reference: TRM paper.
8. **Dropout=0.1 reduces backbone overfitting** (R1i). Train/eval exact accuracy ratio compressed from 6:1 to 3.9:1. Eval exact improved 42% (3.76% → 5.33%). Use as standard backbone for all future experiments.
9. **Within-trajectory ranking ≠ cross-input ranking** (R2/R2b/R2c). The energy head learns to rank steps within a trajectory perfectly (train Spearman → -1.0) but completely fails to rank predictions across different inputs (energy pass@K near zero). This is the fundamental failure mode of trajectory ranking for verification.
10. **Energy co-training helps URM even when energy ranking fails** (R2c). Position-aware energy head produced best eval exact accuracy (6.95%) and best Q-halt pass@K despite near-zero eval Spearman. The multi-task gradient acts as a regularizer.
11. **More energy head capacity ≠ better generalization** (R2c vs R2b). Position-aware MLP (2K params) had worse eval Spearman (-0.069) than linear head (-0.585). The problem is the training signal (trajectory ranking), not the architecture.
12. **Mean pooling destroys spatial info but that's not the bottleneck** (R2c). Preserving per-position information didn't help cross-input ranking. The energy head sees backbone features that encode puzzle-specific patterns, not abstract quality.
13. **Energy co-training is structured multi-task regularization, not generic gradient noise** (A1/A2/A3). R2c's backbone gain requires both a correctly-ordered trajectory signal (A2 random labels → catastrophic regression, 5.33% → 1.31%) and gradient flow into the shared backbone (A3 detach → eval exact snaps back to R1i baseline). A1 additionally shows an inverse-U in loss weight peaked at elw=0.1–0.2 — weight 0.5 collapses reconstruction. Any story that reduces R2c to "extra parameters" or "any auxiliary gradient helps" is ruled out.
16. **Delta-norm "converged" thresholds must be calibrated to the architecture's natural relaxation timescale** (R4c overturns the R1-h96 oscillation diagnosis). The R1-h96 failure-mode analysis labeled 84% of wrong predictions "oscillating" using a fixed step-8 `delta_norm > 0.003` threshold. R4c (loops=16) showed delta norms decay *monotonically* to **0.17 at step 16 — ~30× below that threshold** — i.e. the hidden states were slowly relaxing toward fixed points, not running limit cycles. The 0.003 threshold was ~30× too tight and produced a false "oscillation" diagnosis. The correct framing is **slow relaxation to wrong basins**: wider models even have *larger* step-8 delta norms but better accuracy (R4e step-8 delta 0.95 vs R1-h96's 0.52), so "still moving" and "converged to correct" are orthogonal. Any "is it converged?" threshold must be set relative to the per-step update magnitude of the specific width/depth, not a hardcoded constant.

---

## R6 series — Attention architecture sweep at h=128

Motivation: R4 series established h=128 as the validated operating point (R4d: 21.25% eval exact, 24.03% pass@1). R4b (XSA) was neutral. R4c/R5b showed extended refinement hurts. Width scaling (R4d→R4e→R5a) shows decelerating returns. Before scaling further, test whether attention-level architectural changes can unlock better per-step refinement quality at fixed width.

All experiments use R4d as baseline (d=1, h=128, exp=2, loops=8, dropout=0.1, weight_decay=0.1, 136K params). Only attention knobs change. Success criterion for every variant: eval exact > 21.25% (R4d baseline; R6e uses a lower exploratory bar of 20%).

**Status — planned attention sweep, NOT YET RUN.** The eight configs and their attention-knob implementations are committed (`attention_sink`, `attention_temperature`, `num_registers`, `num_kv_heads`, `rope_fraction` config fields; see CLAUDE.md), but no R6 run has been executed — width scaling (R4/R5) and then GRAM (R7) / hierarchy (R8) took priority. No results to report; do not infer outcomes. The eight variants, each one transformer block at h=128 with a single attention change:

| Config | Mechanism (one line) |
|---|---|
| `urm_r6a_sink_h128.yaml` | Per-head learnable sink logit in softmax denominator (attention sums to <1); manual softmax |
| `urm_r6b_temperature_h128.yaml` | Per-head learnable temperature `exp(t_h)` into the query (rescales distribution sharpness) |
| `urm_r6c_registers_h128.yaml` | 4 learnable register tokens as cross-step working memory (excluded from recon loss) |
| `urm_r6d_heads8_h128.yaml` | 8 heads, head_dim=16 (more, narrower heads) |
| `urm_r6e_heads16_h128.yaml` | 16 heads, head_dim=8 (extreme of the head-count spectrum) |
| `urm_r6f_heads2_h128.yaml` | 2 heads, head_dim=64 (fewer, richer heads) |
| `urm_r6g_partial_rope_h128.yaml` | RoPE on 50% of head_dim; the other 50% does pure content-based attention |
| `urm_r6h_gqa_h128.yaml` | GQA: 8 query heads sharing 2 KV heads (flash_attn native) |

---

## R7 series — Stochastic latent transitions (GRAM)

### R7a — GRAM stochastic guidance at h=128 (no energy)

Date: 2026-06-06
Config: `config/arch/urm_r7a_gram_h128.yaml`
Baseline: R4d (d=1, h=128, exp=2, loops=8, dropout=0.1, 137K params, 21.25% eval exact).
Reference: Generative Recursive Reasoning (arXiv:2605.19376, Gao et al., 2025).

**Mechanism:** GRAM-style VAE perturbation injected at the input of every URM recurrence step. At each step t:
1. Compute `pre_t = hidden + input_embeddings` (standard URM input re-injection)
2. Prior MLP: `(mu_p, logvar_p) = prior_mlp(pre_t)` — H→64→2H, SiLU activation
3. Posterior MLP (train only): `(mu_q, logvar_q) = posterior_mlp(concat(pre_t, label_emb))` — 2H→64→2H
4. Reparameterize: `eps_t = mu + exp(0.5*logvar) * randn_like(mu)` (posterior at train, prior at eval)
5. Perturb: `pre_t = pre_t + eps_t`
6. Transformer pass on perturbed input; carry perturbed state forward

**Design decisions:**
- **Inject at pass input (pre_t)**: All steps are symmetric and the readout (lm_head on transformer output) is consistent — the transformer always processes the perturbation before it's decoded.
- **Per-position eps with shared MLP weights**: The MLP weights are shared across positions but each position gets its own (mu, logvar) and eps because pre_t differs per position. No broadcasting — eps is [B, P+seq, H].
- **Posterior conditions on label embedding**: Labels embedded via the existing embed_tokens (IGNORE_LABEL_ID replaced with pad=0), scaled by embed_scale, with P+R prefix slots zero-padded to match pre_t layout.
- **Carry perturbed state forward**: `hidden = pre_t + eps_t` after perturbation, before transformer. The perturbation persists across steps and accumulates.
- **KL over all N steps**: KL(q||p) closed-form Gaussian summed over positions, averaged over steps. Loss: `gram_beta * mean_over_steps(KL_t)`. No KL warmup, no free-bits, no balancing — collapse is a measured outcome.
- **beta=0.1 flat**: Conservative first setting. If KL collapses to 0 (posterior = prior, eps → deterministic), the model degenerates to R4d. If KL stays high, the stochastic perturbation is active and contributes trajectory diversity.
- **logvar clamped to [-5, 2]**: Prevents numerical issues; exp(0.5*2)=2.72 max std, exp(0.5*(-5))=0.08 min std.

**Multi-trajectory inference (eval only):** M=8 independent prior-sampled trajectories per batch. Two selection strategies:
- Majority vote: per-position modal token across M grids.
- Q-halt best-of-N: pick trajectory with highest sigmoid(q_logit).

**Hypothesis:** Stochastic latent transitions improve ARC over deterministic URM at h=128. Two mechanisms:
1. **Training regularization**: The posterior-prior KL and stochastic perturbation act as a structured regularizer on hidden states, potentially improving generalization (analogous to VAE regularization on latent spaces).
2. **Width scaling via M trajectories + selection**: At eval, M independent prior-sampled trajectories provide diverse candidate solutions. Majority vote or Q-halt best-of-N selection over M trajectories should beat single-trajectory exact accuracy without increasing model params.

**Params:** ~58K GRAM params (prior_mlp: H→64→2H = 128×64+64+64×256+256 ≈ 25K; posterior_mlp: 2H→64→2H ≈ 25K; total ~50K). Combined with R4d baseline: ~195K total.

Success criteria:
1. gram_sigma_mean stays above 0.01 throughout training (no eps→0 collapse)
2. gram_majority_exact > R4d single-trajectory exact (21.25%)
3. gram_qhalt_bestof_exact > R4d single-trajectory exact
4. Single-trajectory eval exact ≥ 20% (GRAM doesn't destroy backbone by >1.25pp)

Metrics to watch:
- `gram_kl`: mean per-step KL. Should be positive and stable, not collapsing to 0.
- `gram_sigma_mean`: mean exp(0.5*logvar_p) under the prior. If → 0, the prior learned to suppress perturbation.
- `gram_majority_exact`: majority-vote exact accuracy over M trajectories.
- `gram_qhalt_bestof_exact`: best-of-N (by Q-halt) exact accuracy over M trajectories.
- Standard per-step accuracy curve, pass@K (existing evaluator).

### Result — Posterior leak (structural failure)

Date: 2026-06-06
Run: `R7a-gram-h128-260606`, wandb: `uberdavid-personal/arcagi/fllkf3r0`
Checkpoint: `checkpoints/R7a-gram-h128-260606/step_5355.pt` (killed at ~5520 steps)

**Failure mode: one-pass posterior leak.** The posterior MLP conditions on label embeddings, eps_t is sampled from the posterior and injected BEFORE the transformer pass, and logits are decoded from the transformer output of the same step. This creates a direct information path: target → posterior → eps_t → transformer(pre_t + eps_t) → lm_head → logits. Deep supervision rewards using this shortcut at every step.

**Evidence:**
- `train/step_8_exact_accuracy` → 1.0 within ~300 steps (R4d baseline: ~0.45 over 80K steps). The 100× faster convergence proves a label shortcut.
- `train/gram_kl` spikes to ~73 at step ~300 (posterior actively diverging from prior to encode answer), then decays to ~0.7 by step 5000 (posterior collapses to prior once backbone memorizes via puzzle_emb).
- All eval metrics flat zero: `ARC/pass@K` = 0 at all K, `gram_majority_exact` = 0, `gram_qhalt_bestof_exact` = 0. Prior path learned nothing.
- Eval token accuracy *decreases* through recurrence steps (26.1% → 12.5% across steps 1-8) — the GRAM perturbation via the prior actively degrades predictions. Compare R4d baseline which improves through steps.
- `gram_sigma_mean` (prior σ): started at ~1.0, decayed to ~0.74 by step 5355. Prior didn't collapse to zero, but the perturbation it adds is unhelpful noise.

**Mechanism analysis:** The leak is structural, not a hyperparameter issue. The posterior encodes target information into eps_t, the same step's transformer pass processes (pre_t + eps_t), and lm_head decodes the answer from that output. At eval, the prior has no access to labels, so eps_t is uninformative noise. This is the classic VAE posterior shortcut: the decoder learns to bypass the prior by routing information through the posterior, and the prior never receives useful gradients.

**Posterior eval probe (step 5355 EMA checkpoint):** Prior eval exact = 0.00%, posterior eval exact = 0.01%. Both near-zero because (a) the checkpoint is early (6.7% of training), (b) KL already partially collapsed (posterior ≈ prior at these EMA weights), and (c) the posterior leak is most pronounced in the raw training weights, not the EMA. The wandb train metrics provide stronger evidence of the leak than the checkpoint probe.

---

### R7b — GRAM with pre-eps decode (structural leak fix)

Date: 2026-06-06
Config: `config/arch/urm_r7b_gram_predecode_h128.yaml`
Baseline: R7a (leaked), R4d (d=1, h=128, exp=2, loops=8, dropout=0.1, 137K params, 21.25% eval exact).

**Diagnosis of R7a leak:** The posterior encodes the target into eps_t, which is injected BEFORE the transformer pass at step t, and the SAME step's output is decoded by lm_head. This one-pass shortcut means deep supervision at step t directly rewards using posterior information in step t's prediction. The prior never learns because it never needs to: at train time, the posterior bypasses it entirely.

**Fix: decode from pre-eps deterministic state.** Break the one-pass leak by ensuring eps_t can only influence FUTURE steps' predictions, never step t's own decoded output. Concretely:
1. At step t, compute `pre_t = hidden + input_embeddings` (standard URM input re-injection)
2. Run transformer pass on un-perturbed pre_t to get deterministic update `u_t`
3. **Decode logits and q_logits from u_t** (the clean, pre-eps state)
4. Sample eps_t (posterior at train, prior at eval) and form carry `h_t = u_t + eps_t` for the NEXT step
5. At step N (final), don't inject eps (it would only feed a nonexistent step N+1)

This means eps_t affects steps t+1..N's decoded outputs (after at least one deterministic transformer pass mixes it), but NOT step t's decoded output. The posterior can still guide the trajectory, but it must do so through a transformer pass that mixes eps with hidden state — the direct label→logits shortcut is broken.

**Design trade-off acknowledged:** This introduces a per-step off-by-one: step t's decoded output reflects the perturbation from step t-1, not step t. We previously rejected this for consistency (R7a design decision: "inject at pass input so readout is consistent"). The posterior leak is why this consistency trade-off flipped — the "consistent" design enables a structural shortcut that destroys the prior path entirely.

**Additional guard: `gram_detach_posterior_recon`** (config flag, default false). When true, detaches eps_t from the computation graph for reconstruction loss, so only KL loss shapes the posterior MLP. This prevents reconstruction loss gradients from training the posterior to encode the answer. Left false for R7b v1 — the structural fix should be sufficient, and keeping recon gradients lets the posterior learn useful perturbation directions.

**Hypothesis:** Pre-eps decode closes the posterior leak. Predictions:
1. `train/step_8_exact_accuracy` should climb gradually (like R4d baseline), NOT saturate to 1.0 in hundreds of steps
2. `gram_kl` should stay positive throughout training (posterior has useful information to contribute, not just the answer)
3. Eval pass@K should be nonzero (prior path is forced to learn useful perturbations)

**Params:** Same ~195K as R7a (no architecture change, only decode ordering).

Success criteria:
1. No instant train saturation: `train/step_8_exact_accuracy` at step 1000 should be < 0.5 (R7a was 1.0)
2. `gram_kl` stays > 0.1 through training (posterior is active, not collapsed)
3. Eval exact accuracy > 0 by step 10K
4. Single-trajectory eval exact ≥ 18% at 80K steps (within 3pp of R4d baseline)

Metrics to watch: same as R7a, plus comparison of train saturation speed to R4d baseline.

### Result
TBD (smoke test confirmed pre-eps decode shifts leak to multi-pass — see R7c for structural fix)

---

### R7c — GRAM with per-example bottleneck latent (capacity-based leak fix)

Date: 2026-06-06
Config: `config/arch/urm_r7c_gram_bottleneck_h128.yaml`
Baseline: R7a (one-pass leak), R7b (two-pass leak), R4d (d=1, h=128, exp=2, loops=8, dropout=0.1, 137K params, 21.25% eval exact).

**Diagnosis of R7a/R7b leak progression:** R7a leaked in one pass (posterior → eps → same-step decode). R7b shifted the leak to two passes (decode from pre-eps state, but eps feeds the next step's carry — posterior routes labels through eps_{t-1} into the next transformer pass, which decodes them). The root cause is capacity: per-position full-H eps of shape [B, P+seq, H] has far more capacity than needed to encode a 100-token target. No number of decode-ordering tricks closes the leak, because deep supervision rewards finding the laundering path at any length.

**Fix: per-example bottleneck latent.** Replace per-position full-H eps with a low-dimensional per-example latent code z ∈ R^k (k=16), projected up and broadcast across positions:
1. Mean-pool pre_t across positions to [B, H] (per-example representation)
2. Prior MLP: [B, H] → [B, 2k] → (mu_p, logvar_p) of [B, k]
3. Posterior MLP: concat(pooled_pre_t, pooled_label_emb) [B, 2H] → [B, 2k] → (mu_q, logvar_q) of [B, k]
4. Sample z ~ N(mu, logvar) via reparameterization, [B, k]
5. Project up: eps = up_proj(z), Linear(k→H), giving [B, H], broadcast to [B, P+seq, H]

The bottleneck is the whole point: 16 floats per example can express "which strategy branch" but physically cannot memorize a 100-token grid (would need ~100 * log2(11) ≈ 346 bits; 16 fp16 values carry ~160 bits, and most of that is consumed by variance).

Keeps R7b's decode-off-pre-eps-state structure. `gram_detach_posterior_recon=True` by default — only KL shapes the posterior.

**Hypothesis:** Two possible outcomes:
1. **(a) Bottleneck closes leak AND eval improves over baseline**: The latent steers trajectories toward different solution strategies, providing genuine diversity for multi-trajectory voting. Pursue width (M trajectories) scaling.
2. **(b) Bottleneck closes leak but eval collapses to ~baseline**: ARC's single-target structure gives the target-conditioned posterior no legitimate signal beyond memorization. Once eps physically can't memorize, there's nothing for it to learn. This parallels the energy-mechanism findings (mechanism X has no room to help in this regime) and is publishable as part of that arc.

**Params:** ~141K total. GRAM modules: prior_mlp H→64→2k = 128×64+64+64×32+32 ≈ 10.3K, posterior_mlp 2H→64→2k ≈ 18.6K, up_proj k→H = 16×128 = 2K. Total GRAM ~31K (vs R7a/R7b's ~58K). Combined with R4d backbone: ~168K total.

Success criteria:
1. No leak: `train/step_8_exact_accuracy` should NOT saturate to 1.0 within hundreds of steps
2. `gram_kl` stays small and stable (posterior ≈ prior is acceptable — means bottleneck is working)
3. Eval exact accuracy ≥ 18% at 80K steps (within 3pp of R4d baseline) — GRAM doesn't destroy backbone
4. If eval pass@K or majority-vote beats R4d baseline → genuine positive (outcome a)

Metrics to watch: same as R7a/R7b, plus step_8_exact trajectory vs R4d baseline learning curve.

#### Smoke test (pre-launch diagnostic)

Run: `R7c-smoke-test-2`, wandb: `uberdavid-personal/arcagi/r70wx51p`
~5942 steps at batch=64 (≈ 743 equivalent steps at batch=512). 300 epochs.

**Leak is closed.** Per-step exact accuracy trajectory:

| Step | s1 | s4 | s8 | gram_kl | gram_sigma_mean |
|------|------|------|------|---------|-----------------|
| 100 | 0.000 | 0.000 | 0.000 | 0.204 | 1.016 |
| 500 | 0.000 | 0.000 | 0.000 | 0.001 | 1.047 |
| 1000 | 0.000 | 0.000 | 0.000 | -0.002 | 1.055 |
| 3000 | 0.000 | 0.000 | 0.000 | 0.002 | 1.055 |
| 5900 | 0.000 | 0.000 | 0.000 | 0.001 | 1.055 |

R7a comparison: step_8_exact → 1.0 within 300 steps, gram_kl spiked to 73. R7c shows zero saturation and gram_kl at numerical noise around 0 throughout. The per-example k=16 bottleneck eliminates the per-position capacity leak.

KL collapsed to ~0 by step 500 — posterior collapsed to prior. Expected: with `gram_detach_posterior_recon=True`, the posterior only gets KL gradients, and 16 dims can't encode the answer, so there's no gradient signal to keep the posterior active. Prior sigma stayed at ~1.05 (initialization, no collapse).

The learning curve matches the deterministic baseline at equivalent early training (~0 exact at <1000 effective steps, which is where R4d also shows ~0). Full run needed to determine if GRAM adds value beyond baseline (outcome a vs b).

---

### R7c2 — Posterior collapse disambiguation (warmup + no-detach)

Date: 2026-06-06
Config: `config/arch/urm_r7c2_gram_nodetach_warmup_h128.yaml`
Baseline: R7c (leak closed, but gram_kl collapsed to 0 immediately).

**Diagnosis of R7c KL collapse:** R7c closed the leak but the posterior collapsed to the prior (gram_kl → 0 by step 500, gram_sigma_mean stuck at 1.05). Two config choices likely suppressed the signal before it could form:
1. `gram_detach_posterior_recon=True` removed the only gradient pushing the posterior to encode useful info — with the bottleneck already preventing the full-answer leak, the detach over-kills it (KL only pulls toward prior, nothing pushes the other way).
2. `gram_beta=0.1` flat from step 0, applied to a [B, k=16] KL that is ~512× smaller scale than the per-position version it was tuned for, crushes any nascent KL structure.

**This is a disambiguation test**, not a new architecture. Goal: determine whether KL can stay positive-and-stable with the leak still closed.

**Changes from R7c:**
- `gram_detach_posterior_recon: false` — let recon gradients shape the posterior again (bottleneck prevents full-answer encoding)
- `gram_kl_warmup_steps: 1500` — linear ramp beta: 0 → 0.1 over 1500 steps (gives posterior time to learn before being regularized)
- New infra: `gram_free_bits` (nats floor for KL penalty, off in this variant)

**Two smoke variants tested:**
1. Warmup (this config): `gram_kl_warmup_steps=1500, gram_free_bits=0.0`
2. Free-bits fallback: `gram_kl_warmup_steps=0, gram_free_bits=1.0` (floor holds KL up)

**Interpretation branches:**
- **(a) Leak closed AND gram_kl stays positive/stable in either variant** → that config is launch-worthy; eps is doing something and the full run can test outcome (a) vs (b) for real.
- **(b) Leak closed but gram_kl collapses to 0 in both variants** → earned outcome (b): even with nothing suppressing it, the posterior finds no target-conditioned trajectory signal on single-target ARC. Publishable negative.
- **(c) Leak reopens (step saturation) with detach off** → the bottleneck alone isn't leak-tight without the detach; need to reconsider.

Success criteria:
1. No leak: step_8_exact stays at noise floor (NOT saturating to 1.0)
2. gram_kl stays > 0.01 through step 500+ in at least one variant
3. gram_sigma_mean moves off 1.0 (prior is learning input-dependent structure)

### Result

**Unambiguously outcome (a): leak closed, KL positive and stable.** Both variants pass all three success criteria. This config is launch-worthy.

**Warmup variant** (wandb `awhky3pg`, `gram_kl_warmup_steps=1500, gram_free_bits=0.0`):

| Step | train s8_ex | train gram_kl | train sigma | eval s8_ex | eval recon |
|------|-------------|---------------|-------------|------------|------------|
| 100 | 0.000 | 1.648 | 1.008 | — | — |
| 500 | 0.000 | 5.719 | 0.309 | — | — |
| 1000 | 0.000 | 8.000 | 0.229 | — | — |
| 1500 | 0.000 | 8.938 | 0.217 | — | — |
| 2000 | 0.000 | 6.656 | 0.186 | 0.000 | 2.203 |
| 5000 | 0.016 | 6.750 | 0.151 | — | — |
| 9900 | 0.125 | 6.438 | 0.132 | 0.000 | 2.946 |

**Free-bits variant** (wandb `jr6a5ngg`, `gram_kl_warmup_steps=0, gram_free_bits=1.0`):

| Step | train s8_ex | train gram_kl | train sigma | eval s8_ex | eval recon |
|------|-------------|---------------|-------------|------------|------------|
| 100 | 0.000 | 1.742 | 1.008 | — | — |
| 500 | 0.000 | 3.906 | 0.377 | — | — |
| 1000 | 0.000 | 6.469 | 0.254 | — | — |
| 1500 | 0.000 | 8.250 | 0.226 | — | — |
| 2000 | 0.000 | 6.344 | 0.195 | 0.000 | 2.173 |
| 5000 | 0.016 | 6.594 | 0.155 | — | — |
| 9900 | 0.094 | 6.438 | 0.133 | 0.000 | 2.921 |

**Interpretation:**
1. **No leak**: step_8_exact stays at noise floor in both train and eval — bottleneck alone (without detach) is leak-tight.
2. **KL positive and stable**: gram_kl rises to 6-9 nats by step 1000, holds through 10K. The posterior IS encoding target-conditioned information (contrast with R7c where KL collapsed to 0 by step 500).
3. **Prior learning**: gram_sigma_mean drops 1.0 → 0.13 — the prior is learning input-dependent structure, not stuck at unit Gaussian.
4. **Both variants near-identical**: warmup ramps slightly faster (sigma 0.309 vs 0.377 at step 500) but the asymptotic behavior converges. Warmup is the cleaner mechanism (principled β scheduling vs KL floor).
5. **Eval exact accuracy ≈ 0**: expected at 10K steps with h=128 — the R4d h=128 baseline takes ~20K steps to show meaningful eval accuracy. A full 80K run is needed to assess whether GRAM improves the downstream task.

**Next step**: Full 80K training run with the warmup config to compare against R4d h=128 baseline (21.25% eval exact). The key question shifts from "can the posterior learn?" (yes) to "does stochastic trajectory diversity improve eval accuracy or pass@K?"

### R7c2 full-run result — catastrophic anti-refinement

Run: 80K steps with R7c2 warmup config. **Eval exact: 0.40%** vs R4d baseline 21.25% (−20.85pp).

**Posterior-on probe** (eval with posterior forced, feeding labels): 0.28% — no better than prior. This rules out prior/posterior mismatch as the cause.

**Decisive finding: per-step monotonic degradation.** In both prior and posterior modes, step 1 is BEST and exact accuracy monotonically degrades to step 8. The perturbation is anti-refining — eps re-perturbs a trajectory that is trying to settle into its fixed point.

**Diagnosis:** σ≈0.13 flat is (a) uncalibrated to the recurrence's own step size (early steps have large deltas, late steps have tiny deltas — a flat σ overwhelms late steps) and (b) never decays, so it mechanically opposes convergence. This is the same reason annealed Langevin dynamics and diffusion models decay their noise scale.

### R7d — Delta-norm-calibrated sigma (fixes anti-refinement)

Date: 2026-06-07
Config: `config/arch/urm_r7d_gram_deltacal_h128.yaml`
Baseline: R7c2 (anti-refining, 0.40% eval exact), R4d (21.25% eval exact).

**Single mechanism change vs R7c2:** σ_t = α · ‖Δ_t‖ instead of a flat learned σ, where ‖Δ_t‖ is the per-position L2 delta norm of the deterministic transformer update at step t (mean over positions → per-example scalar), and α is a fixed fraction (0.2). Because ‖Δ_t‖ naturally decays as the trajectory converges, this gives BOTH calibration (eps is a small fraction of the update, never competes with it) AND annealing (σ shrinks toward the fixed point) from a single mechanism — no separate schedule.

**Implementation:** eps_raw is sampled from the prior/posterior (mu, logvar) as before, normalized to unit norm per example, then rescaled to α·‖Δ_t‖. KL is still computed on the (mu, logvar) distribution (the latent carries directional information; only the injection magnitude is overridden).

**Held fixed from R7c2:** k=16 per-example bottleneck, gram_predecode=true, gram_detach_posterior_recon=false, KL warmup 1500 steps, β=0.1, injection at every step.

**New config field:** `gram_sigma_alpha: float = 0.2`

**Framing:** If this flattens/reverses the degradation curve, the finding becomes: "stochastic guidance is compatible with the recurrence ONLY when subordinated to its convergence dynamics (σ ∝ small fraction of the step size, decaying with it)" — a precise claim about explicit stochasticity vs implicit refinement, parallel to the energy-gradient hierarchy finding (R3). If it still degrades, the R7c2 negative is robust to calibration and the conclusion strengthens.

**Params:** Same ~168K as R7c2 (no architecture change, only σ scaling logic).

**Sweep configs:** α=0.1 (`urm_r7d_a01_gram_deltacal_h128.yaml`), α=0.2 (default), α=0.3 (`urm_r7d_a03_gram_deltacal_h128.yaml`).

### Smoke test result (500 steps, batch=64, α=0.2)

**PRIMARY: per-step exact curve is FLAT (not degrading).**

| Step | exact (%) | delta_norm | sigma_eff | ratio (σ/Δ) |
|------|-----------|------------|-----------|-------------|
| 1 | 0.07 | 12.75 | 2.547 | 0.200 |
| 2 | 0.19 | 6.00 | 1.203 | 0.200 |
| 3 | 0.19 | 3.30 | 0.660 | 0.200 |
| 4 | 0.16 | 2.33 | 0.467 | 0.200 |
| 5 | 0.16 | 2.00 | 0.400 | 0.200 |
| 6 | 0.17 | 1.89 | 0.377 | 0.200 |
| 7 | 0.16 | 1.85 | 0.371 | 0.200 |
| 8 | 0.17 | 1.85 | 0.369 | 0.200 |

**Interpretation:**
1. **Anti-refinement eliminated.** R7c2's signature was step_1 best → monotonic degradation to step_8. R7d shows step_2 best (0.19%) and steps 3-8 all ≥ step_1 (0.16-0.19%). Later steps no longer destroy what earlier steps build.
2. **Calibration ratio holds exactly at α=0.2** across all steps — the mechanism works as designed.
3. **Delta norms decay** 12.75 → 1.85 (7× reduction step 1→8), and sigma tracks it: 2.55 → 0.37. Automatic annealing without a schedule.
4. **No leak**: step_8_exact = 0.17%, noise floor. Bottleneck still intact.
5. **KL positive** at 2.28 nats (still ramping at 500 steps with warmup=1500 — will be higher at convergence).
6. **Accuracy is low** (0.17% at step 500) — expected; R4d baseline is also at noise floor this early. The question is whether the non-degrading curve translates to competitive final accuracy after 80K steps.

**Conclusion:** The delta-norm calibration eliminates the anti-refinement pathology. Stochastic latent transitions are compatible with URM recurrence when subordinated to the convergence dynamics. Full 80K run will determine whether they help (improve eval or pass@K vs deterministic R4d) or are neutral.

### R7d full-run result (80K steps) — NEGATIVE

**Result:** Eval exact 11.83% vs R4d baseline 21.25% (−9.42pp). Train exact 47.70% (train/eval ratio 4.03× vs R4d's 2.24×).

Despite fixing anti-refinement, R7d still pays a large accuracy tax. Delta norms are 5-7× larger than R4d throughout training — the model never converges to the tight fixed points that R4d finds. The perturbation prevents the trajectory from settling, even when calibrated.

**Categorization correction (resync):** R7d's delta-norm σ rescaling (σ_t = α·‖Δ_t‖) is **not a GRAM mechanism at all.** GRAM learns σ_θ directly from the prior/posterior MLPs; it has no delta-norm rescaling. So R7d tested a *non-GRAM* sigma scheme — and that scheme still paid a large accuracy tax (−9.42pp), which is itself the informative result. Of the two issues originally logged as "structural bugs," only the first is a genuine implementation bug; the second is a property of the non-GRAM scheme, not a deviation from GRAM:
1. **Calibration mismatch (real bug):** σ was computed from the pre-forward delta (‖pre_t − hidden‖) but ε was injected post-forward — the calibration target and the injection point were different operations.
2. **Decode-of-perturbed-state (not a GRAM deviation):** with `gram_predecode=true`, logits were decoded from a state carrying the previous step's perturbation. This is "decode a delta-norm-calibrated state," which only looks wrong relative to a GRAM that *has* per-step σ_θ decode — but GRAM has no delta-norm σ to begin with, so this is a property of the bespoke R7d scheme rather than a corruption of GRAM.

Bottom line: R7d was a non-GRAM, delta-norm-calibrated sigma experiment that still taxed accuracy. That motivated returning to **GRAM-faithful learned σ_θ at the terminal step in R7e** (which drops `gram_sigma_alpha` entirely). → R7e.

### R7e — Terminal-only GRAM (abandons per-step trajectory noise)

Date: 2026-06-07
Config: `config/arch/urm_r7e_gram_cleandecode_h128.yaml`
Baseline: R4d (21.25% eval exact), R7d (11.83% eval exact — negative).

**Design pivot:** R7a–R7d injected GRAM noise at every recurrence step. The persistent finding was an eval accuracy tax — per-step perturbation prevents convergence to the tight fixed points ARC needs, even when calibrated (R7d: −9.42pp). R7e abandons per-step trajectory noise entirely.

**New mechanism — terminal-only stochasticity:**
- Steps 0..N-2: fully deterministic. u_t = transformer(hidden + input_emb). Decode from clean u_t. Carry = u_t. No prior/posterior, no ε, no KL.
- Step N-1 (terminal): u_{N-1} = transformer(hidden + input_emb). Sample ε from posterior (training) or prior (eval). h_final = u_{N-1} + ε. **Decode from h_final** (the perturbed state). This is the one intentional decode-of-perturbed-state — the terminal prediction IS the ELBO reconstruction term.
- Single KL(posterior ‖ prior) at terminal step only (was mean over N per-step KLs in R7a–d).

**What this preserves:** k=16 low-rank bottleneck (R7c), learned σ_θ from prior/posterior MLPs. Delta-norm σ rescaling (R7d `gram_sigma_alpha`) is removed — terminal σ is the learned σ_θ, not delta-norm-calibrated.

**Hypothesis:** Per-step trajectory noise (R7a–d) disrupts convergence. Applying learned stochasticity ONLY at the terminal converged state — and decoding the perturbed state — should preserve R4d's deterministic accuracy on the backbone while creating a learned terminal exploration distribution for parallel-decode inference. Open question: whether terminal samples are diverse-yet-coherent (escape the fixed point without falling off-manifold).

**Null hypothesis:** Even terminal-only perturbation degrades accuracy because lm_head requires exact fixed-point hidden states. This would mean the recurrence's value is fully captured by its deterministic output, and stochastic diversity must come from input augmentation (R5c's pass@K mechanism), not hidden-space perturbation.

**Note:** k=16 low-rank/shared; learned σ_θ (not delta-norm); single terminal KL. Defers the four-arm parallel-decode harness to R7e-eval.

**Held fixed from R4d:** h=128, depth=1, 8 steps, expansion=2, dropout=0.1, batch 512, lr 3e-4, EMA 0.999, BF16, stablemax, ~80K steps. GRAM additions: β=0.1, KL warmup 1500 steps, k=16.

**Params:** ~168K (same GRAM modules as R7d — prior_mlp, posterior_mlp, up_proj. Only control flow changed).

**Verified:** 63/63 tests pass, including 5 terminal-only tests and 4 forward_gram_samples efficiency tests.

### R7e-eval — Parallel-decode harness (augmentation vs perturbation diversity)

Date: 2026-06-07
Script: `scripts/eval_parallel_decode.py`
Checkpoint: `R7e-gram-terminal-h128-260607/step_80011.pt` (80K steps)

**Design:** Three-arm comparison at matched total decode budget N ∈ {5, 10, 100, 1000}:
- **ARM A (augmentation-only):** N augmentations × 1 deterministic decode (eps=0). Pure input-transform diversity.
- **ARM B (perturb-only):** 1 augmentation × N terminal prior samples. Pure hidden-space diversity.
- **ARM C (cross):** M augmentations × K terminal samples, M·K=N. Tests compounding.

All arms use identical inverse-augment → hash → dedup → Q-based pass@K ranking code.

**Efficiency refactor:** `forward_gram_samples` now runs the backbone (N transformer passes) once and draws M terminal eps from the cached u_{N-1}. 163 backbone forward passes + 79,480 terminal eps draws completed in 52.4s total.

**Results:**

| N | Arm | pass@1 | pass@N | distinct | config |
|---:|------:|-------:|-------:|---------:|-------:|
| 5 | A-aug | 16.23% | 24.03% | 4.1 | 5 augs × 1 det |
| 5 | B-pert | 20.78% | 24.03% | 3.4 | 1 aug × 5 eps |
| 5 | C-cross | 20.78% | 24.03% | 3.4 | 1×5 |
| 10 | A-aug | 18.83% | 30.52% | 7.7 | 10 augs × 1 det |
| 10 | B-pert | 19.48% | 24.68% | 5.9 | 1 aug × 10 eps |
| 10 | C-cross | 20.13% | 24.03% | 6.5 | 2×5 |
| 100 | A-aug | 27.92% | 39.61% | 64.5 | 100 augs × 1 det |
| 100 | B-pert | 19.48% | 26.62% | 29.6 | 1 aug × 100 eps |
| 100 | C-cross | 20.78% | 35.06% | 51.3 | 10×10 |
| 1000 | A-aug | 27.27% | 43.51% | 500.6 | 1000 augs × 1 det |
| 1000 | B-pert | 19.48% | 26.62% | 141.5 | 1 aug × 1000 eps |
| 1000 | C-cross | 21.43% | 40.91% | 354.9 | 25×40 |

**Orthogonality verdict: REDUNDANT at all N.** ARM C never beats the better of A and B. Augmentation dominates:
- At N=100: A 39.61% vs C 35.06% (−4.55pp). Swapping 90 augmentations for 10×10 eps hurts.
- At N=1000: A 43.51% vs C 40.91% (−2.60pp). Same pattern, smaller gap.
- ARM B saturates at pass@N ≈ 26.62% by N≥100 despite 141.5 distinct grids at N=1000. Terminal perturbation generates diverse but mostly incoherent predictions.

**Key findings:**
1. **Perturbation diversity is substantial but low-quality.** ARM B produces 141.5 distinct grids at N=1000 (vs 500.6 for augmentation), but these grids don't contain the answer — pass@1000 is 26.62% vs 43.51%. The prior's learned σ generates variety but falls off the manifold of valid ARC solutions.
2. **Augmentation diversity is strictly superior.** At every N, ARM A outperforms ARM B on pass@N. The gap widens with N (0pp at N=5, +16.89pp at N=1000). Input-space transforms preserve solution structure; hidden-space perturbation does not.
3. **No compounding.** ARM C underperforms ARM A at N≥10, meaning perturbation samples actively dilute the prediction pool. The Q-based ranking cannot compensate.
4. **pass@1 anomaly:** ARM B pass@1 (19.48-20.78%) exceeds ARM A pass@1 (16.23-27.27%) at small N. This likely reflects the prior's mild smoothing effect on the terminal decode, not perturbation quality — it vanishes at higher N where augmentation's ranked diversity takes over.
5. **Compute asymmetry confirmed:** 163 backbone forward passes + 79K terminal draws = 52.4s. Terminal draws are ~100× cheaper per decode than backbone passes.

**Conclusion:** Terminal-only GRAM (R7e) generates diverse hidden-space perturbations but these are redundant with (and inferior to) input augmentation for ARC pass@K. The recurrence's value is in its deterministic convergence; stochastic exploration in hidden space doesn't find new valid solutions. This closes the GRAM line **on the flattened single-module architecture** — hidden-space diversity at any injection point (per-step R7a-d or terminal-only R7e) does not improve over augmentation-based diversity here.

**Corroboration from the GRAM paper's own ablations.** This negative is independently predicted by the source paper (Generative_Recursive_Reasoning.pdf, Table 3b). Their ablations show: (a) "w/ direct prediction" collapses; (b) removing stochasticity entirely — sampling N(μ, 0) — drops to ~0% from target-conditioned overfitting; and (c) stochastic guidance helps the *multi-solution* task (N-Queens, many valid boards) far more than the *single-solution* structured tasks. ARC outputs are single-target with one correct grid per puzzle — exactly the regime where the GRAM paper's own data predicts stochastic latent guidance has the least to offer. So R7's verdict is not just "we found this empirically"; the originating paper's ablations predict it on single-target benchmarks. This strengthens the negative considerably.

**Scope caveat — this closes FLATTENED GRAM, not GRAM proper.** R7a–R7e all flattened GRAM onto a single-component URM backbone and injected noise into a structure with **no slow high-level carry to buffer it**. GRAM as designed decodes `h_T = u_T + ε_T` off a slow high-level state, with a fast low-level loop absorbing the perturbation — the two-timescale hierarchy is load-bearing for the mechanism. R7 did not have that hierarchy, so R7e-eval's "redundant with augmentation" verdict is a verdict on flattened GRAM, not on GRAM in its native setting. The R8 series restores the H/L two-timescale structure; a future **R8c** will retest terminal GRAM noise on the actual hierarchy. The GRAM line is *paused pending hierarchy*, not as conclusively closed as the single-module result alone would suggest.

## R8 series — Hierarchical H/L structure (paper-faithful deep supervision)

### R8a — Restore H/L hierarchy with TRM training recipe (deterministic)

Date: 2026-06-12
Config: `config/arch/urm_r8a_hl_h128.yaml`
Script: `scripts/train_r8a_hl.sh`
Run name: `R8a-hl-det-h128-<date>`

**Why this matters for the GRAM line (R7 → R8 bridge).** R7 closed stochastic latent transitions only on the *flattened* single-module backbone — a structure with no slow high-level carry to buffer the noise (see R7e conclusion's scope caveat). GRAM assumes a two-timescale hierarchy: it decodes `h_T = u_T + ε_T` off a slow high-level state while a fast low-level loop iterates against the input. R8a restores exactly that H/L hierarchy, deterministically first. If R8a clears its bar, the planned **R8c** retests terminal GRAM noise on the real hierarchy — the setting GRAM was actually designed for. So R8a is both a hierarchy experiment in its own right and the prerequisite for reopening the GRAM question.

**Variable changed: "restore paper structure"** — a deliberate bundle of three coupled changes that together constitute the HRM/GRAM hierarchical structure with the TRM training recipe. R4d's per-eval dense supervision was a flattened approximation of this; the bundle is the unit under test, not any single component:
1. **H/L modules**: two SEPARATE-parameter modules fL and fH, each a full URM block at h=128 (same block config as R4d). State z = (h, l). One supervision step = `for t in 1..T(=2): { for k in 1..K(=3): l = fL(l + h + e_x) }; h = fH(h + l)`. Input e_x injected at every L eval, never into fH.
2. **One decode per supervision step**: logits = lm_head(h) after the final fH only. No intermediate decodes. fL is never decoded or directly supervised — its gradient arrives via fH. Q-halt head reads h at the puzzle-token position.
3. **Detach-between-steps carry + per-step optimization (TRM recipe)**: Nsup=4 supervision steps per batch; (h, l) carried detached between steps; backward + optimizer step PER supervision step; full backprop within a step (all 6 fL + 2 fH evals — no 1-step gradient approximation). Loss per step: single CE on the one decode + Q-halt BCE (halt-only, no continue loss). NO Q-halt early exit — halt loss is trained but all 4 supervision steps always run (deterministic compute).

**Implementation:** `models/urm/urm_hl.py` (`HLModel`: fL = reused `ARCBackbone.layers`, fH = separate `ARCBlock` list, h0/l0 fixed random draws saved as persistent buffers per GRAM convention), `losses.HLLossHead` (train = one supervision step per call, returns detached carry; eval = full Nsup loop), `pretrain.train_batch_hl` (per-supervision-step backward/optimizer; `train_state.step` counts BATCHES so LR schedule and eval cadence match single-module runs).

**Budget:** same number of BATCHES as R4d's 80K-step run (epochs=31590, batch 512) — i.e. 4× the optimizer steps (320K) and ~4× wall-clock (~8h on 3090).

**Params:** ~271K total (fL 133.6K + fH 133.6K + embed/lm/q). Sits between R4e h=160 (211K) and R5a h=192 (301K) — approx param-matched to the h=160 single-module baseline.

**Metrics:** headline = eval `step_4_exact_accuracy` (≡ `exact_accuracy`, decode at supervision step 4); per-step curve `step_{1..4}_exact_accuracy` logged at train and eval; `qhalt_stop_accuracy` secondary. Note: for R8a, "step" = supervision step (4 decodes), not recurrence step.

**Decision rule (pre-committed):** compare step-4 eval exact_accuracy vs R4d (~21.25%) and vs the h=160 single-module baseline R4e (23.72%, approx param-matched).
- **Beat both** → proceed to ablations (half-width modules, lower Nsup), then terminal noise injection (R8c).
- **Lose to both by >2pp** → hierarchy negative at this scale; discuss before further runs.
- In between → param-confounded; discuss.

**Hypothesis:** the H/L separation gives the model a slow/fast timescale split (fH integrates, fL iterates against the input) that the flat single-module recurrence approximates poorly, and per-supervision-step optimization with detached carry trains a genuine "improve from any intermediate state" operator (TRM's mechanism) rather than a fixed-depth unrolled computation.

**Null hypothesis:** at this scale, width is the only lever (R4/R5 finding); the hierarchy just spends 2× params on a structural prior ARC-10×10 doesn't need, and detached carry forfeits the full-trajectory credit assignment that deep supervision with undetached gradients provided.

**Held fixed from R4d:** h=128, depth=1 per module, expansion=2, heads=4, dropout=0.1 (attn+mlp), batch 512, lr 3e-4 (constant after 100-step warmup), AdamATan2 β=(0.9, 0.95), wd=0.1, EMA 0.999, BF16, stablemax CE, 8 block evals per batch-forward (R4d: 8 recurrence steps; R8a: 4 sup steps × (6 fL + 2 fH) = 32 evals/batch but 8 per supervision step).

**Verified:** tests in `tests/test_hl_model.py`; smoke test `scripts/smoke_r8a.py` (200 batches: loss decrease, fL+fH grad norms, VRAM, throughput).

### R8a result — POSITIVE (final, 80K batches / 320K optimizer steps)

> **⚠️ CORRECTED 2026-06-16 by the R8b controls — read "R8b results" below.** The two headline claims in this entry do NOT survive the controls: (1) the single-shot "win" is a **tie** with flat h=192 once both are run at matched 320K steps and 2 seeds (R8a 24.15–25.40 vs R8b-a 24.60–24.92, overlapping bands); (2) the "new project-best pass@1000 65.58%" was the **4× optimizer-step budget, not the architecture** — flat h=192 at the same 320K steps reaches 74.9–78.3%, beating H/L. The slow/fast split is a real single-shot lift over the *small* flat baseline (R4d) but it is **param-dependent, not free structure** — at R4e's param budget (R8b-f, MLP-halved 202K) it collapses to 18.5–20.2%, below flat. The "✅ beats both / new record / structure not just params" bullets below are retained for the audit trail but are **superseded**; do not cite them as current.

**The hierarchy beats every single-module baseline on single-shot AND pass@K.** 271K params. Run `R8a-hl-det-h128-260612` (wandb `tcm2k9fc`). Runtime 6h 47m at 3.27 it/s.

**Eval per-supervision-step exact (4 decodes; "step" = supervision step, not recurrence step):**

| Sup step | Token Acc | Exact Acc | Delta Norm |
|----------|-----------|-----------|------------|
| 1 | 89.07% | 24.08% | — |
| 2 | 89.49% | **26.09%** | 3.66 |
| 3 | 89.32% | 25.90% | 1.54 |
| 4 (headline) | 89.12% | **25.40%** | 0.82 |

Train exact (per sup step): 47.46% → 62.30% → 64.26% → **66.41%**. Train/eval ratio **2.61×**. q_halt_accuracy 80.1%, qhalt_stop_accuracy 26.06% at qhalt_stop_step 2.87.

**pass@K (Q-halt):** pass@1 **32.47%**, pass@2 38.31%, pass@5 49.35%, pass@10 51.30%, pass@100 61.04%, **pass@1000 65.58%**. maj@1000 33.77%. Energy pass@100 25.32% / pass@1000 36.36% (energy head is not co-trained in H/L mode — reported for parity only).

**Decision-rule scorecard (pre-committed: step-4 eval exact vs R4d 21.25% and R4e 23.72%, approx param-matched):**
- ✅ **Beats both.** Step-4 eval exact 25.40% = **+4.15pp over R4d**, **+1.68pp over R4e**. Peak (step 2) 26.09% = +2.37pp over R4e.
- ✅ Beats the *larger* single-module R5a h=192 (301K params) on single-shot too: 25.40%/26.09% vs R5a's 24.64%/24.86%. So the win is not just "more params than R4e" — R8a (271K) edges out the 301K flat model.
- ✅ **New project-best pass@1000: 65.58%** (prior best R5c h=160@120K = 59.74%). pass@1 32.47% is the best among 80K-budget runs (R5c's 33.12% used 120K, 1.5× training).
- → Per the rule, **proceed to ablations** (half-width modules, lower Nsup) **then R8c terminal GRAM noise on the real hierarchy.**

**Compute caveat (honest framing).** R8a uses the same number of BATCHES as an 80K run but **4× the optimizer steps (320K)** and ~2.5× the wall-clock (6h47m vs R4e's 2h38m), because it backprops per supervision step. So R8a is param-ish-matched (271K, between R4e 211K and R5a 301K) but NOT optimizer-step- or wall-clock-matched. The key control that isolates the hierarchy from "just more training": **R5c showed longer training (120K) lifts pass@K but NOT single-shot** (R5c single-shot stayed at 23.89%, flat vs R4e). R8a lifts single-shot to 25.40% AND pass@1000 to 65.58% — the single-shot lift is the thing extra training alone does not buy, which is evidence the H/L slow/fast split is contributing structure, not just more gradient steps. A fully compute-matched comparison (single-module h=160/h=192 trained to 320K optimizer steps) is the cleanest next control if the ablations leave ambiguity.

**Verdict on the null hypothesis** ("width is the only lever; the hierarchy spends params on a structural prior ARC-10×10 doesn't need; detached carry forfeits full-trajectory credit assignment"): **rejected at this scale.** The detach-between-supervision-steps TRM recipe did not forfeit accuracy — it produced the best single-shot and pass@K numbers in the project. The per-supervision-step curve peaks at step 2 and holds (24.08 → 26.09 → 25.90 → 25.40), i.e. the carried-detached state keeps improving across supervision steps rather than collapsing.

## R8b series — controls isolating WHY R8a's hierarchy won (pre-committed)

Date: 2026-06-13
Configs: `config/arch/urm_r8b_{a..f}_*.yaml`. Script: `scripts/train_r8b_ablations.sh` (sequential, overnight). Summary TSV: `results/r8b_summary.tsv` (one line per run on completion).

R8a (H/L hierarchy) beat every single-module baseline (25.40% eval exact, pass@1 32.47%, pass@1000 65.58%) but at **4× the optimizer steps** of an 80K run and with a **3-change bundle** (H/L split + one-decode-per-sup-step + detach-carry TRM recipe). R8b runs six controls to attribute the gain. **Decision rules are pre-committed here, before any R8b result.** Ordered invalidate-first: the headline-defending controls (a, b) run before the enriching ablations, so an early result that moves the framing saves budget. R8c (GRAM on the hierarchy) is OUT OF SCOPE for R8b.

**Cross-run reference points:** R4d single-module h=128 21.25% / R4e h=160 23.72% / R5a h=192 24.64% (all 80K steps); R5c h=160 @120K 23.89% single-shot (longer training lifts pass@K not single-shot); **R8a 25.40%** (320K optimizer steps).

### R8b-a — Single-module h=192, 320K optimizer steps (PARAM-closest control) — 2 SEEDS
Config: `urm_r8b_a_single_h192_320k.yaml` (ARCModel h=192, **300,674 params** — closest to R8a's 270,497). 320K optimizer steps via epochs=126360 (4× R5a's 31590), eval_interval=8424 (15 evals), 1 optimizer step/batch. Run at **seed=0 and seed=1** (the headline rests on this control).

**Purpose:** close the gradient-steps confound. R5c only reached 120K optimizer steps; this gives a flat single-module model the SAME 320K as R8a.

**Decision rule (pre-committed):**
- If final single-shot eval exact stays **≥2pp below R8a's 25.40%** (i.e. ≤23.40%, ~R4e/R5a territory) across both seeds → **structure claim HOLDS**: gradient steps alone don't explain R8a's gain; the H/L bundle is doing real work. Headline stands: "the hierarchy beats width even at matched optimizer steps."
- If it **closes to within 1pp** of 25.40% (≥24.40%) → **claim WEAKENS** to "structure is a more efficient *route* to the same accuracy" — still publishable, different headline ("H/L reaches in 271K params what a 301K flat model needs 320K steps for"). Pre-committed: do NOT bury this; it reframes R8a from "structure wins" to "structure is efficient."
- In between (23.40–24.40%) → partial; report the gap and treat R8a's structure margin as ~1–2pp, not 1.7pp clean.

**What a negative means:** if the single-module h=192 at 320K *matches or beats* R8a, the hierarchy bundle added nothing over compute — R8a's win was the 4× optimizer steps, and the whole R8 line collapses to "train the flat model longer." This is the single most important control; it runs first for that reason.

### R8b-b — Single-module h=128, 320K optimizer steps (WIDTH-closest control)
Config: `urm_r8b_b_single_h128_320k.yaml` (ARCModel h=128, **136,978 params** = R4d). 320K optimizer steps via epochs=126360, eval_interval=8424.

**Purpose:** same gradient-steps confound, anchored to each H/L *module's* width (h=128) rather than total params. Defends against "it's just 4× updates on the same width as the H/L modules."

**Decision rule:** same thresholds as R8b-a vs R8a's 25.40%. Additionally, vs R4d's 80K result (21.25%): the R4d→R8b-b delta is the pure "4× longer training at h=128" effect — quantifies how much of any single-module gain is training length vs width. Expect R8b-b < R8b-a (less width) < R8a (hierarchy) if structure holds.

**What a negative means:** if h=128 at 320K reaches R8a's range, the gain is training length at the module width, not the hierarchy.

### R8b-c — H/L with Nsup=1 (MECHANISM-OFF / architectural bridge) — KEY DIAGNOSTIC
Config: `urm_r8b_c_hl_nsup1.yaml` (HLModel, n_sup=1, **270,497 params**, same as R8a). 80K batches = 80K optimizer steps (1 sup step/batch), eval_interval=2106. ~8 block-evals/batch, ~2h. Cheapest run.

**Purpose:** the cleanest "turn it off" control. Full H/L module structure but ONE supervision step — no detached-carry deep supervision. Bridges R4d (flat) and R8a (Nsup=4).

**Decision rule (pre-committed — this disambiguates the two blog claims):**
- If Nsup=1 H/L **already beats R4d (21.25%)** → the **H/L SPLIT** (slow fH / fast fL, separate params) is doing the work, independent of the deep-supervision recipe. Blog claim A: "a two-timescale split beats a flat block at matched width."
- If Nsup=1 H/L is **≈ R4d (within ~1pp)** and only Nsup=4 pulls ahead → the **detached-carry deep-supervision RECIPE** is doing the work, not the split per se. Blog claim B: "TRM-style per-step supervision on a hierarchy is the lever; the split alone is inert."
- Log explicitly which claim the result supports. (These need R8b-d for the curve shape.)

**What a negative means:** Nsup=1 H/L far *below* R4d would mean the split actively hurts without deep supervision — informative, would point all credit to the recipe.

### R8b-d — H/L with Nsup=2 (sweep midpoint)
Config: `urm_r8b_d_hl_nsup2.yaml` (HLModel, n_sup=2, **270,497 params**). 80K batches = 160K optimizer steps, eval_interval=2106. ~16 block-evals/batch, ~3.5h.

**Purpose:** give the Nsup curve a shape (1 → 2 → 4) instead of two endpoints.

**Decision rule:** expect roughly monotonic 1 < 2 < 4 in single-shot eval if the recipe scales with supervision depth. A **plateau** (2 ≈ 4) means Nsup=2 already saturates the recipe (cheaper config is as good). **Non-monotonicity** (2 > 4, or 1 > 2) is itself informative — log it, do NOT smooth it. Read jointly with R8b-c to decide split-vs-recipe attribution.

### R8b-e — H/L Nsup=4, UNDETACHED carry (TRM-recipe ablation)
Config: `urm_r8b_e_hl_undetached.yaml` (HLModel, n_sup=4, `hl_detach_carry=false`, **270,497 params**). All 4 sup steps build ONE graph → single backward + single optimizer step/batch = **80K optimizer steps** (NOT 320K), eval_interval=2106. Full 32-eval graph at batch 512. **VRAM watch:** R8a held only a 1-sup-step graph (2.59 GB); this holds ~4×. If OOM, the script drops to batch 256 and that becomes a documented confound.

**Purpose:** isolate whether TRM's *detach*-between-steps specifically matters, or whether any carry helps. This is standard BPTT deep supervision through the hierarchy (no detach).

**Decision rule (pre-committed):**
- Undetached **≈ R8a (within ~1pp)** → detach is a **free efficiency win** (TRM's choice costs nothing; good for the post — "you can detach and lose no accuracy"). Note the optimizer-step confound: undetached has 80K vs R8a's 320K, so ≈ would actually mean undetached is *more* step-efficient.
- Undetached **notably better** than R8a → the detach recipe is **costing accuracy**; TRM's choice is a compute/accuracy trade, and R8a undersold the hierarchy.
- Undetached **worse** than R8a → **detach is load-bearing for generalization** (TRM's claim holds); the per-step credit assignment beats full BPTT here.

**What a negative means:** there's no "fail" here — every branch is a clean finding about the recipe. The only true negative is training instability/NaN from the deep undetached graph, which would be a practicality note.

### R8b-f — H/L Nsup=4, MLP expansion halved (PARAM control)
Config: `urm_r8b_f_hl_exp1.yaml` (HLModel, expansion=1, h=128, **202,385 params**). 80K batches = 320K optimizer steps, eval_interval=2106.

**PARAM-COUNT REALITY (logged up front):** the brief targeted R4d's ~137K by halving MLP. **That is unreachable at h=128:** the two attention stacks alone are ~130K, so even expansion=1 lands at **202,385 params**, not 137K. Trimming further requires cutting h or heads — forbidden (h<128 trips the attention cliff, making a negative uninterpretable). So exp=1 / 202K is the *minimum* reachable by the allowed knob, and it happens to be **param-closest to R4e h=160 (211K)**, not R4d. The control is therefore "H/L at ~R4e's param budget."

**Decision rule (pre-committed, adjusted for the real param count):**
- If H/L-202K **still beats R4e (23.72%)** → the hierarchy is **structural, not a param-count effect**: at the same ~param budget as the best flat single-module model, the split+recipe wins. Strongest version of the structure claim.
- If H/L-202K **falls to ~R4e level (23–24%)** → R8a's margin over R4e was **partly the extra ~60K params** (271K vs 211K); caveat the headline to "hierarchy + modest extra params," and the per-param efficiency claim weakens.
- If H/L-202K **falls toward R4d (21%)** → MLP capacity in the modules matters more than expected; the hierarchy needs the wider MLP. Report as a capacity finding.

**What a negative means:** H/L-202K dropping below R4e would show R8a's single-shot win does not survive param-matching to the best flat model — the cleanest possible deflation of the structure headline. Pre-committed to report it as such.

### R8b appendix (OPTIONAL — only if budget remains)
`urm_r8b_g_hl_halfwidth_APPENDIX.yaml` (HLModel h=92, **141,437 params** ≈ R4d's 137K by WIDTH). **Caveat baked into the config and here:** h=92 < 128 trips the attention cliff; a negative is AMBIGUOUS (hierarchy-needs-params vs starved-attention) and MUST NOT refute the structure claim. Appendix datapoint only.

### R8b results — the hierarchy decomposes into a (param-dependent) single-shot piece and a step-budget pass@K piece; R8a's headline is CORRECTED

Date: 2026-06-16. All controls complete. Data: `results/r8b_summary.tsv`. **This section supersedes the "POSITIVE" framing of the R8a result above** (see the correction banner at the top of the R8a entry) and the "R8a crowned on pass@K" language that was in CLAUDE.md / docs_strategy.md before this date.

**Headline finding (lead with the decomposition, NOT "hierarchy wins").** R8a bundled two *separable* levers that the controls now pull apart:

1. **The H/L slow/fast SPLIT is a SINGLE-SHOT lever — but it is NOT param-free.** It is fully available at Nsup=1: R8b-c (H/L Nsup=1, 270K, 80K steps) = **25.46%**, matching full R8a (25.40% s0) and beating R4d (21.25%) by +4.2pp with no deep-supervision recipe at all. And the Nsup sweep is a single-shot **plateau**: 25.46 (Nsup=1) → 25.74 (Nsup=2) → 25.40 (Nsup=4, s0). So extra supervision steps do nothing for single-shot. **However**, R8b-f (below) shows the split's single-shot edge over R4d is bought by the *params*, not the structure per se: forced down to R4e's param budget (by MLP-halving), the split collapses below both flat baselines.
2. **Supervision depth / optimizer steps (Nsup) is a PASS@K lever, not a single-shot lever.** pass@1000 climbs with the step budget while single-shot sits flat: R8b-c 51.95% (80K opt steps) → R8b-d 53.25% (~160K) → R8a-s0 65.58% (320K), single-shot flat at ~25.4% throughout. **This is the fourth appearance of the same "diversity helps voting, not the mode" pattern in this project** — cf. loops=16 (pass@1000 +3.24pp, single-shot −0.85pp at h=128), R5c longer training (pass@1000 +11.69pp, single-shot +0.17pp), and R4f heavier dropout (pass@1000 +1.94pp, single-shot ≈0). Anything that injects trajectory/candidate diversity lifts the voted metrics without moving the top-1 mode.

#### Single-shot summary (eval exact, step-4/headline for H/L, final step for flat)

| Run | Arch | Params | Opt steps | Single-shot | pass@1000 |
|-----|------|-------:|----------:|------------:|----------:|
| R4d | flat h=128 | 137K | 80K | 21.25% | — |
| R4e | flat h=160 | 211K | 80K | **23.72%** (anchor) | 48.05% |
| R5a | flat h=192 | 301K | 80K | 24.64% | 53.25% |
| R8b-c | H/L Nsup=1 | 270K | 80K | 25.46% | 51.95% |
| **R8b-f** | **H/L Nsup=1 exp=1** | **202K** | **80K** | **18.50% / 20.23%** | 40.91% / 43.51% |
| R8b-b | flat h=128 | 137K | 320K | 20.36% | 50.65% |
| **R8b-a** | **flat h=192** | **301K** | **320K** | **24.60% / 24.92%** | **74.90% / 78.26%** |
| **R8a** | **H/L Nsup=4** | **271K** | **320K** | **25.40% / 24.15%** | **65.58% / 57.79%** |

Multi-seed runs report both seed values; the **band** is what counts, not the mean.

#### R8b-a — flat h=192 @ 320K opt steps (the headline-defending control). CORRECTION of the R8a pass@K claim.

2 seeds: single-shot **24.60% / 24.92%** (band 24.60–24.92), pass@1000 **74.90% / 78.26%** (band 74.9–78.3). Compare R8a's 2-seed bands: single-shot 24.15–25.40, pass@1000 57.8–65.6.

- **Single-shot: TIED / within seed noise.** R8b-a's band (24.60–24.92) sits *inside* R8a's band (24.15–25.40). With both sides at 2 seeds and overlapping bands, the correct word is **tied**, not "edges/beats/wins." At matched 320K optimizer steps, flat h=192 (301K) and H/L (271K) are indistinguishable on single-shot.
- **pass@1000: flat h=192 DECISIVELY BEATS H/L.** Bands 74.9–78.3% vs 57.8–65.6% do not overlap. **This is an explicit correction:** the prior CLAUDE.md / docs_strategy.md framing crowned R8a with a "project-record pass@1000 65.58%." That record was the **4× optimizer-step budget, not the architecture** — a flat single-module model given the *same* 320K steps reaches 74.9–78.3%, comfortably above H/L. R8a is **no longer the pass@K leader**; flat h=192 at matched steps is. (Consistent with lever #2 above and with R5c: pass@K is bought by training/diversity, available to the flat model too.)
- R8a-s2 (24.15% / 57.79%) landed below R8a-s0 on both axes — H/L shows wide pass@K seed variance — which only widens the gap to flat's favor.

#### R8b-f — REDESIGNED matched-param, matched-step structural test (gates the structural claim, 3c). NEGATIVE.

**Why redesigned:** the original brief targeted a ~137K H/L control param-matched to R4d. **That is architecturally impossible** — the two attention stacks (fL+fH) at h=128 are ~131K params alone, so MLP-halving (exp=1) bottoms out at **202,385 params** (verified), and trimming attention is forbidden (h<128 trips the cliff, making a negative uninterpretable). 202K is param-closest to **R4e h=160 (211K)**, so the redesigned control is "H/L at ~R4e's budget." Critically it runs at **Nsup=1** → **80K optimizer steps**, directly comparable to R4e's native 80K (no step confound; legitimate because R8b-c proved single-shot plateaus across Nsup). New config `urm_r8b_f_hl_exp1_nsup1.yaml`. 2 seeds (~1.5h each).

**Result:** single-shot **18.50% / 20.23%** (band 18.5–20.2). R4e (single-seed) = 23.72%. **R8b-f's full 2-seed band falls 3.5–5.2pp BELOW R4e** — and below even R4d's 21.25%.

**Pre-committed decision — NEGATIVE branch:** R8b-f does *not* beat R4e; it loses clearly. Per the rule, **the slow/fast split is NOT param-positive on single-shot.** R8b-c's +4.2pp over R4d was the ~2× params, not the structure. The headline downgrades to: **"H/L matches flat at equal optimizer steps (R8a≈R8b-a single-shot) but is not itself the single-shot driver at fixed params; at R4e's budget the split underperforms flat."** The band is clearly below R4e, so the R4e-single-seed caveat does not rescue it — a second R4e seed is unnecessary (the gap is not within noise).

**Confound, stated plainly (do not over-read):** R8b-f hit its param budget by halving the module MLP (exp 2→1), which alone dropped single-shot ~6pp vs R8b-c (25.46% → ~19%). So part of the collapse is **MLP capacity**, not the param count abstractly: the H/L modules *need* the wider MLP, and you cannot trade MLP width for the split. The honest one-line read: **the split's single-shot benefit is real vs R4d but not free — it requires ~270K params (full-width modules); it does not survive compression to R4e's 211K budget.** The cleanest version of a *positive* structural claim (a split that beats flat at matched params/steps) is therefore **not** supported by this series.

#### R8b-b — flat h=128 @ 320K opt steps (width-closest control). CLEAN NEGATIVE.

Single-shot **20.36%** (1 seed), pass@1000 50.65%. This is *at/below* R4d's 80K-step 21.25%. **Extra optimizer steps do not rescue an under-width flat model on single-shot** — kills "just train the small flat model longer." The mild 320K < 80K single-shot dip (20.36 vs 21.25) is most likely seed/over-training jitter, **not a finding**; flagged and not chased (no second seed run — single-seed caveat stands).

#### R8b-c / R8b-d — Nsup sweep (mechanism attribution). See lever #1/#2 above.

R8b-c (Nsup=1) 25.46% / pass@1000 51.95%; R8b-d (Nsup=2) 25.74% / 53.25%. Single-shot plateau (split does the single-shot work at Nsup=1), pass@K monotone up with Nsup (step-budget lever). These are the cleanest evidence for the decomposition.

#### R8b-e — undetached-carry TRM ablation. UNRESOLVED (step-confounded). No detach conclusion drawn.

Single-shot 23.88%, pass@1000 53.90%. **This ran at 80K optimizer steps (one backward over the full 32-eval graph per batch), 4× FEWER than R8a's 320K.** Detach-vs-undetach is therefore **fully confounded with optimizer-step count** — we cannot attribute the 23.88% vs R8a's 24.15–25.40% to the detach choice. **Logged as unresolved.** A clean test would need an undetached run at matched 320K optimizer steps; **deprioritized**, because R8b-c already shows the deep-supervision recipe (detached or not) does not drive single-shot — the split at Nsup=1 captures the single-shot lift and the recipe only adds pass@K.

#### Net verdict for the R8 line

- **Single-shot ceiling is ~24–25.5% at this scale**, reached by both a 271K H/L and a 301K flat model at matched 320K steps — **a tie**. H/L's only nominal edge is param-count (271K vs 301K), itself within seed noise on single-shot, and it does **not** survive compression to R4e's budget (R8b-f). The split is a real lift over the *small* flat baseline (R4d) but that lift is bought with params, not free structure.
- **pass@K at matched steps is won by the flat model**, not the hierarchy. R8a's prior pass@1000 "record" was the step budget.
- The durable, cross-chapter pattern (now 4×): **diversity levers (loops, longer training, dropout, supervision depth) lift voted metrics, not the single-shot mode.**
- **R8c** (terminal GRAM noise on the hierarchy) is still defensible *as a pass@K experiment*, but should be framed against the corrected baseline: the bar to clear on pass@1000 is now **flat h=192 @ 320K (74.9–78.3%)**, not R8a's 65.58%.

### R8c — FAITHFUL terminal GRAM on the H/L hierarchy (REDUNDANCY RETEST of R7)

Date: 2026-06-20
Config: `config/arch/urm_r8c_gram_hl_h128.yaml`
Script: `scripts/train_r8c_gram_hl.sh`
Code: `models/urm/urm_hl.py` (`HLModel`, terminal-GRAM path), `models/losses.py` (`HLLossHead` GRAM wiring), `scripts/eval_parallel_decode.py` (shared three-arm harness; HL exposes `_run_deterministic_trajectory`/`forward_gram_samples`/`_gram_*` so it runs unchanged).
Baseline: R8a (deterministic H/L, 271K, single-shot ~25.4%, pass@1000 57.8–65.6%). Corrected pass@K bar: **flat h=192 @ 320K = 74.9–78.3% pass@1000** (R8b-a), NOT R8a's superseded 65.58%.

**Why this is the first FAITHFUL test of GRAM in the project.** R7a–R7e flattened GRAM onto a single-component URM backbone with **no slow high-level carry to buffer the noise** (see R7e "Scope caveat"). GRAM as designed decodes `h_T = u_T + ε_T` off a *slow* high-level state while a *fast* low-level loop absorbs the perturbation — the two-timescale hierarchy is load-bearing for the mechanism. R8a restored that hierarchy (deterministically). R8c injects GRAM in its native setting for the first time.

**PRE-COMMITTED FRAMING (written before running): this is a REDUNDANCY TEST, not a bid to win.** The bar moved after R8b: flat h=192 at 320K already hits 74.9–78.3% pass@1000 from *augmentation diversity alone*, and the H/L hierarchy itself is net-negative vs flat at matched compute. **The expected and acceptable outcome is a NULL** — faithful GRAM confirms R7's "redundant with augmentation" verdict generalizes from flattened to hierarchical. A null is a clean capstone for the GRAM line (and is independently predicted by the GRAM paper's own ablations: stochastic guidance helps *multi-solution* tasks far more than *single-target* ones like ARC; see R7e corroboration). **The only positive result that would matter is if perturbation diversity proves ORTHOGONAL to augmentation diversity** — measured explicitly in the three-arm eval, not inferred from a single pass@K number.

**Architecture (faithful to GRAM Sec 2.1, on the H/L carry):**
- Built on the R8a H/L model. Noise goes on the **SLOW fH update ONLY, decoded terminally**: at each supervision step, `h_decode = u_T + ε_T` where `u_T` is the deterministic post-final-fH state and `ε_T` is a k=16 per-example bottleneck draw (prior at eval, posterior at train). **fL refinement stays fully DETERMINISTIC** — ε is NEVER injected into the fast loop (that would rebuild the R7 flattened failure).
- **Carry forward is the CLEAN `u_T`** (deterministic); ε affects ONLY that step's decode (terminal-only, R7e-faithful). This is a deliberate choice, not cargo-culted: it (a) guarantees the σ→0 collapse is bit-exact, (b) keeps the slow trajectory deterministic so supervision steps build a clean trajectory, honoring the R7a–d lesson that per-step trajectory noise disrupts convergence. The alternative (carry the *perturbed* `h_decode`) is a possible R8c2 follow-up if the terminal-only null is clean but suggestive.
- KL on the terminal transition only (GRAM's truncated surrogate), `gram_beta` weighting with 1500-step warmup, per supervision step.

**Guards (decided deliberately, NOT copied from R7):**
- **σ→0 wiring guard (`gram_eps_scale`, run FIRST as smoke):** with ε scaled to 0, the GRAM decode MUST collapse bit-exactly to the deterministic R8a decode. The smoke test (`scripts/smoke_r8c.py` + `tests/test_hl_model.py::TestR8cTerminalGram`) asserts bit-exact equality of the eps_scale=0 decode vs the `deterministic=True` decode — a stronger wiring check than approximate eval-exact, directly catching the posterior-leak/mis-wire class that cost much of R7. If no collapse → STOP, do not run.
- **Posterior-leak guard:** terminal-only injection on a SLOW carry has a different leak surface than R7's per-step flat injection. `gram_posterior_eval_probe` is wired (logs `gram_posterior_eval_exact`) to confirm a healthy KL (not collapsed, not leaking) early in the run. `gram_detach_posterior_recon` is left **FALSE** initially — the k=16 bottleneck alone was leak-tight in R7c2/R7e on the flat arch, and the detach over-killed the KL signal in R7c. **Decision logged:** keep recon gradients on the posterior; flip the detach to true ONLY if the probe shows a leak (train exact saturating / KL spiking). This is NOT a copy of any single R7 config — it picks the R7c2/R7e recon-on setting (which kept KL positive-and-stable) over R7c's detach-on setting (which collapsed KL).

**Single-shot expectation (pre-committed):** single-shot (the mode) is decoded DETERMINISTICALLY at eval (eps=0) and is expected to be **FLAT vs R8a (~25.4%)** — GRAM is a pass@K mechanism per the project's "diversity helps voting, not the mode" principle (this would be its **5th appearance** if confirmed: cf. loops=16, R5c longer training, R4f dropout, R8b Nsup-depth). Log single-shot; do not chase a lift.

**EVAL — THREE-ARM ORTHOGONALITY DESIGN (this is the actual experiment).** A bare pass@K number cannot answer the question, because R8b's pass@K already came from augmentation diversity in the harness. The shared `scripts/eval_parallel_decode.py` measures three arms at matched total decode budget N ∈ {5,10,100,1000}:
- **(A) augmentation-only:** N augmentations × 1 deterministic decode (eps=0). Pure input-transform diversity.
- **(B) perturbation-only:** 1 augmentation × N terminal prior samples. Pure hidden-space diversity.
- **(C) both:** M augmentations × K terminal samples (M·K=N). Tests compounding.

Report pass@1 / pass@N + distinct-grid counts for all three arms. **DECISION RULE (pre-committed):**
- If **(B) ≈ (A)** and **(C) does NOT beat max(A, B)** beyond seed noise → perturbation diversity is **REDUNDANT** with augmentation. R7's verdict generalizes to faithful GRAM. **Clean negative — capstone the GRAM line.** (Expected outcome.)
- If **(C) clears max(A, B)** by a margin beyond seed noise → perturbation adds **ORTHOGONAL** diversity the slow carry unlocked. This is the one outcome that reopens the line; **flag it loudly and propose a 2-seed confirmation before any claim.**
- Compare absolute pass@1000 against the **CORRECTED bar (flat h=192 @ 320K: 74.9–78.3%)**, NOT R8a's superseded 65.58%.

**Compute / confound control:** training compute is **identical to R8a** (same n_sup=4, epochs=31590 → 320K optimizer steps, ~7h). The GRAM multi-sample eval path (`forward_gram_samples`, M=8) runs M extra terminal decodes at **EVAL only** — it does not change training compute. Terminal draws reuse the single converged `u_N` (R7e efficiency pattern), so pass@K cost is dominated by the one deterministic trajectory, not M.

**Verified:** `tests/test_hl_model.py` (R8a 4-tuple→5-tuple updated + `TestR8cTerminalGram`: σ→0 collapse, nonzero-eps perturbation, train KL+grads to fL/fH/GRAM, multi-sample shapes, eval metrics present, single-shot determinism, R8a-path-unchanged-when-disabled). Smoke `scripts/smoke_r8c.py` (σ→0 collapse on the real train path, fL+fH+GRAM grads, VRAM, throughput).

### Pre-launch posterior-leak GUARD (2026-06-21) — GO

The R8c smoke showed `gram_kl` climbing to ~74 in warmup. step_4_exact at the noise
floor was uninformative there: a posterior leak only becomes visible once the
backbone is competent enough to exploit it. Guard run (`scripts/probe_r8c_leak.py`,
not a new experiment): trained R8c to **10K optimizer steps** (2500 batches, ~13 min,
`gram_posterior_eval_probe=true`, committed config otherwise untouched), then
compared posterior-ON vs prior-only eval exact on 60 test batches (30,720 valid examples).

| Signal | Value |
|--------|-------|
| train step_4_exact @ 10K steps | 0.0156 → **0.074** (peak 0.10 @ batch 1500) — OFF the noise floor, climbing NORMALLY (no R7a-style fast saturation to 1.0) |
| train gram_kl | ~70–77, **stable** (not runaway) |
| prior sigma_mean | 1.02 |
| **prior-only eval exact** (deterministic, no labels) | **0.0065%** |
| **posterior-ON eval exact** (labels fed) | **0.0423%** |
| **GAP (posterior-on − prior-only)** | **+0.036pp** |

**VERDICT: GO — KL≈74 is the benign expressive-posterior case (R7c2/R7e pattern), NOT a leak. `gram_detach_posterior_recon` stays false.** Two independent signals agree:
1. **Posterior-ON does not beat prior-only** (gap +0.036pp ≈ 0). This is decisive *independent of backbone competence*: a real leak (R7a) routes the answer through ε so that, **with labels fed, the decode reads the answer off `h_decode` near-perfectly regardless of how good the backbone is**. Posterior-ON sitting at 0.04% even *with* labels proves the k=16 bottleneck physically cannot pass a 100-token grid through — the posterior encodes at most benign label-correlated strategy bits, not the answer.
2. **Training curve is clean** — train exact climbs normally to ~7–10% at 10K steps (cf. R7a's leak signature: train→100% within hundreds of steps). KL high but stable.

Caveat (stated, does not change the verdict): both eval rates are near floor at 10K steps (test single-shot only reaches ~25% at 320K), so the gap has limited dynamic range. But signal #1's logic does not depend on absolute accuracy — a leak would force posterior-ON *high*, not leave it at floor — and signal #2 (training curve) is fully independent. Both point to benign.

**Three-arm harness check (eval_parallel_decode.py arm B):** CONFIRMED correct, not confounded. Arm B (perturbation-only) collects terminal GRAM draws ONLY for `aug_idx==0` — a single fixed augmentation per puzzle/input — and varies only GRAM prior samples; augmentation is held fixed. (Nuance: `aug_idx==0` is the first augmentation in dataloader order, not guaranteed the canonical identity orientation, but it is a single fixed orientation per puzzle, which is what arm B requires.)

### Result (2026-06-21, 320K opt steps / 6h59m) — ORTHOGONALITY REOPENS, but NOT a practical win (accuracy tax persists). 1 seed — NOT yet a claim.

Run `R8c-gram-hl-h128-260621` (wandb `sgp4buer`). 301K params, 3.18 it/s. Training healthy and leak-free: train step_4_exact 68.4%, `gram_kl` settled to ~56 (down from the ~70 warmup peak — the warmup-completion path the leak guard predicted), no saturation. Three-arm eval: `results/r8c_three_arm_eval.txt` (163 backbone passes + 79,480 terminal draws, 61.5s).

**Two findings, both load-bearing — report them together, do not cherry-pick the orthogonality.**

**1. The GRAM accuracy TAX persists on the hierarchy (R7's core finding generalizes).** The deterministic backbone is materially worse than R8a's. Arm A (augmentation-only, deterministic decode — directly comparable to R8a's arc.py pass@K):

| metric | R8c arm A | R8a (s0) | corrected bar: flat h=192 @320K |
|--------|----------:|---------:|--------------------------------:|
| pass@1 | 16–20% | 32.47% | — |
| pass@100 | 31.82% | 61.04% | — |
| pass@1000 | **38.96%** | 65.58% | **74.9–78.3%** |

R8c's deterministic pass@1000 (≈39%, corroborated by wandb ARC/pass@1000 42.2%) sits **~26pp below R8a** and **~36pp below the corrected flat bar**. Training with the posterior perturbation + KL shaped a worse-generalizing backbone — the same accuracy tax R7a–R7e paid on the flat arch, now on the hierarchy. The slow carry did NOT buffer the tax away.

**2. Perturbation diversity is ORTHOGONAL to augmentation on the hierarchy (QUALITATIVE flip vs flattened R7e).** Arm C (aug × perturb) compounds beyond max(A,B) at high budget — the one outcome the pre-committed rule flagged as line-reopening:

| N | A (aug-only) | B (perturb-only) | C (cross) | C − max(A,B) | verdict |
|---:|---:|---:|---:|---:|:--|
| 5 | 19.48% | 19.48% | 19.48% | +0.00 | neutral |
| 10 | 22.73% | 19.48% | 22.08% | −0.65 | redundant |
| 100 | 31.82% | 24.68% | **37.66%** | **+5.84** | ORTHOGONAL |
| 1000 | 38.96% | 25.32% | **46.75%** | **+7.79** | ORTHOGONAL |

This is a genuine **qualitative reversal of the R7e (flattened) verdict**, where arm C *never* beat arm A at any N (C was redundant/worse throughout). Mechanism is coherent: arm B alone is weak (distinct grids grow 3.2→146.3 but pass@N saturates at ~25% — diverse-but-mostly-wrong, exactly like R7e), yet B's errors are *decorrelated from* augmentation's, so the union (C) catches solutions neither finds alone. **The two-timescale slow carry is what converts hidden-space perturbation from redundant (flattened) to orthogonal (hierarchical)** — the load-bearing role R7e's scope-caveat predicted for the hierarchy.

**Synthesis — orthogonal but uncompetitive.** The mechanism question reopens (perturbation adds real, compounding diversity the slow carry unlocked), BUT it is **NOT a practical win**: arm C's best (46.75% @ N=1000) is off a GRAM-degraded base, still **~28–31pp below the augmentation-only flat baseline (74.9–78.3%)**. Orthogonal diversity stacked on a taxed backbone loses to plain augmentation on a clean one. Single-shot did not stay "flat vs R8a" as hypothesized — it *dropped* (the tax), so the "diversity helps voting not the mode" framing is complicated here: the tax lowers the mode AND the augmentation-voted ceiling, while perturbation adds orthogonal voting diversity on top.

**Per the pre-committed rule: the ORTHOGONAL branch fired → flag LOUDLY, do NOT claim, propose a 2-seed confirmation before any orthogonality claim.** The +5.84/+7.79pp margins are consistent across two budgets and mechanistically coherent (unlikely pure noise), but this is 1 seed.

#### Confirmation step 1 — eval-seed STABILITY FLOOR (PASSED, 2026-06-21)

Before spending a trained-seed slot, isolate *sampling* noise: same checkpoint, same augmentation pool, vary ONLY the GRAM prior draws. Added `--seed` to `scripts/eval_parallel_decode.py` (re-seeds the torch RNG *after* model/dataloader setup, so only Phase-1 prior `randn` changes). 4 seeds (`results/r8c_evalseed_{0..3}.txt`):

| seed | arm C − max(A,B) @100 | @1000 | arm C abs @1000 |
|-----:|----------------------:|------:|----------------:|
| 0 | +3.90 | +9.09 | 48.05% |
| 1 | +5.19 | +5.19 | 44.16% |
| 2 | +2.60 | +7.79 | 46.75% |
| 3 | +4.55 | +6.49 | 45.45% |

**Margin is positive at every seed** (N=100: +2.6–5.2pp; N=1000: +5.2–9.1pp), never flipping to redundant/neutral at high budget. The compounding is not a single-sampling fluke — it survives GRAM-draw resampling on the fixed checkpoint. (N=5/10 stay neutral/redundant across seeds, as expected — compounding needs budget.) **Stability floor cleared → proceed to the stronger test: a second TRAINED seed.**

#### Confirmation step 2 — cross-TRAINED-seed replication (REPLICATES → GRAM CAPSTONE)

The eval-seed floor only varies sampling on one backbone. The decisive test is whether the compounding margin replicates across an independently *trained* R8c seed (training noise, not just sampling noise). **Pre-committed decision rule (set before the seed-1 result):**
- **Replicates** (seed-1 arm C also beats max(A,B) at N≥100 by a margin overlapping seed-0's band) → write the orthogonality as the **GRAM-line capstone**.
- **Does not replicate** (seed-1 margin ≈ 0 or negative at N≥100) → report as **single-seed-suggestive**; GRAM line closes on the original R7 redundancy verdict.

**Result (2026-06-22): REPLICATES.** Second independently-trained seed `R8c-gram-hl-h128-260621-s1` (wandb `79j7jg51`, 6h58m, healthy: train step_4_exact 67.2%, gram_kl 61.8). Three-arm eval at 4 sampling seeds each (`results/r8c_s1_evalseed_{0..3}.txt`). Arm C − max(A,B), all 8 sampling runs per budget:

| budget | trained seed=0 band | trained seed=1 band | overlap? |
|-------:|--------------------:|--------------------:|:--------:|
| N=100 | +2.6 to +5.2pp | +4.6 to +6.5pp | yes (all positive) |
| N=1000 | +5.2 to +9.1pp | +5.2 to +7.1pp | yes (all positive) |

**Every one of the 16 measurements per budget is positive; the two trained-seed bands overlap.** The compounding survives both GRAM-draw resampling (step 1) and an independent retrain (step 2). Arm C absolute @1000 ≈ 44–48% on both seeds. (Deterministic backbones differ by trained seed — seed-0 ARC pass@1 19.5% vs seed-1 26.6% — but BOTH pay the GRAM tax: arm-A pass@1000 ≈ 39% on both, far below R8a 65.6% and the corrected flat bar.)

#### R8c CAPSTONE (final verdict for the GRAM line)

**The slow two-timescale carry makes hidden-space perturbation ORTHOGONAL to input augmentation — it is REDUNDANT when flattened (R7e), orthogonal on the hierarchy (R8c, replicated across 2 trained × 4 sampling seeds).** Arm C (aug × perturb) compounds beyond either source alone by +3–9pp pass@1000 at N≥100; arm B alone stays diverse-but-mostly-wrong (the R7e signature), so the gain is genuine decorrelation, not arm B being good. This is the load-bearing role R7e's scope caveat hypothesized for the missing slow carry, now confirmed.

**BUT it is not a practical win, because GRAM's training accuracy TAX also generalizes from flat to hierarchical.** The perturbation+KL training degrades the deterministic backbone by ~26pp pass@1000 vs deterministic R8a, so the orthogonal stack (arm C ~44–48% @1000) sits ~28–31pp below the augmentation-only flat baseline (74.9–78.3%). Orthogonal diversity on a taxed backbone loses to plain augmentation on a clean one.

**Net for the project:** the practical lever remains augmentation (and width — R4/R5). R8c sharpens the GRAM negative from "redundant everywhere" to a precise, replicated mechanistic claim: *hidden-space stochastic guidance is redundant with augmentation when the recurrence is flattened, and becomes orthogonal-but-still-tax-dominated once the two-timescale hierarchy is restored.* This capstones the GRAM line (chapter 4) on a stronger note than the flat R7 null alone. A future direction IF the tax were the target: decouple the exploration distribution from the training objective (e.g. post-hoc/fine-tuned terminal sampler on a clean R8a backbone) so orthogonal diversity stacks on an untaxed base — not pursued here; the practical lever is settled.
