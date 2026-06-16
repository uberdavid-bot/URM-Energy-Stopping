# Research Strategy

## Core Research Question
What mechanisms let a small shared-backbone transformer iteratively refine its predictions on discrete abstract reasoning (ARC-AGI), and which actually pay off on consumer hardware? The project is a sequence of controlled chapters, each isolating one refinement mechanism on the same backbone:

1. **Implicit vs explicit refinement (energy / MCMC)** — does a learned energy function with explicit gradient descent in hidden space beat implicit URM recurrence? **CLOSED, NEGATIVE.** (R2/R3)
2. **Width scaling** — with energy ruled out, does the backbone itself have headroom? **Width is the lever; other architectural axes are not.** (R4/R5)
3. **Attention architecture** — can attention-level changes lift per-step refinement quality at fixed width? **PLANNED, not yet run.** (R6)
4. **Stochastic latent transitions (GRAM)** — does VAE-style hidden-space noise add useful trajectory diversity? **CLOSED on the flattened single-module arch; redundant with input augmentation. Re-opens once the hierarchy exists.** (R7)
5. **Hierarchical H/L structure** — does a two-timescale (slow fH / fast fL) hierarchy with the TRM training recipe beat the flat single-module backbone at matched params? **CLOSED, NEGATIVE/NEUTRAL** (R8a+R8b): at matched optimizer steps the hierarchy *ties* flat h=192 on single-shot and *loses* on pass@K; at matched params it loses on single-shot (R8b-f). The slow/fast split lifts over the small flat baseline but the lift is param-dependent, not free structure. (R8)

The original headline — energy-vs-recurrence — is now chapter 1 of this arc, a documented sub-thesis that closed negative. Its design philosophy, anti-patterns, and clean negative results are load-bearing for reproducibility and the paper's negative-results narrative, and are preserved in full below and in `docs_hypotheses.md`.

## Framing (chapter 1 — energy, the original sub-thesis)
URM recurrence is *implicit* energy minimization — shared transformer weights applied repeatedly perform gradient-descent-like updates in hidden space, guided by re-injected input embeddings. Q-halt is a learned stopping detector bolted on top.

EBT-style refinement is *explicit* energy minimization — a learned scalar energy function E(input, hidden) provides gradients directly in hidden space, with energy convergence as a principled stopping criterion.

The project implements both approaches in a shared architecture (same backbone, same embeddings, same lm_head) and compares them at matched compute. The goal was never to prove one universally better, but to characterize when explicit energy adds value over implicit recurrence. **Outcome: it does not, on discrete ARC at this scale** — within-trajectory energy ranking never generalized to cross-input ranking (R2), and a create_graph-trained energy landscape descends monotonically but orthogonally to decoding quality (R3/R3b). See "Resolved Questions" and "Dead Ends" below.

## Current Best Results
**CORRECTED 2026-06-16 by the R8b controls (see `docs_hypotheses.md` "R8b results").** The earlier framing crowned R8a on both single-shot and pass@K; the controls show that at **matched 320K optimizer steps, single-shot is a near-tie** between the H/L hierarchy and flat h=192, and **flat h=192 leads pass@K**. R8a is no longer crowned on pass@1000.
- **Single-shot — near-tie at matched steps (320K):** H/L R8a (271K) 24.15–25.40% (2 seeds) vs flat h=192 R8b-a (301K) 24.60–24.92% (2 seeds). **Overlapping bands → tied / within seed noise.** H/L's only nominal edge is param-count (271K vs 301K), itself inside the noise. The single-shot ceiling at this scale is ~24–25.5%, reached by both architectures.
- **pass@K — flat h=192 leads at matched steps:** R8b-a pass@1000 74.9–78.3% (2 seeds) vs R8a 57.8–65.6% (2 seeds), no overlap. R8a's prior "record 65.58%" was the **4× optimizer-step budget, not the architecture** — given the same 320K steps the flat model wins. (Same diversity-helps-voting pattern as R5c/loops/dropout.)
- **H/L param-efficiency claim — NOT supported as a fixed-param structural win.** The redesigned param+step-matched control R8b-f (H/L MLP-halved to 202K, Nsup=1, 80K steps) = **18.5–20.2%**, clearly *below* R4e h=160 (211K, 23.72%, 80K). The slow/fast split is a real lift over the *small* flat baseline (R4d 21.25%) but it is **param-dependent, not free structure**; compressed to R4e's budget it underperforms flat. (The 137K-vs-R4d match the brief asked for was architecturally impossible — two attention stacks are ~131K alone.)
- **Best single-module single-shot:** R5a h=192 — 24.64% eval exact (24.86% peak), 301K params, pass@1 29.22%, pass@1000 53.25%. 80K steps.
- **Best pass@K (matched-step):** flat h=192 R8b-a @ 320K — 301K params, single-shot 24.6–24.9% but **pass@1000 74.9–78.3%**, the project's strongest voted-metric result.
- **Best single-shot efficiency point:** R4e h=160 — 23.72% eval exact / 48.05% pass@1000 at 211K params, ~2h38m.

Width-scaling curve (eval exact, single-shot, 80K steps): h=96 → 15.59%, h=128 → 21.25%, h=160 → 23.72%, h=192 → 24.64%. Decelerating but monotonic; loops>8 is a trap at every width. **The ~24–25% single-shot ceiling is NOT broken by the hierarchy:** at matched optimizer steps H/L ties flat h=192, and at matched params it loses (R8b-f). The hierarchy's apparent single-shot lift in R8a came from training to 320K steps at ~270K params, both of which a flat model can also use.

**Historical baselines (subordinate, energy chapter / pre-deep-supervision).** R2c URM with position-aware energy co-training (d=1, h=64): 6.95% eval exact, the best of the h=64 energy runs — energy co-training acted as capacity-starvation regularization that did NOT survive scaling (R2c-h96 *lags* its baseline by −3.81pp). R1h (no dropout): 3.76%; R1i (dropout=0.1): 5.33%. The pre-deep-supervision R1-full URM (h=128/exp=4/depth=2, 530K params) hit 25.3% pass@1 / 85.9% token acc but with a completely flat per-step curve (0.6% variation) — it converged in 1 step and had no refinement to study.

## Experiment Sequence

### Phase 1: Find the Right Scale (R1) — COMPLETE
**Validated config**: depth=1, h=64, expansion=2, 8 recurrence steps, 10×10 grids, ~35K params. Uses `forward_trajectory()` with deep supervision (weighted per-step reconstruction + Q-halt loss, linear ramp `(t+1)/N`, no detach between steps).

R1h confirmed monotonic per-step improvement: 0.13% → 3.76% exact accuracy step 1→6 (29× gain). Delta norms decrease monotonically (0.008 → 0.0009). This resolves the Phase 1 prerequisite — multi-step convergence exists, and trajectory quality spread is sufficient for energy training.

Key finding: The flat per-step curves in R1a–R1g were caused by `.detach()` between carry-based steps, not by model capacity or problem difficulty. Deep supervision + cross-step gradient flow is the fix. The TRM paper (Jolicoeur-Martineau, 2025) predicted this — they found deep supervision to be the single largest contributor to recurrence benefit.

### Phase 2: Train Energy as Verifier via Trajectory Supervision (R2) — COMPLETE, FAILED
Co-trained energy head alongside URM using trajectory ranking loss. First-order only.

**Result: Within-trajectory ranking succeeds, cross-input ranking fails.**
- R2 (no dropout): Train Spearman -1.0, eval Spearman -0.48. Energy pass@K near zero.
- R2b (dropout backbone): Eval Spearman improved to -0.585. Energy pass@K still near zero.
- R2c (position-aware MLP): Eval Spearman collapsed to -0.069. Energy pass@K still near zero. BUT: best URM eval exact (6.95%) and Q-halt pass@K (26.0% @100, 29.2% @1000) — energy co-training helps backbone as regularizer.
- Eval-only ranking comparison (energy drop, best-step energy): all strategies fail equally.

**Root cause:** Trajectory ranking teaches step ordering within a single puzzle's trajectory (step 6 > step 1). This doesn't transfer to ranking predictions across different puzzles. The energy head learns puzzle-specific hidden state patterns, not abstract prediction quality.

**Positive finding:** Energy co-training (especially position-aware R2c) significantly improves the backbone via multi-task regularization, even though the energy ranking signal itself doesn't generalize.

### Phase 2.5: Energy Reranking + Stopping (R2.5) — BLOCKED
Energy reranking cannot beat Q-halt with current training signal. The R2 series gate for R2.5 was not met. R2.5 as originally designed (eval-only comparison) was partially done via `scripts/eval_energy_ranking.py` on R2b — confirmed failure at all K values.

### Phase 3: MCMC Refinement (R3) — COMPLETE, FAILED
Bypassed the blocked R2.5 gate (energy ranking) and tested MCMC refinement directly, since R3 trains the energy head *with MCMC in the loop* (a different training distribution than R2's trajectory ranking). R3 (step_size=0.01) was a no-op (~150× too small a perturbation vs URM step magnitude); R3b (step_size=0.1) gave a meaningful perturbation but mcmc_improvement ≈ 0 — see Phase 3b. The original plan below is preserved for the design rationale.

Trade off URM steps for MCMC steps: M URM + K MCMC at matched total compute (M+K = N). Start with M = N-2 (most URM, little MCMC) and decrease M.

This is where second-order gradient tricks become relevant:
- Langevin noise during training: `hidden = hidden - step_size * grad + noise_scale * randn_like(hidden)` (drop noise at inference)
- Step size annealing across MCMC trajectory: `step_size * (1 - t/T)` (IRED-inspired coarse-to-fine)
- Separate gradient clipping for energy head
- No detach between MCMC steps during training (create_graph=True)

Success criterion: mcmc_improvement > 0 (refined predictions better than unrefined at same checkpoint). Hybrid accuracy > pure URM accuracy at matched total steps.

### Phase 3b: Pure EBT Ablation (R3b) — COMPLETE, FAILED
Ran hybrid 5 URM + 3 MCMC at meaningful magnitude (step_size=0.1). Energy landscape descends monotonically at every eval but **orthogonally to decoding quality**: mcmc_improvement = −0.02% (oscillating around zero across 15 evals), and the backbone pays −2.94pp vs R1-h96 for the second-order signal. Combined with R3 (step_size=0.01, no-op) and R3-diag (Q-halt-as-energy goes adversarial), this closes the energy/MCMC chapter: explicit hidden-space energy refinement does not beat implicit URM recurrence on discrete ARC at this scale.

### Phase 4: Backbone Architecture Probes — Width Scaling (R4/R5) — COMPLETE
With energy ruled out, tested whether the URM backbone itself had headroom. **Width was the only lever that worked.**
- **R4a registers (skipped), R4b XSA (neutral), R4c/R5b loops=16 (harmful at every width — slow relaxation to worse fixed points), R4f heavier regularization (no eval gain).**
- **R4d→R4e→R5a width sweep**: h=128 21.25% → h=160 23.72% → h=192 24.64% eval exact. Decelerating (3.14pp/doubling → 0.73pp/sub-doubling) but monotonic. Single-shot saturates ~h=160–192 / ~24–25% at 80K steps.
- **R5c longer training (120K @ h=160)**: single-shot saturates but pass@K keeps climbing to pass@1000 59.74% — productive memorization that surfaces through voting.
- Key reframe: R4c retired the "oscillation" failure-mode diagnosis (the 0.003 delta-norm threshold was ~30× too tight; hidden states slowly relax to wrong basins, they don't cycle). Wider models have *larger* step-8 delta norms but better accuracy.

### Phase 5: Attention Architecture Sweep (R6) — PLANNED, NOT YET RUN
Eight single-knob attention variants at h=128 (sink logits, learnable temperature, registers, head-count {2,8,16}, partial RoPE, GQA). Configs and field implementations are committed; no run executed — GRAM (R7) and the hierarchy (R8) took priority. See `docs_hypotheses.md` R6 stub. Do not infer outcomes.

### Phase 6: Stochastic Latent Transitions — GRAM (R7) — COMPLETE on flattened arch, NEGATIVE
VAE-style prior/posterior perturbation of hidden states (GRAM; Generative Recursive Reasoning, Gao et al. 2025). Progressed through a posterior-leak fix saga (R7a one-pass leak → R7b two-pass leak → R7c k=16 per-example bottleneck closes it → R7c2 confirms posterior can learn) to two clean negatives:
- **Per-step noise taxes accuracy** (R7c2 anti-refinement −20.85pp; R7d delta-norm-calibrated σ still −9.42pp — and R7d's σ scheme was *non-GRAM* anyway).
- **Terminal-only GRAM** (R7e, GRAM-faithful learned σ_θ at the converged state): generates diverse hidden-space samples but they are **redundant with and inferior to input augmentation** for pass@K (R7e-eval: ARM C cross never beats augmentation-only ARM A at any N). The GRAM paper's own Table 3b ablations predict this on single-target benchmarks.
- **Scope caveat**: this closes *flattened* GRAM (single-module, no slow carry to buffer the noise), not GRAM proper. GRAM assumes the two-timescale hierarchy R7 lacked — which motivates R8.

### Phase 7: Hierarchical H/L Structure (R8) — R8a+R8b COMPLETE; CORRECTED to NEGATIVE/NEUTRAL
Restores the HRM/GRAM two-timescale hierarchy (separate-param fL/fH modules, one decode per supervision step, detach-between-steps TRM training recipe) that R4d's flat single-module backbone only approximated. **R8a interim read (271K, 320K opt steps) looked positive — 25.40% / pass@1000 65.58% — but the R8b controls corrected it:**
- **Single-shot is a tie at matched steps.** Flat h=192 at the same 320K optimizer steps (R8b-a, 2 seeds 24.60–24.92%) overlaps R8a's 2-seed band (24.15–25.40%). The R8a single-shot "lift" was 320K steps × ~270K params, both available to a flat model.
- **pass@K is won by the flat model at matched steps.** R8b-a pass@1000 74.9–78.3% > R8a 57.8–65.6%. R8a's "record" was the step budget, not the architecture.
- **The split is not a fixed-param single-shot win.** The matched-param/step control R8b-f (H/L MLP-halved to 202K, Nsup=1, 80K steps) = 18.5–20.2%, below R4e (211K, 23.72%). The split helps vs the *small* flat baseline (R4d) but the help is bought with params (chiefly module MLP width), not free structure. (The originally-briefed 137K-vs-R4d control was architecturally impossible — two attention stacks ≈131K alone — hence the redesign to Nsup=1 vs R4e.)
- **Decomposition (the durable takeaway):** the H/L split is a single-shot lever (plateaus across Nsup) and supervision-depth/optimizer-steps is a pass@K lever — the 4th instance of "diversity helps voting, not the mode" (cf. loops=16, R5c, R4f).
- **R8b-e detach ablation:** unresolved (step-confounded at 80K vs R8a's 320K); deprioritized.
**Next:** **R8c** (terminal GRAM noise on the hierarchy) remains worth running *as a pass@K experiment*, but the bar to clear is now flat h=192 @ 320K (pass@1000 74.9–78.3%), not R8a's 65.58%. A compute-matched single-shot win for the hierarchy is no longer an open expectation.

## Dead Ends (from prior experiments)
- **Contrastive loss as sole energy training signal**: energy collapse to trivial solution (Exp 1). Trajectory ranking subsumes contrastive and doesn't collapse.
- **Refined-only reconstruction loss with MCMC**: destroys URM learning (Exp 3a)
- **MCMC on top of fully-converged URM**: no room for improvement (Exp 3b, Exp 4)
- **Over-parameterized model on easy grids**: converges too fast for any refinement to help. Quality spread collapses → trajectory signal dies.
- **DSM (denoising score matching)**: unnecessary given tractable second-order gradients, trains on wrong distribution
- **Sequential training (freeze URM, then train energy)**: quality spread only exists during URM learning. Co-training is required.
- **Trajectory ranking for cross-input energy verification** (R2/R2b/R2c): Within-trajectory ordering doesn't transfer to cross-input ranking. Energy head memorizes puzzle-specific patterns. More capacity (position-aware MLP) makes eval Spearman worse, not better.
- **Mean pooling energy head** (R2/R2b): destroys spatial information. But position-aware heads (R2c) didn't fix ranking either — the problem is the training signal, not the architecture.
- **Energy-gradient MCMC refinement** (R3/R3b): a create_graph-trained energy landscape descends monotonically but orthogonally to decoding quality; mcmc_improvement ≈ 0 and the backbone pays for the second-order signal. Q-halt-as-energy (R3-diag) goes adversarial. Explicit energy refinement does not beat implicit URM recurrence on discrete ARC at this scale.
- **loops>8 (extended refinement)** (R4c/R5b): polishes toward worse fixed points at every width tested — slow relaxation to wrong basins, not limit cycles. Stay in loops=[6,10].
- **Stochastic latent transitions on the flattened backbone** (R7a–R7e): per-step noise taxes accuracy; terminal-only GRAM is redundant with input augmentation for pass@K. Closed on the single-module arch; re-opens only with the hierarchy (R8c). Energy/GRAM-style hidden-space diversity loses to input-space augmentation here.

## Key Architectural Decisions
- **Energy in hidden space**: E(input_embeddings, hidden) where both are [B, seq_len, hidden_dim]. No soft-embedding bridge.
- **Trajectory ranking loss** as primary energy training signal: dense, ordered, anti-collapse.
- **Single recurrence loop**: no H_cycles/L_cycles distinction. Every step gets gradients and evaluation.
- **Matched compute comparison**: always compare with equal total steps, never "free" extra compute.
- **Co-train energy head with URM**: energy head sees diverse trajectories while URM is still learning.

## Resolved Questions (energy chapter — answered, mostly negative)
- **Can MCMC (R3) force generalizable energy features?** **NO** (R3/R3b). A create_graph-trained energy head learns a monotonically descending landscape, but the descent direction is orthogonal to lm_head decoding quality — mcmc_improvement ≈ 0 at step_size=0.01 (no-op) and 0.1 (meaningful magnitude, oscillates around zero). The energy surface and reconstruction-quality surface are different functions of hidden states.
- **Is cross-puzzle contrastive training needed / does it help?** **Tested and it fails as implemented** (R2i-h96). Cross-trajectory ranking removes the step-index shortcut structurally but anti-aligns with eval (eval Spearman +0.118) because `_sample_batch` fills each training batch with augmentations of ONE puzzle — train (within-puzzle) ≠ eval (cross-puzzle) distribution. A genuine cross-puzzle signal requires re-plumbing the dataloader; open as a *data-pipeline* question, dead as an energy-head fix.
- **Can energy co-training be improved as a regularizer?** **NO at scale** (R2c-h96). The h=64 backbone gain (6.95% vs 5.33%) was a capacity-starvation crutch; at h=96 the same energy loss *lags* the plain baseline by −3.81pp (train exact also drops — it consumes capacity, not overfit budget). A1/A2/A3 nailed the h=64 mechanism (structured multi-task regularization, inverse-U peaked at elw≈0.1–0.2), but it does not survive width.
- **Is Q-halt fundamentally better than energy for verification?** **Effectively yes** (R2/R2b/R2c, R3-diag). Energy reranking never beat Q-halt at any K; Q-halt is well-calibrated (88% of wrong predictions correctly don't fire). Q-halt's per-sample signal is more informative than per-trajectory ranking. Ranking noise (R2g) produced the first meaningful negative eval Spearman (−0.227) but still well below Q-halt.
- **Should the energy head have separate parameters from backbone?** Partially answered (A3): detaching hidden states before the energy head gives *better* eval Spearman (−0.264 vs coupled −0.069) — coupling drags the head toward puzzle-specific backbone features — but still not discriminative enough to make energy pass@K positive. A fully separate verification network was not built; the energy line closed before it became worth the cost.

## Open Questions (current arc)
- **Does the H/L hierarchy beat the flat backbone at matched params?** ANSWERED, NO (R8a+R8b). At matched optimizer steps it ties flat h=192 on single-shot and loses on pass@K; at matched params it loses on single-shot (R8b-f). The null ("width is the only lever; the hierarchy spends params on a structural prior ARC-10×10 doesn't need") is **not rejected** at this scale — the split's lift over the small flat baseline is param-dependent.
- **Does terminal GRAM noise help once a real two-timescale carry exists?** R7 closed it only on the flattened arch. R8c (post-R8a) is the native-setting retest.
- **Can a better ranker push pass@1 past the ~24–25% single-shot ceiling?** R5c showed pass@K keeps climbing with longer training while Q-halt accuracy *drops* (83% → 80%) — so the pass@K gain is a richer top-1 distribution, not better ranking. An augmentation-aware or longer-training-calibrated ranker might convert more of that into pass@1.
- **Is there any cheap single-shot lever left below h≈160?** Width (decelerating), attention variants (R6, untested), and hierarchy (R8) are the remaining candidates.
