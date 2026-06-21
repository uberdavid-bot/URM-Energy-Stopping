#!/bin/bash
# R8c — FAITHFUL terminal GRAM on the H/L hierarchy (redundancy retest of R7).
#
# Identical training recipe to R8a (separate fL/fH, TRM detach-carry deep
# supervision, n_sup=4) PLUS terminal GRAM on the SLOW state, decode-only. fL
# stays deterministic. See docs_hypotheses.md "R8c" and config/arch/urm_r8c_gram_hl_h128.yaml.
#
# Budget: matched to R8a — same BATCHES (epochs=31590), n_sup=4 => 320K optimizer
# steps, ~7h on 3090. Training compute identical to R8a; GRAM eval (M=8) is eval-only.
#
# PRE-COMMITTED: redundancy test, null is the expected/clean outcome. The post-run
# three-arm orthogonality eval is the actual experiment:
#   conda run -n urm python scripts/eval_parallel_decode.py \
#     --checkpoint checkpoints/<run> --data_path data/arc1concept-aug-1000-size-10
# Corrected pass@1000 bar: flat h=192 @ 320K = 74.9-78.3% (NOT R8a's 65.58%).

set -e

CONDA_RUN="conda run -n urm --no-capture-output"

if pgrep -f "pretrain.py" > /dev/null; then
    echo "ERROR: pretrain.py already running. Kill before launching R8c."
    exit 1
fi
mem_used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [ "$mem_used" -gt 2000 ]; then
    echo "WARNING: GPU has ${mem_used}MB allocated — previous run may not have cleaned up."
fi

run_name="R8c-gram-hl-h128-$(date +%y%m%d)"
checkpoint_path="checkpoints/${run_name}"
mkdir -p $checkpoint_path
echo "=== R8c: terminal GRAM on H/L hierarchy, h=128, n_sup=4 ==="
DISABLE_COMPILE=1 $CONDA_RUN torchrun --nproc-per-node 1 pretrain.py \
  arch=urm_r8c_gram_hl_h128 \
  data_path=data/arc1concept-aug-1000-size-10 \
  epochs=31590 \
  eval_interval=2106 \
  global_batch_size=512 \
  lr=3e-4 \
  lr_min_ratio=1.0 \
  lr_warmup_steps=100 \
  beta1=0.9 \
  beta2=0.95 \
  weight_decay=0.1 \
  puzzle_emb_lr=1e-2 \
  puzzle_emb_weight_decay=0.01 \
  target_q_update_every=10 \
  grad_clip_backbone=5.0 \
  +ema=True \
  +run_name=$run_name \
  +checkpoint_path=$checkpoint_path
echo "=== R8c complete ==="
echo "Single-shot (expected FLAT vs R8a ~25.4%): all.step_4_exact_accuracy"
echo "GRAM eval: all.gram_majority_exact, all.gram_qhalt_bestof_exact, all.gram_sigma_mean, all.gram_kl"
echo "Then run the three-arm orthogonality eval (scripts/eval_parallel_decode.py) — the actual experiment."
