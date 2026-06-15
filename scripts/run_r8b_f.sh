#!/bin/bash
# Resume helper: run ONLY R8b-f (the one R8b run left incomplete when the machine
# was restarted on 2026-06-15). R8b-a/b/c/d/e all completed — do NOT re-run them.
#
# R8b-f = H/L Nsup=4, MLP expansion=1 (param control, ~202K params). 80K batches =
# 320K optimizer steps, ~6.5h on the 3090. Appends its result line to
# results/r8b_summary.tsv on completion (same format as the other 5 rows).
#
# Launch:  nohup bash scripts/run_r8b_f.sh > logs/r8b_f_resume.log 2>&1 &
set -u

CONDA_RUN="conda run -n urm --no-capture-output"
DATA=data/arc1concept-aug-1000-size-10
run_name="R8b-f-hl-exp1-$(date +%y%m%d)"
ckpt="checkpoints/${run_name}"
log="logs/${run_name}.log"
mkdir -p logs results "$ckpt"

# Safety: refuse to start if a training run is already on the GPU.
if pgrep -f "torchrun.*pretrain" > /dev/null; then
    echo "ERROR: a torchrun/pretrain process is already running. Aborting."
    exit 1
fi

echo "=== ${run_name} start: $(date) ==="
DISABLE_COMPILE=1 $CONDA_RUN torchrun --nproc-per-node 1 pretrain.py \
    arch=urm_r8b_f_hl_exp1 \
    data_path=$DATA \
    epochs=31590 \
    eval_interval=2106 \
    global_batch_size=512 \
    lr=3e-4 lr_min_ratio=1.0 lr_warmup_steps=100 beta1=0.9 beta2=0.95 \
    weight_decay=0.1 puzzle_emb_lr=1e-2 puzzle_emb_weight_decay=0.01 \
    target_q_update_every=10 grad_clip_backbone=5.0 \
    +seed=0 \
    +ema=True \
    +run_name=$run_name \
    +checkpoint_path=$ckpt \
    > "$log" 2>&1
rc=$?

echo "=== ${run_name} exit code: ${rc}  ($(date)) ==="
if [ $rc -eq 0 ]; then
    $CONDA_RUN python scripts/r8b_summarize.py "$run_name" urm_r8b_f_hl_exp1 "OK"
else
    echo "FAILED — see ${log}"
    $CONDA_RUN python scripts/r8b_summarize.py "$run_name" urm_r8b_f_hl_exp1 "FAILED_rc${rc}"
fi
echo "=== results/r8b_summary.tsv ===" && cat results/r8b_summary.tsv
