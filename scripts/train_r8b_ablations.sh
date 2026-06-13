#!/bin/bash
# ==============================================================================
# R8b ablation series — controls isolating WHY R8a's H/L hierarchy won.
# Sequential, overnight, nohup-safe. Each run -> own checkpoint dir + wandb run
# name + one-line summary appended to results/r8b_summary.tsv on completion
# (a crash mid-series still leaves a partial record).
#
# Pre-committed hypotheses + decision rules: docs_hypotheses.md "R8b series".
# R8c (GRAM on the hierarchy) is OUT OF SCOPE here.
#
# ORDER (invalidate-first — headline-defending controls run before enrichers):
#   R8b-a  single h=192, 320K opt steps   2 seeds   ~12.2h each  (~24.4h)
#   R8b-b  single h=128, 320K opt steps             ~8.3h
#   R8b-c  H/L Nsup=1   (mechanism-off)             ~1.7h
#   R8b-d  H/L Nsup=2   (sweep midpoint)            ~3.4h
#   R8b-e  H/L Nsup=4 undetached (TRM ablation)     ~6.3h   (VRAM watch; 256 fallback)
#   R8b-f  H/L Nsup=4 exp=1 (param control)         ~6.5h
#   ----------------------------------------------------------------------------
#   ROUGH TOTAL: ~50h (~2.1 days) at ~3-11 it/s (3.27 it/s ref from R8a).
# Param counts (logged at each run's startup too):
#   a=300,674  b=136,978  c/d/e=270,497  f=202,385  (R8a=270,497, R4d=136,978, R4e=210,890)
#
# Launch:  nohup bash scripts/train_r8b_ablations.sh > logs/r8b_series.log 2>&1 &
# ==============================================================================
set -u

CONDA_RUN="conda run -n urm --no-capture-output"
DATE=$(date +%y%m%d)
DATA=data/arc1concept-aug-1000-size-10
mkdir -p logs results checkpoints

# Shared optimizer settings (match R8a exactly; constant LR after 100-step warmup
# so the 320K runs aren't penalized by a schedule tuned for 80K).
COMMON_OPT="lr=3e-4 lr_min_ratio=1.0 lr_warmup_steps=100 beta1=0.9 beta2=0.95 \
weight_decay=0.1 puzzle_emb_lr=1e-2 puzzle_emb_weight_decay=0.01 \
target_q_update_every=10 grad_clip_backbone=5.0"

wait_for_vram() {
    # Block until the GPU is essentially free, so the next run starts clean.
    for _ in $(seq 1 60); do
        local used
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
        if [ "$used" -lt 2000 ]; then return 0; fi
        echo "  [vram] ${used}MB still allocated, waiting..."
        sleep 10
    done
    echo "  [vram] WARNING: GPU did not free below 2000MB after 10min; continuing anyway."
}

# run_experiment <run_name> <arch> <epochs> <eval_interval> [extra pretrain args...]
run_experiment() {
    local run_name=$1; shift
    local arch=$1; shift
    local epochs=$1; shift
    local eval_interval=$1; shift
    local extra="$*"
    local ckpt="checkpoints/${run_name}"
    local log="logs/${run_name}.log"

    echo ""
    echo "=============================================================="
    echo "=== ${run_name}  (arch=${arch}, epochs=${epochs}, eval_interval=${eval_interval})"
    echo "=== extra: ${extra}"
    echo "=== start: $(date)"
    echo "=============================================================="

    if pgrep -f "torchrun.*pretrain" > /dev/null; then
        echo "ERROR: pretrain.py already running. Skipping ${run_name}."
        $CONDA_RUN python scripts/r8b_summarize.py "$run_name" "$arch" "SKIPPED_BUSY" || true
        return 1
    fi
    wait_for_vram
    mkdir -p "$ckpt"

    DISABLE_COMPILE=1 $CONDA_RUN torchrun --nproc-per-node 1 pretrain.py \
        arch=$arch \
        data_path=$DATA \
        epochs=$epochs \
        eval_interval=$eval_interval \
        global_batch_size=512 \
        $COMMON_OPT \
        $extra \
        +ema=True \
        +run_name=$run_name \
        +checkpoint_path=$ckpt \
        > "$log" 2>&1
    local rc=$?

    echo "=== ${run_name} exit code: ${rc}  ($(date))"
    if [ $rc -eq 0 ]; then
        $CONDA_RUN python scripts/r8b_summarize.py "$run_name" "$arch" "OK" || true
    else
        echo "=== ${run_name} FAILED (see ${log})"
        $CONDA_RUN python scripts/r8b_summarize.py "$run_name" "$arch" "FAILED_rc${rc}" || true
    fi
    wait_for_vram
    return $rc
}

echo "###############################################################"
echo "### R8b ablation series start: $(date)"
echo "### summary TSV: results/r8b_summary.tsv"
echo "###############################################################"

# ---- R8b-a: single h=192, 320K opt steps, 2 SEEDS (headline-defending) -------
run_experiment "R8b-a-h192-320k-s0-${DATE}" urm_r8b_a_single_h192_320k 126360 8424 "+seed=0"
run_experiment "R8b-a-h192-320k-s1-${DATE}" urm_r8b_a_single_h192_320k 126360 8424 "+seed=1"

# ---- R8b-b: single h=128, 320K opt steps -------------------------------------
run_experiment "R8b-b-h128-320k-${DATE}" urm_r8b_b_single_h128_320k 126360 8424 "+seed=0"

# ---- R8b-c: H/L Nsup=1 (mechanism-off, cheapest, key diagnostic) -------------
run_experiment "R8b-c-hl-nsup1-${DATE}" urm_r8b_c_hl_nsup1 31590 2106 "+seed=0"

# ---- R8b-d: H/L Nsup=2 (sweep midpoint) --------------------------------------
run_experiment "R8b-d-hl-nsup2-${DATE}" urm_r8b_d_hl_nsup2 31590 2106 "+seed=0"

# ---- R8b-e: H/L Nsup=4 undetached carry (VRAM watch; 256 fallback on OOM) -----
run_experiment "R8b-e-hl-undetached-${DATE}" urm_r8b_e_hl_undetached 31590 2106 "+seed=0"
if [ $? -ne 0 ]; then
    echo "=== R8b-e failed at batch 512 (likely OOM on the 32-eval graph). Retrying at batch 256."
    echo "=== NOTE: batch 256 is a documented confound vs the batch-512 runs."
    run_name="R8b-e-hl-undetached-bs256-${DATE}"
    ckpt="checkpoints/${run_name}"; mkdir -p "$ckpt"
    wait_for_vram
    DISABLE_COMPILE=1 $CONDA_RUN torchrun --nproc-per-node 1 pretrain.py \
        arch=urm_r8b_e_hl_undetached data_path=$DATA \
        epochs=31590 eval_interval=2106 global_batch_size=256 \
        $COMMON_OPT +seed=0 +ema=True +run_name=$run_name +checkpoint_path=$ckpt \
        > "logs/${run_name}.log" 2>&1
    rc=$?
    [ $rc -eq 0 ] && $CONDA_RUN python scripts/r8b_summarize.py "$run_name" urm_r8b_e_hl_undetached "OK_bs256" \
                  || $CONDA_RUN python scripts/r8b_summarize.py "$run_name" urm_r8b_e_hl_undetached "FAILED_bs256_rc${rc}"
    wait_for_vram
fi

# ---- R8b-f: H/L Nsup=4, expansion=1 (param control, ~202K) -------------------
run_experiment "R8b-f-hl-exp1-${DATE}" urm_r8b_f_hl_exp1 31590 2106 "+seed=0"

echo ""
echo "###############################################################"
echo "### R8b ablation series complete: $(date)"
echo "### results/r8b_summary.tsv:"
cat results/r8b_summary.tsv 2>/dev/null || echo "(no summary written)"
echo "###############################################################"
echo "### Appendix R8b-g (half-width h=92) NOT run by default — see"
echo "### docs_hypotheses.md R8b appendix. To run, uncomment below."
echo "###############################################################"
# run_experiment "R8b-g-hl-halfwidth-h92-${DATE}" urm_r8b_g_hl_halfwidth_APPENDIX 31590 2106 "+seed=0"
