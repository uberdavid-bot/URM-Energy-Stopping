#!/bin/bash
# ==============================================================================
# R8b FINISH — the three runs that must complete before the R8b write-up.
# Sequential, overnight, nohup-safe. Each run -> own checkpoint dir + wandb run
# name + exact-param-count log at startup + one-line TSV append on completion
# (a crash mid-series still leaves a partial record). VRAM is freed between runs.
#
# WHY THESE THREE (see docs_hypotheses.md R8a/R8b):
#   1+2) R8b-f REDESIGNED — matched-param, matched-STEP, split-vs-no-split.
#        The original ~137K param-match to R4d was ARCHITECTURALLY IMPOSSIBLE:
#        the two attention stacks (fL+fH) at h=128 are ~131K params alone, so
#        MLP-halving (exp=1) lands at 202,385 — param-CLOSEST to R4e h=160 (211K),
#        not R4d. Trimming attention is forbidden (h<128 trips the cliff).
#        Redesign: run at Nsup=1 (NOT Nsup=4). R8b-c showed single-shot is a flat
#        plateau across Nsup, so Nsup=1 costs nothing on single-shot AND runs 80K
#        OPTIMIZER STEPS — directly comparable to R4e's native 80K, no step
#        confound. Isolates the SPLIT, not the deep-sup recipe. TWO SEEDS (~2h ea)
#        because the gap vs R4e is sub-2pp and R4e is single-seed.
#        Anchor: R4e h=160 (211K single-module, 23.72% single-shot, 80K steps).
#   3)   R8a SEED 2 — re-run urm_r8a_hl_h128 (Nsup=4, 320K opt steps, ~6.8h) at a
#        fresh seed so the R8a-vs-R8b-a headline has a 2-seed band on both sides.
#        R8a-original was seed=0; R8b-a used seeds 0,1 -> use seed=2 here.
#
# Param counts (also logged at each run's startup):
#   R8b-f-nsup1 = 202,385   (vs R4e h=160 = 210,890)
#   R8a-s2      = 270,497
#
# Runtime header: ~2h + ~2h (R8b-f x2 seeds, Nsup=1/80K steps)
#               + ~6.8h (R8a-s2, Nsup=4/320K steps)  ~= 11h total.
#
# Launch:  nohup bash scripts/run_r8b_finish.sh > logs/r8b_finish.log 2>&1 &
# ==============================================================================
set -u

CONDA_RUN="conda run -n urm --no-capture-output"
DATE=$(date +%y%m%d)
DATA=data/arc1concept-aug-1000-size-10
mkdir -p logs results checkpoints

# Shared optimizer settings — match R8a/R8b exactly (constant LR after warmup).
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

# run_experiment <run_name> <arch> <epochs> <eval_interval> <extra pretrain args...>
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

    # Guard against double-launch. Match the actual training entrypoint
    # ("...torchrun ... pretrain.py"), NOT a loose "torchrun.*pretrain" — the
    # latter false-positives on any concurrent monitoring command (e.g. a pgrep)
    # whose own args mention the pattern, which would skip every run.
    if pgrep -f "pretrain.py" > /dev/null; then
        echo "ERROR: pretrain.py already running. Skipping ${run_name}."
        $CONDA_RUN python scripts/r8b_summarize.py "$run_name" "$arch" "SKIPPED_BUSY" || true
        return 1
    fi
    wait_for_vram
    mkdir -p "$ckpt"

    # Log the EXACT param count at startup (gates the R8b-f control validity).
    echo "=== ${run_name}: counting params..."
    $CONDA_RUN python scripts/print_params.py "$arch" "$DATA" 2>/dev/null | grep PARAM_COUNT \
        || echo "  WARN: param count print failed (continuing; train logs num_params to wandb)"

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
echo "### R8b FINISH start: $(date)"
echo "### summary TSV: results/r8b_summary.tsv"
echo "###############################################################"

# ---- R8b-f REDESIGNED: H/L exp=1, Nsup=1, 80K steps, 2 SEEDS -----------------
# Nsup=1 -> 80K batches = 80K optimizer steps (matched to R4e). ~202K params.
run_experiment "R8b-f-hl-exp1-nsup1-s0-${DATE}" urm_r8b_f_hl_exp1_nsup1 31590 2106 "+seed=0"
run_experiment "R8b-f-hl-exp1-nsup1-s1-${DATE}" urm_r8b_f_hl_exp1_nsup1 31590 2106 "+seed=1"

# ---- R8a SEED 2: H/L Nsup=4, 320K opt steps, fresh seed ---------------------
# Same launch as R8a-original (epochs=31590 -> 80K batches x 4 sup steps = 320K
# optimizer steps), seed=2 (original was seed=0, R8b-a used 0,1).
run_experiment "R8a-hl-det-h128-s2-${DATE}" urm_r8a_hl_h128 31590 2106 "+seed=2"

echo ""
echo "###############################################################"
echo "### R8b FINISH complete: $(date)"
echo "### results/r8b_summary.tsv:"
cat results/r8b_summary.tsv 2>/dev/null || echo "(no summary written)"
echo "###############################################################"
