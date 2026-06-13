"""Append a one-line result summary for an R8b run to results/r8b_summary.tsv.

Called by scripts/train_r8b_ablations.sh after each run finishes. Looks the run
up on wandb BY NAME (the train process syncs on exit), pulls the final eval
metrics, and appends a TSV row. Writes a header row if the file is new. On any
failure (run not found yet, no eval rows), writes a row with status=NO_METRICS
so a crash mid-series still leaves a partial record.

Usage: python scripts/r8b_summarize.py <run_name> <config_name> [status]
"""
import os
import sys
import time

TSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "r8b_summary.tsv")
HEADER = [
    "run_name", "config", "status", "num_params",
    "eval_exact", "step1", "step2", "step3", "step4",
    "pass@1", "pass@100", "pass@1000", "q_halt_acc", "train_exact",
]


def fmt(v):
    return f"{v:.4f}" if isinstance(v, (int, float)) else ("" if v is None else str(v))


def append_row(row: dict):
    os.makedirs(os.path.dirname(TSV), exist_ok=True)
    new = not os.path.exists(TSV)
    with open(TSV, "a") as f:
        if new:
            f.write("\t".join(HEADER) + "\n")
        f.write("\t".join(fmt(row.get(k)) for k in HEADER) + "\n")


def main():
    run_name = sys.argv[1]
    config = sys.argv[2]
    status = sys.argv[3] if len(sys.argv) > 3 else "OK"
    row = {"run_name": run_name, "config": config, "status": status}

    if status != "OK":
        append_row(row)
        return

    try:
        import wandb
        api = wandb.Api()
        run = None
        for _ in range(6):  # retry for sync lag
            runs = [r for r in api.runs("uberdavid-personal/arcagi",
                                        filters={"display_name": run_name})]
            runs = [r for r in runs if r.name == run_name]
            if runs:
                run = sorted(runs, key=lambda r: r.created_at)[-1]
                break
            time.sleep(20)
        if run is None:
            row["status"] = "RUN_NOT_FOUND"
            append_row(row)
            return

        s = dict(run.summary)
        row["num_params"] = s.get("num_params")
        for k in ("ARC/pass@1", "ARC/pass@100", "ARC/pass@1000"):
            pass
        row["pass@1"] = s.get("ARC/pass@1")
        row["pass@100"] = s.get("ARC/pass@100")
        row["pass@1000"] = s.get("ARC/pass@1000")

        # Eval per-step + headline live in history (all.* flattened keys), not summary.
        rows = list(run.scan_history(page_size=500))
        eval_rows = [r for r in rows if r.get("ARC/pass@1") is not None
                     or r.get("all.exact_accuracy") is not None]
        if eval_rows:
            last = eval_rows[-1]
            row["eval_exact"] = last.get("all.exact_accuracy")
            for i in range(1, 5):
                row[f"step{i}"] = last.get(f"all.step_{i}_exact_accuracy")
            row["q_halt_acc"] = last.get("all.q_halt_accuracy")
        # train exact from summary (last logged train metric)
        row["train_exact"] = s.get("train/exact_accuracy") or s.get("exact_accuracy")
        row["status"] = "OK"
    except Exception as e:  # never let summarization crash the series
        row["status"] = f"SUMMARY_ERR:{type(e).__name__}"
    append_row(row)


if __name__ == "__main__":
    main()
