"""Print the exact parameter count for an arch config WITHOUT training.

Builds the model against the real dataset metadata (vocab/seq_len/puzzle_ids)
and prints `PARAM_COUNT <config> <n>`. Used by run_r8b_finish.sh to log the
exact param count at each run's startup (the redesigned R8b-f must land at the
expected ~202K — this makes the number explicit in the run log before training).

Usage: python scripts/print_params.py <config_name> [data_path]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("DISABLE_COMPILE", "1")

from omegaconf import OmegaConf

from pretrain import PretrainConfig, create_model
from puzzle_dataset import PuzzleDatasetMetadata

CFG = sys.argv[1]
DATA = sys.argv[2] if len(sys.argv) > 2 else "data/arc1concept-aug-1000-size-10"

arch = OmegaConf.to_container(OmegaConf.load(f"config/arch/{CFG}.yaml"), resolve=True)
meta = PuzzleDatasetMetadata(**json.load(open(os.path.join(DATA, "train", "dataset.json"))))

config = PretrainConfig(
    arch=arch, data_path=DATA, global_batch_size=512, epochs=1, eval_interval=1,
    lr=3e-4, lr_min_ratio=1.0, lr_warmup_steps=100, weight_decay=0.1,
    beta1=0.9, beta2=0.95, target_q_update_every=10,
    puzzle_emb_lr=1e-2, puzzle_emb_weight_decay=0.01, grad_clip_backbone=5.0,
)
model, _, _ = create_model(config, meta, rank=0, world_size=1)
n = sum(p.numel() for p in model.parameters())
print(f"PARAM_COUNT {CFG} {n}")
