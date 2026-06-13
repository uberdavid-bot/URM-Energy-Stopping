"""R8b smoke test (parametrized by config). 200 batches through the real train path.

Checks: (1) both fL and fH get nonzero grads, (2) loss decreases, (3) VRAM < 24GB,
(4) param count matches an expected value if given.

Usage:
  DISABLE_COMPILE=1 conda run -n urm python scripts/smoke_r8b.py <config_name> [expected_params]
e.g. scripts/smoke_r8b.py urm_r8b_c_hl_nsup1 270497
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("DISABLE_COMPILE", "1")

import torch
from omegaconf import OmegaConf

from pretrain import PretrainConfig, create_dataloader, init_train_state, train_batch

CFG = sys.argv[1]
EXPECTED_PARAMS = int(sys.argv[2]) if len(sys.argv) > 2 else None
NUM_BATCHES = 200

arch = OmegaConf.to_container(OmegaConf.load(f"config/arch/{CFG}.yaml"), resolve=True)

config = PretrainConfig(
    arch=arch,
    data_path="data/arc1concept-aug-1000-size-10",
    global_batch_size=512,
    epochs=31590,
    eval_interval=2106,
    lr=3e-4,
    lr_min_ratio=1.0,
    lr_warmup_steps=100,
    weight_decay=0.1,
    beta1=0.9,
    beta2=0.95,
    target_q_update_every=10,
    puzzle_emb_lr=1e-2,
    puzzle_emb_weight_decay=0.01,
    grad_clip_backbone=5.0,
)

torch.random.manual_seed(config.seed)
train_loader, train_metadata = create_dataloader(
    config, "train", test_set_mode=False, epochs_per_iter=config.eval_interval,
    global_batch_size=config.global_batch_size, rank=0, world_size=1,
)
train_state = init_train_state(config, train_metadata, rank=0, world_size=1)
model = train_state.model
model.train()

n_sup = model.n_sup
num_params = sum(p.numel() for p in model.parameters())
print(f"config: {CFG} | n_sup: {n_sup} | detach_carry: {model.detach_carry} | num_params: {num_params}")
if EXPECTED_PARAMS is not None:
    assert num_params == EXPECTED_PARAMS, f"param count {num_params} != expected {EXPECTED_PARAMS}"
    print(f"  param count matches expected {EXPECTED_PARAMS}")

# --- Check 1: grad norms on both modules after one supervision step ---
loader_iter = iter(train_loader)
_, batch, gbs = next(loader_iter)
batch_gpu = {k: v.cuda() for k, v in batch.items()}
carry, loss, _, _, _ = model(batch=batch_gpu, return_keys=[], carry=None)
loss.backward()

def grad_norm(params):
    sq = sum(p.grad.float().norm() ** 2 for p in params if p.grad is not None)
    return float(sq) ** 0.5

fl_gn = grad_norm(list(model.model.inner.layers.parameters()))
fh_gn = grad_norm(list(model.model.h_layers.parameters()))
print(f"fL grad norm: {fl_gn:.4f} | fH grad norm: {fh_gn:.4f}")
assert fl_gn > 0, "fL received no gradient"
assert fh_gn > 0, "fH received no gradient"
model.zero_grad(set_to_none=True)

# --- Checks 2-4: 200 batches through train_batch (the real R8b path) ---
torch.cuda.reset_peak_memory_stats()
losses = []
t0 = time.time()
n = 0
step_key = f"train/step_{n_sup}_exact_accuracy"
while n < NUM_BATCHES:
    try:
        _, batch, gbs = next(loader_iter)
    except StopIteration:
        loader_iter = iter(train_loader)
        continue
    metrics = train_batch(config, train_state, batch, gbs, rank=0, world_size=1)
    n += 1
    if metrics is not None:
        losses.append(metrics["train/reconstruction_loss"])
        if n % 20 == 0:
            elapsed = time.time() - t0
            print(f"batch {n}: recon_loss={losses[-1]:.4f}  "
                  f"{step_key.split('/')[-1]}={metrics.get(step_key, float('nan')):.4f}  "
                  f"{n / elapsed:.2f} it/s  "
                  f"VRAM peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

elapsed = time.time() - t0
first, last = sum(losses[:10]) / 10, sum(losses[-10:]) / 10
peak_gb = torch.cuda.max_memory_allocated() / 1e9
print(f"\nloss (mean first 10): {first:.4f} -> (mean last 10): {last:.4f}")
print(f"throughput: {NUM_BATCHES / elapsed:.2f} it/s ({elapsed:.1f}s total)")
print(f"VRAM peak: {peak_gb:.2f} GB")
assert last < first, "Loss did not decrease over 200 batches"
assert peak_gb < 24, f"VRAM peak {peak_gb:.2f} GB exceeds 24GB"
print("\nSMOKE TEST PASSED")
