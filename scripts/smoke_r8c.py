"""R8c smoke test: terminal GRAM on the H/L hierarchy through the real train path.

NON-NEGOTIABLE σ→0 GUARD (run FIRST): with eps forced to 0 (gram_eps_scale=0),
the GRAM decode MUST collapse bit-exactly to the deterministic R8a decode. If it
does not, eps is mis-wired — the script STOPS before the 200-batch run. This
guards against the posterior-leak class of bug that cost much of the R7 series.

Then 200 batches through train_batch (real TRM recipe) checking:
  1. Nonzero grad norms on fL, fH, AND the GRAM prior/posterior modules
  2. Loss decreases over 200 batches
  3. VRAM < 24GB
  4. Throughput

Run: DISABLE_COMPILE=1 conda run -n urm python scripts/smoke_r8c.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("DISABLE_COMPILE", "1")

import torch
from omegaconf import OmegaConf

from pretrain import PretrainConfig, create_dataloader, init_train_state, train_batch
from models.urm.urm_hl import HLModel

NUM_BATCHES = 200

arch = OmegaConf.to_container(
    OmegaConf.load("config/arch/urm_r8c_gram_hl_h128.yaml"), resolve=True
)

# ============================================================================
# σ→0 GUARD (run FIRST, standalone — bit-exact collapse to deterministic R8a)
# ============================================================================
print("=== σ→0 wiring guard ===")
guard_cfg = dict(arch)
guard_cfg.update(
    batch_size=8, seq_len=100, num_puzzle_identifiers=10, vocab_size=14,
    gram_eps_scale=0.0,
)
# strip non-HLModelConfig keys (arch carries name/loss/ema for the trainer)
for k in ("name", "loss", "ema", "ema_rate"):
    guard_cfg.pop(k, None)

torch.random.manual_seed(0)
gm = HLModel(guard_cfg).cuda().eval()
B = guard_cfg["batch_size"]
batch = {
    "inputs": torch.randint(0, 14, (B, 100), device="cuda"),
    "labels": torch.randint(0, 14, (B, 100), device="cuda"),
    "puzzle_identifiers": torch.zeros(B, dtype=torch.long, device="cuda"),
}
emb = gm.input_embeddings(batch)
with torch.no_grad():
    h, l = gm.initial_state(B)
    _, _, logits_det, _, _ = gm.forward_supervision_step(h, l, emb, deterministic=True)
    h, l = gm.initial_state(B)
    _, _, logits_eps0, _, kl_eval = gm.forward_supervision_step(h, l, emb)
collapse_ok = torch.equal(logits_det, logits_eps0)
print(f"eps_scale=0 decode == deterministic decode: {collapse_ok}")
print(f"eval KL (prior path, should be None): {kl_eval}")
if not collapse_ok:
    print("\nFAIL: eps is mis-wired — σ→0 did not collapse to deterministic R8a. STOP.")
    sys.exit(1)

# sanity: eps_scale=1 must actually perturb (eps does something)
gm.config.gram_eps_scale = 1.0
with torch.no_grad():
    h, l = gm.initial_state(B)
    _, _, logits_eps1, _, _ = gm.forward_supervision_step(h, l, emb)
print(f"eps_scale=1 decode differs from deterministic: {not torch.equal(logits_det, logits_eps1)}")
assert not torch.equal(logits_det, logits_eps1), "eps_scale=1 did not perturb the decode"
print("σ→0 guard PASSED\n")

# ============================================================================
# 200-batch real-train-path run
# ============================================================================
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

print(f"total_steps: {train_state.total_steps}")
print(f"num_params: {sum(p.numel() for p in model.parameters())}")

# --- Check 1: grad norms on fL, fH, AND GRAM after one supervision step ---
loader_iter = iter(train_loader)
_, batch, gbs = next(loader_iter)
batch_gpu = {k: v.cuda() for k, v in batch.items()}
carry, loss, _, _, _ = model(batch=batch_gpu, return_keys=[], carry=None)
loss.backward()


def grad_norm(params):
    sq = sum(p.grad.float().norm() ** 2 for p in params if p.grad is not None)
    return float(sq) ** 0.5


hl = model.model
fl_gn = grad_norm(list(hl.inner.layers.parameters()))
fh_gn = grad_norm(list(hl.h_layers.parameters()))
gram_gn = grad_norm(list(hl.gram_prior_mlp.parameters())
                    + list(hl.gram_posterior_mlp.parameters())
                    + list(hl.gram_up_proj.parameters()))
print(f"fL grad norm: {fl_gn:.4f} | fH grad norm: {fh_gn:.4f} | GRAM grad norm: {gram_gn:.4f}")
assert fl_gn > 0, "fL received no gradient"
assert fh_gn > 0, "fH received no gradient"
assert gram_gn > 0, "GRAM modules received no gradient"
model.zero_grad(set_to_none=True)

# --- Checks 2-4: 200 batches through train_batch ---
torch.cuda.reset_peak_memory_stats()
losses = []
t0 = time.time()
n = 0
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
        kl = metrics.get("train/gram_kl", float("nan"))
        print(f"batch {n}: recon_loss={losses[-1]:.4f}  "
              f"step4_exact={metrics['train/step_4_exact_accuracy']:.4f}  "
              f"gram_kl={kl:.4f}  "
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
