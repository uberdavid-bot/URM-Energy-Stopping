"""R8c posterior-leak GUARD (pre-launch). NOT a new experiment.

During the R8c smoke test gram_kl climbed to ~74 in warmup. step_4_exact at the
noise floor is uninformative there: a posterior leak only becomes visible once the
backbone is competent enough to exploit it. This script trains R8c to ~10K
optimizer steps (off the noise floor, still cheap) and runs the
gram_posterior_eval_probe, reporting the gap between:
  - prior-only eval exact   (normal deterministic decode, no labels)
  - posterior-ON eval exact  (gram_posterior_eval_exact, labels fed)

DECISION RULE (pre-committed):
  - gap small (<= ~2-3pp): benign expressive posterior (R7c2/R7e pattern). GO.
  - gap large (labels materially boost eval): LEAK. NO-GO; flip
    gram_detach_posterior_recon=true and re-run before launch.

Run: DISABLE_COMPILE=1 conda run -n urm python scripts/probe_r8c_leak.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("DISABLE_COMPILE", "1")

import torch
from omegaconf import OmegaConf

from pretrain import PretrainConfig, create_dataloader, init_train_state, train_batch

TARGET_OPT_STEPS = 10000     # n_sup=4 -> 2500 batches
EVAL_BATCHES = 60            # subset of the test set is enough to size the gap
DATA = "data/arc1concept-aug-1000-size-10"

arch = OmegaConf.to_container(
    OmegaConf.load("config/arch/urm_r8c_gram_hl_h128.yaml"), resolve=True
)
# Enable the posterior-leak probe WITHOUT touching the committed config.
arch["gram_posterior_eval_probe"] = True
n_sup = arch["n_sup"]
target_batches = TARGET_OPT_STEPS // n_sup

config = PretrainConfig(
    arch=arch,
    data_path=DATA,
    global_batch_size=512,
    epochs=31590,           # full schedule; we stop early at target_batches
    eval_interval=2106,
    lr=3e-4,
    lr_min_ratio=1.0,       # constant LR -> early stop is representative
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

print(f"=== R8c leak probe: training {target_batches} batches "
      f"({TARGET_OPT_STEPS} opt steps, n_sup={n_sup}) ===")
print(f"num_params: {sum(p.numel() for p in model.parameters())}")

# ---------------------------------------------------------------- train
t0 = time.time()
loader_iter = iter(train_loader)
n = 0
last = None
while n < target_batches:
    try:
        _, batch, gbs = next(loader_iter)
    except StopIteration:
        loader_iter = iter(train_loader)
        continue
    metrics = train_batch(config, train_state, batch, gbs, rank=0, world_size=1)
    n += 1
    if metrics is not None:
        last = metrics
    if n % 250 == 0:
        el = time.time() - t0
        print(f"  batch {n}/{target_batches}: recon={last['train/reconstruction_loss']:.4f} "
              f"step4_exact={last['train/step_4_exact_accuracy']:.4f} "
              f"gram_kl={last.get('train/gram_kl', float('nan')):.3f} "
              f"{n/el:.2f} it/s")

print(f"train done in {(time.time()-t0)/60:.1f} min. "
      f"final train step4_exact={last['train/step_4_exact_accuracy']:.4f} "
      f"gram_kl={last.get('train/gram_kl', float('nan')):.3f}")

# ---------------------------------------------------------------- eval probe
print(f"\n=== posterior-leak probe on test set ({EVAL_BATCHES} batches) ===")
eval_loader, _ = create_dataloader(
    config, "test", test_set_mode=True, epochs_per_iter=1,
    global_batch_size=config.global_batch_size, rank=0, world_size=1,
)
model.eval()

agg = {"count": 0.0, "exact_accuracy": 0.0, "gram_posterior_eval_exact": 0.0,
       "gram_sigma_mean": 0.0}
b = 0
with torch.no_grad():
    for _set, batch, _gbs in eval_loader:
        batch = {k: v.cuda() for k, v in batch.items()}
        _, _, m, _, _ = model(batch=batch, return_keys=[])
        for k in agg:
            if k in m:
                agg[k] += float(m[k])
        b += 1
        if b >= EVAL_BATCHES:
            break

cnt = max(agg["count"], 1.0)
prior_exact = agg["exact_accuracy"] / cnt
post_exact = agg["gram_posterior_eval_exact"] / cnt
sigma = agg["gram_sigma_mean"] / cnt
gap = post_exact - prior_exact

print(f"\nvalid eval examples: {int(cnt)}")
print(f"prior-only eval exact   (deterministic, no labels): {prior_exact:.4%}")
print(f"posterior-ON eval exact (labels fed):               {post_exact:.4%}")
print(f"GAP (posterior-on - prior-only):                    {gap:+.4%}")
print(f"prior sigma_mean: {sigma:.4f}")

print("\n=== VERDICT ===")
if gap <= 0.03:
    print(f"GAP {gap:+.2%} <= 3pp -> BENIGN expressive posterior (R7c2/R7e pattern).")
    print("GO: clear the full 320K launch as-is; gram_detach_posterior_recon stays false.")
else:
    print(f"GAP {gap:+.2%} > 3pp -> LEAK: labels materially boost eval accuracy.")
    print("NO-GO: flip gram_detach_posterior_recon=true and re-run this probe.")
