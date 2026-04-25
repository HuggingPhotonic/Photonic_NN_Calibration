"""§2.5 base-model audit: verify Yan checkpoint reproduces published results.

4 sweeps to characterise the base model BEFORE any calibration claim:

  S1 ITER trajectory:  action=1, seed=10835, ckpt=99, iter ∈ {0,1,2,3,4}
                       — does our refinement loop match Yan's (paper iter sweep)?
  S2 CONVERGENCE:      action=1, seed=10835, iter=3, ckpts ∈ {49,79,99}
                       — has training plateaued at epoch 99?
  S3 SEED VARIANCE:    action=1, ckpt=99, iter=3, seeds ∈ [10835..10844]
                       — is FID=6.71 seed-typical or seed-lucky?
  S4 ACTIONS:          ckpt=99, seed=10835, iter=3, actions ∈ {1,5,10,15}
                       — does action=1 success transfer to other classes?

Outputs flat JSON: logs/pin_motion_pilot/audit_base_model_<stamp>.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "experiments/pin_motion_pilot"
for p in (str(ROOT), str(PILOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

# Locate Yan repo — chdir into it (Yan's modules use relative paths).
YAN = Path(os.environ.get("YAN_REPO", str(Path.home() / "PIN_code/pose_generate")))
if not YAN.exists():
    YAN = Path("/Users/fans/code/PIN_code/pose_generate")
assert YAN.exists(), f"YAN_REPO not found at {YAN}"

sys.path.insert(0, str(YAN))
os.chdir(YAN)
sys.modules.setdefault("cv2", types.ModuleType("cv2"))
if not torch.cuda.is_available():
    def _noop(self, *a, **kw): return self
    torch.Tensor.cuda = _noop
    torch.nn.Module.cuda = _noop

from train import OpticalConvNetwork  # noqa: E402
from train_classification import Network  # noqa: E402
from dataset_for_classification import Pose_one_action  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from metrics.kid import calculate_kid  # noqa: E402
from metrics.fid import calculate_fid  # noqa: E402
from metrics.diversity import calculate_diversity  # noqa: E402


def _torch_cov(X):
    D = X.shape[0]
    m = X.mean(dim=0, keepdim=True)
    X0 = X - m
    return (1.0 / (D - 1)) * X0.transpose(-1, -2) @ X0


def run_one(*, action_num: int, ckpt_epoch: int, seed: int, iter_: int,
            length: int = 200, frames: int = 8, device: str = "cpu"):
    """One Yan-style evaluation. Returns dict {fid, kid_mean, diversity, wall}."""
    t0 = time.time()
    model = OpticalConvNetwork(6)
    ckpt_path = YAN / f"logs/ckpt_action{action_num}/{ckpt_epoch}.pt"
    if not ckpt_path.exists():
        return {"error": f"missing ckpt: {ckpt_path}"}
    model.load_state_dict(torch.load(str(ckpt_path), map_location="cpu"))
    model.to(device); model.eval()

    torch.random.manual_seed(seed); np.random.seed(seed)

    if action_num < 10:
        seq_path = YAN / f"data/processed/a0{action_num}_s10_e01_skeleton3D.npy"
    else:
        seq_path = YAN / f"data/processed/a{action_num}_s10_e01_skeleton3D.npy"
    if not seq_path.exists():
        return {"error": f"missing data: {seq_path}"}
    seq_np = np.load(str(seq_path))
    reps = (length + frames) // seq_np.shape[0] + 1
    seq_np = np.repeat(seq_np, repeats=reps, axis=0)[: length + frames]
    noise = 0.1 * np.random.randn(*seq_np.shape)
    noise[: frames // 2] = 0
    noise[-frames // 2:] = 0
    seq = torch.from_numpy(seq_np + noise).to(device).double()

    with torch.no_grad():
        if iter_ > 0:
            for _ in range(iter_):
                index = np.arange(frames // 2, length + frames // 2)
                np.random.shuffle(index)
                for j in range(length):
                    i = int(index[j])
                    in1 = seq[i - frames // 2 : i].permute([1, 0, 2]).flatten(1)
                    in2 = seq[i + 1 : i + 1 + frames // 2].permute([1, 0, 2]).flatten(1)
                    inp = torch.cat([in1, in2], -1).unsqueeze(0).float()
                    out = model(inp)
                    seq[i] = out[0]

    generated = seq[frames // 2 : length + frames // 2].abs().double()

    # Test vectors
    test_vec = torch.stack([
        generated[j : j + 16].permute([1, 0, 2]).flatten(1)
        for j in range(generated.shape[0] - 16 + 1)
    ], 0)

    val_model = Network(20)
    val_model.load_state_dict(torch.load(str(YAN / "ckpt_classification/199.pt"),
                                          map_location="cpu"))
    val_model.to(device); val_model.eval()

    with torch.no_grad():
        out_vec = val_model.conv(test_vec)
        real_ds = Pose_one_action(action_num=action_num)
        real_loader = DataLoader(real_ds, batch_size=64)
        real_features = torch.cat([
            val_model.conv(d.double().to(device)) for d, _ in real_loader
        ], 0)
    real_features = real_features.repeat([10, 1])

    kid_mean, _ = calculate_kid(real_features.cpu(), out_vec.cpu())
    mu1 = out_vec.mean(0).cpu().numpy()
    mu2 = real_features.mean(0).cpu().numpy()
    sigma1 = _torch_cov(out_vec).cpu().numpy()
    sigma2 = _torch_cov(real_features).cpu().numpy()
    fid = float(calculate_fid((mu1, sigma1), (mu2, sigma2)))
    div = float(calculate_diversity(out_vec).item())

    return {
        "fid": fid,
        "kid_mean": float(kid_mean),
        "diversity": div,
        "n_generated": int(test_vec.shape[0]),
        "n_real": int(real_features.shape[0]),
        "wall_seconds": time.time() - t0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--quick", action="store_true",
                    help="reduced sweeps for fast smoke (~5 min)")
    args = ap.parse_args()

    stamp = time.strftime("%Y%m%d_%H%M%S")
    if args.out is None:
        args.out = str(ROOT / f"logs/pin_motion_pilot/audit_base_model_{stamp}.json")

    if args.quick:
        sweeps = {
            "S1_iter":    [dict(action_num=1, ckpt_epoch=99, seed=10835, iter_=i) for i in [0, 1, 3]],
            "S2_ckpt":    [dict(action_num=1, ckpt_epoch=e, seed=10835, iter_=3) for e in [49, 99]],
            "S3_seed":    [dict(action_num=1, ckpt_epoch=99, seed=s, iter_=3) for s in range(10835, 10838)],
            "S4_action":  [dict(action_num=a, ckpt_epoch=99, seed=10835, iter_=3) for a in [1, 5]],
        }
    else:
        sweeps = {
            "S1_iter":    [dict(action_num=1, ckpt_epoch=99, seed=10835, iter_=i) for i in [0, 1, 2, 3, 4]],
            "S2_ckpt":    [dict(action_num=1, ckpt_epoch=e, seed=10835, iter_=3) for e in [49, 79, 99]],
            "S3_seed":    [dict(action_num=1, ckpt_epoch=99, seed=s, iter_=3) for s in range(10835, 10845)],
            "S4_action":  [dict(action_num=a, ckpt_epoch=99, seed=10835, iter_=3) for a in [1, 5, 10, 15]],
        }

    out = {"stamp": stamp, "sweeps": {}}
    t_all = time.time()

    for name, configs in sweeps.items():
        print(f"\n[audit] === {name} ({len(configs)} configs) ===", flush=True)
        rows = []
        for cfg in configs:
            print(f"  running action={cfg['action_num']} ckpt={cfg['ckpt_epoch']} "
                  f"seed={cfg['seed']} iter={cfg['iter_']} ...", end=" ", flush=True)
            r = run_one(**cfg)
            row = {**cfg, **r}
            rows.append(row)
            if "error" in r:
                print(f"ERROR: {r['error']}", flush=True)
            else:
                print(f"FID={r['fid']:.3f} KID={r['kid_mean']:.4f} div={r['diversity']:.3f} "
                      f"({r['wall_seconds']:.0f}s)", flush=True)
        out["sweeps"][name] = rows

    out["wall_seconds"] = time.time() - t_all
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\n[audit] wrote {args.out}")
    print(f"[audit] total wall {out['wall_seconds']:.0f}s")


if __name__ == "__main__":
    raise SystemExit(main())
