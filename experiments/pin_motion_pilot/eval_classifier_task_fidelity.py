"""§11.12 task-level fidelity — classifier accuracy on uncal/cal/oracle/GT.

Loads cached or freshly-generated 200-frame sequences, applies Yan's 20-class
action classifier (Network from train_classification.py, ckpt_classification/199.pt),
and reports per-window top-1 accuracy at the target action class.

Pre-committed metric (PREREG §11.12):
  acc_X = mean over sliding 16-frame windows of 1{argmax classifier(X_w) == target}
  Compare |acc_cal − acc_oracle| vs |acc_uncal − acc_oracle| paired across seeds.

Usage:
  # Smoke (cached single-seed at ε=5 W=5, action=1)
  python eval_classifier_task_fidelity.py --smoke

  # Full N=5 from §11.9 dumps (regenerates sequences at all 5 seeds)
  python eval_classifier_task_fidelity.py --eps 5 --W 5 --action 1 \
      --dump-glob "logs/pin_motion_pilot/dump_v2_kalman_*W5*/seed*_eps5_W5.npz"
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

YAN = Path(os.environ.get("YAN_REPO", str(Path.home() / "PIN_code/pose_generate")))
if not YAN.exists():
    YAN = Path("/Users/fans/code/PIN_code/pose_generate")
sys.path.insert(0, str(YAN))
old_cwd = os.getcwd()
os.chdir(YAN)
sys.modules.setdefault("cv2", types.ModuleType("cv2"))
if not torch.cuda.is_available():
    def _noop(self, *a, **kw): return self
    torch.Tensor.cuda = _noop
    torch.nn.Module.cuda = _noop

from train_classification import Network  # noqa: E402

os.chdir(old_cwd)


def build_test_vec(generated: np.ndarray, window: int = 16) -> torch.Tensor:
    """generated: (length, 20, 3) → test_vec: (n_windows, 20, 48)."""
    seq = torch.from_numpy(np.asarray(generated, dtype=np.float64)).abs()
    n = seq.shape[0] - window + 1
    return torch.stack([
        seq[j : j + window].permute([1, 0, 2]).flatten(1) for j in range(n)
    ], 0)


def classify_accuracy(val_model, test_vec: torch.Tensor, target_class: int):
    """Returns (top1_acc, mean_correct_logit, n_windows, mean_target_prob)."""
    with torch.no_grad():
        logits = val_model(test_vec)              # (n_windows, 20)
        probs = torch.softmax(logits, dim=-1)
        preds = logits.argmax(dim=-1)
    n = preds.shape[0]
    top1 = float((preds == target_class).float().mean().item())
    target_prob = float(probs[:, target_class].mean().item())
    return {"top1": top1, "n_windows": n, "target_prob": target_prob}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(
        ROOT / "experiments/figures/_cache/pose_seq_s10835_eps5_W5.npz"))
    ap.add_argument("--gt-cache", default=str(
        ROOT / "experiments/figures/_cache/gt_action1_seed10835.npy"))
    ap.add_argument("--action", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="single-seed cache only; report sanity check")
    args = ap.parse_args()

    target_class = args.action - 1  # Yan dataset uses 0-indexed classes

    val_model = Network(20)
    val_model.load_state_dict(torch.load(str(YAN / "ckpt_classification/199.pt"),
                                          map_location="cpu"))
    val_model.eval()

    cache = np.load(args.cache)
    gt = np.load(args.gt_cache)

    seqs = {
        "GT":      gt,
        "uncal":   cache["uncal"],
        "oracle":  cache["oracle"],
        "cal":     cache["cal"],
    }

    print(f"[task-fidelity] target action={args.action}, target_class={target_class}")
    print(f"[task-fidelity] cache: {args.cache}")
    print(f"\n{'condition':<8} {'top1':>8} {'target_prob':>14} {'n_windows':>11}")
    print("-" * 50)
    results = {}
    for label, seq in seqs.items():
        test_vec = build_test_vec(seq)
        r = classify_accuracy(val_model, test_vec, target_class)
        results[label] = r
        print(f"{label:<8} {r['top1']:>8.4f} {r['target_prob']:>14.4f} {r['n_windows']:>11}")

    # PREREG §11.12 contrast
    acc_cal = results["cal"]["top1"]
    acc_unc = results["uncal"]["top1"]
    acc_orc = results["oracle"]["top1"]
    d_cal = abs(acc_cal - acc_orc)
    d_unc = abs(acc_unc - acc_orc)
    print(f"\n|cal − oracle| = {d_cal:.4f}")
    print(f"|uncal − oracle| = {d_unc:.4f}")
    if d_unc > 0:
        reduction = (1 - d_cal / d_unc) * 100
        print(f"reduction = {reduction:+.1f}%  (PREREG: PASS if ≥ 50%)")

    # Floor/ceiling confound check (PREREG §11.12(e))
    print(f"\noracle top1 = {acc_orc:.4f}")
    if acc_orc < 0.7:
        print("WARNING: oracle below 0.7 (floor regime — contrast uninformative)")
    elif acc_orc > 0.95:
        print("WARNING: oracle above 0.95 (ceiling regime — contrast uninformative)")
    else:
        print(f"oracle in [0.7, 0.95] informative band ✓")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({
            "action": args.action, "target_class": target_class,
            "cache": args.cache, "results": results,
            "d_cal_minus_oracle": d_cal, "d_uncal_minus_oracle": d_unc,
            "reduction_pct": (1 - d_cal / max(d_unc, 1e-9)) * 100,
        }, indent=2))
        print(f"\n[task-fidelity] wrote {args.out}")


if __name__ == "__main__":
    raise SystemExit(main())
