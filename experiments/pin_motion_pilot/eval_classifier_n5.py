"""§11.12.1 N=5 paired Wilcoxon — task fidelity at ε=5 W=5 across 5 seeds.

For each (seed, ε=5, W=5) condition:
  1. Load npz dump (z_ref, mu_final, z_chain[-1] = z_drifted)
  2. Run refinement at each → 3 generated sequences (uncal, cal, oracle)
  3. Apply Yan classifier → per-window argmax
  4. Compute argmax_agreement(cal, oracle) and argmax_agreement(uncal, oracle)
  5. Also compute top-1 accuracies for descriptive disclosure (PREREG §11.12)

Aggregates across N=5 seeds with paired Wilcoxon (PREREG §11.12.1 PASS_T1':
p<0.05 AND mean(agreement_cal − agreement_uncal) ≥ 0.30).

Caches generated sequences per seed under
`experiments/figures/_cache/pose_seq_s<SEED>_eps5_W5.npz` to avoid re-running
refinement on subsequent invocations.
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
sys.modules.setdefault("cv2", types.ModuleType("cv2"))
if not torch.cuda.is_available():
    def _noop(self, *a, **kw): return self
    torch.Tensor.cuda = _noop
    torch.nn.Module.cuda = _noop

from src.tasks.generation.pin_motion_forward import (  # noqa: E402
    build_pin_motion_spec, load_yan_motion_model,
)
from stage1b_v2_full_metrics import run_refinement_and_eval  # noqa: E402
from train_classification import Network  # noqa: E402


def get_or_generate_sequences(*, dump_path: Path, cache_path: Path,
                               action: int, seed: int,
                               iter_: int = 3, length: int = 200, frames: int = 8,
                               model=None, spec=None) -> dict:
    if cache_path.exists():
        c = np.load(cache_path)
        return {"uncal": c["uncal"], "cal": c["cal"], "oracle": c["oracle"]}
    print(f"  refining seed={seed} (no cache; ~80s × 3 conditions)")
    if model is None:
        model = load_yan_motion_model(action_num=action, device="cpu")
        spec = build_pin_motion_spec(model)
    dump = np.load(dump_path)
    z_ref = torch.from_numpy(dump["z_ref"]).double()
    mu = torch.from_numpy(dump["mu_final"]).double()
    z_d = torch.from_numpy(dump["z_chain"][-1]).double()
    out = {}
    for label, z in [("uncal", z_ref), ("cal", mu), ("oracle", z_d)]:
        ev = run_refinement_and_eval(
            model, z, spec, action_num=action,
            iter_=iter_, length=length, frames=frames,
            seed=seed, device="cpu",
        )
        out[label] = ev["generated"]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, uncal=out["uncal"], cal=out["cal"], oracle=out["oracle"])
    return out


def classify_windows(val_model: torch.nn.Module, seq: np.ndarray) -> np.ndarray:
    """Returns per-window argmax classes; shape (n_windows,)."""
    s = torch.from_numpy(np.asarray(seq, dtype=np.float64)).abs()
    tv = torch.stack([
        s[j : j + 16].permute([1, 0, 2]).flatten(1)
        for j in range(s.shape[0] - 15)
    ], 0)
    with torch.no_grad():
        logits = val_model(tv)
    return logits.argmax(-1).cpu().numpy()


def per_window_agreement(a: np.ndarray, b: np.ndarray) -> float:
    return float((a == b).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+",
                    default=[10835, 10836, 10837, 10838, 10839])
    ap.add_argument("--action", type=int, default=1)
    ap.add_argument("--eps", type=int, default=5)
    ap.add_argument("--W", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    target = args.action - 1

    val_model = Network(20)
    val_model.load_state_dict(torch.load(str(YAN / "ckpt_classification/199.pt"),
                                          map_location="cpu"))
    val_model.eval()

    print(f"[task-N5] action={args.action} ε={args.eps} W={args.W} seeds={args.seeds}")
    model = None; spec = None
    rows = []
    for seed in args.seeds:
        # Locate dump
        if seed == 10835 and args.eps == 5 and args.W == 5:
            dump_path = ROOT / "logs/pin_motion_pilot/dump_v2_kalman_smoke_eps5_W15_omgain_20260425_031226/seed10835_eps5_W5.npz"
        else:
            dump_path = ROOT / f"logs/pin_motion_pilot/_nandi_dumps/s{seed}_e{args.eps}_W{args.W}/seed{seed}_eps{args.eps}_W{args.W}.npz"
        if not dump_path.exists():
            print(f"  WARN: dump not found: {dump_path}; skipping seed={seed}")
            continue

        cache_path = ROOT / f"experiments/figures/_cache/pose_seq_s{seed}_eps{args.eps}_W{args.W}.npz"

        seqs = get_or_generate_sequences(
            dump_path=dump_path, cache_path=cache_path,
            action=args.action, seed=seed,
            model=model, spec=spec,
        )
        if model is None and not cache_path.exists():
            # First non-cache load picked up the model; reuse next seeds
            # (no easy hook here; we allow each missing-cache seed to reload)
            pass

        # Classify
        preds_unc = classify_windows(val_model, seqs["uncal"])
        preds_cal = classify_windows(val_model, seqs["cal"])
        preds_orc = classify_windows(val_model, seqs["oracle"])

        # Top-1 (PREREG §11.12)
        top1_unc = float((preds_unc == target).mean())
        top1_cal = float((preds_cal == target).mean())
        top1_orc = float((preds_orc == target).mean())

        # Argmax agreement (PREREG §11.12.1)
        agr_cal_orc = per_window_agreement(preds_cal, preds_orc)
        agr_unc_orc = per_window_agreement(preds_unc, preds_orc)

        rows.append({
            "seed": seed,
            "eps": args.eps, "W": args.W, "action": args.action,
            "top1_uncal": top1_unc, "top1_cal": top1_cal, "top1_oracle": top1_orc,
            "agreement_cal_oracle": agr_cal_orc,
            "agreement_uncal_oracle": agr_unc_orc,
            "delta_agreement": agr_cal_orc - agr_unc_orc,
            "n_windows": int(len(preds_orc)),
        })
        print(f"  seed={seed}: top1[unc={top1_unc:.3f} cal={top1_cal:.3f} orc={top1_orc:.3f}]  "
              f"agr[cal-orc={agr_cal_orc:.3f} unc-orc={agr_unc_orc:.3f}  Δ={agr_cal_orc - agr_unc_orc:+.3f}]")

    if not rows:
        print("[task-N5] no rows; check dump paths")
        return

    # Paired Wilcoxon on agreement_cal − agreement_uncal
    deltas = np.array([r["delta_agreement"] for r in rows], dtype=np.float64)
    from scipy.stats import wilcoxon
    if len(deltas) >= 2 and np.any(deltas != 0):
        try:
            w, p_two = wilcoxon(deltas, alternative="greater")
        except Exception:
            w, p_two = None, None
    else:
        w, p_two = None, None

    summary = {
        "seeds": [r["seed"] for r in rows],
        "n": len(rows),
        "delta_mean": float(deltas.mean()),
        "delta_sd": float(deltas.std(ddof=1)) if len(deltas) > 1 else None,
        "delta_min": float(deltas.min()),
        "delta_max": float(deltas.max()),
        "wilcoxon_W": float(w) if w is not None else None,
        "wilcoxon_p_one_sided": float(p_two) if p_two is not None else None,
        "PASS_T1prime": (p_two is not None and p_two < 0.05 and deltas.mean() >= 0.30),
    }

    print(f"\n=== PREREG §11.12.1 paired Wilcoxon (N={len(rows)}) ===")
    print(f"Δ = agreement(cal,orc) − agreement(unc,orc)")
    print(f"mean Δ = {deltas.mean():+.3f}  SD={deltas.std(ddof=1):.3f}  range=[{deltas.min():+.3f},{deltas.max():+.3f}]")
    print(f"Wilcoxon one-sided p = {p_two}  W = {w}")
    print(f"PASS_T1' (p<0.05 AND mean Δ ≥ 0.30): {summary['PASS_T1prime']}")

    out_path = args.out or str(ROOT / f"logs/pin_motion_pilot/task_fidelity_n5_eps{args.eps}_W{args.W}_{time.strftime('%Y%m%d_%H%M%S')}.json")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps({"rows": rows, "summary": summary}, indent=2))
    print(f"\n[task-N5] wrote {out_path}")


if __name__ == "__main__":
    raise SystemExit(main())
