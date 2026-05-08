"""Stage 0b - parameterized forward parity.

Loads Yan's checkpoint, packs its MZI + NL parameters into a flat latent
`z_ref`, then runs the same iterative-refinement pipeline as Stage 0a but
with every `model(input)` call replaced by `pin_motion_flat_forward(model,
z_ref, input, spec)`.

Gate
----
Stage 0b passes when the Stage 0b FID is within +/- 5% of the Stage 0a
baseline FID for the same (action_num, iter, seed, length, frames, device).

This is a bit-parity-ish test: `functional_call(model, overrides)` with
overrides equal to the current parameters must reproduce `model(x)`.  Any
deviation flags a packing/unpacking bug in `pin_motion_forward.py`.

Usage
-----
    python experiments/pin_motion_pilot/stage0b_parity.py

Reads the Stage 0a baseline from
    logs/pin_motion_pilot/stage0a_action{action}_iter{iter}.json
and writes the parity report to
    logs/pin_motion_pilot/stage0b_action{action}_iter{iter}.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

WORKTREE = Path("/Users/fans/code/.claude/worktrees/clean-methodology")
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))

from src.tasks.generation.pin_motion_forward import (  # noqa: E402
    build_pin_motion_spec,
    load_yan_motion_model,
    pin_motion_flat_forward,
    pin_motion_pack,
)

YAN_REPO = Path("/Users/fans/code/PIN_code/pose_generate")


def _torch_cov(X: torch.Tensor) -> torch.Tensor:
    D = X.shape[0]
    m = X.mean(dim=0, keepdim=True)
    X0 = X - m
    return (1.0 / (D - 1)) * X0.transpose(-1, -2) @ X0


def run_stage0b(
    action_num: int = 1,
    iter_: int = 3,
    length: int = 200,
    frames: int = 8,
    seed: int = 10835,
    device: str = "cpu",
) -> dict:
    print(f"[stage0b] device={device}  torch={torch.__version__}")
    torch.manual_seed(seed)
    np.random.seed(seed)

    # ---- model + spec + z_ref
    model = load_yan_motion_model(action_num=action_num, device=device)
    spec = build_pin_motion_spec(model)
    print(f"[stage0b] spec: {spec}")
    z_ref = pin_motion_pack(model, spec)
    print(f"[stage0b] z_ref shape={tuple(z_ref.shape)} dtype={z_ref.dtype}")

    # These imports live in YAN_REPO and depend on load_yan_motion_model
    # having already set up sys.path + cv2 stub + .cuda() patch.
    from dataset_for_classification import Pose_one_action  # noqa: E402
    from metrics.diversity import calculate_diversity  # noqa: E402
    from metrics.fid import calculate_fid  # noqa: E402
    from metrics.kid import calculate_kid  # noqa: E402
    from train_classification import Network  # noqa: E402

    # ---- base sequence (same as stage0a)
    if action_num < 10:
        seq_path = YAN_REPO / f"data/processed/a0{action_num}_s10_e01_skeleton3D.npy"
    else:
        seq_path = YAN_REPO / f"data/processed/a{action_num}_s10_e01_skeleton3D.npy"
    seq_np = np.load(str(seq_path))
    reps = (length + frames) // seq_np.shape[0] + 1
    seq_np = np.repeat(seq_np, repeats=reps, axis=0)[: length + frames]

    noise = 0.1 * np.random.randn(*seq_np.shape)
    noise[: frames // 2] = 0
    noise[-(frames // 2):] = 0
    seq = torch.from_numpy(seq_np + noise).to(device).double()

    # ---- iterative refinement using pin_motion_flat_forward
    t_refine = time.time()
    if iter_ > 0:
        with torch.no_grad():
            for _ in range(iter_):
                index = np.arange(frames // 2, length + frames // 2)
                np.random.shuffle(index)
                for j in range(length):
                    i = int(index[j])
                    input1 = seq[i - frames // 2 : i].permute([1, 0, 2]).flatten(1)
                    input2 = seq[i + 1 : i + 1 + frames // 2].permute([1, 0, 2]).flatten(1)
                    inp = torch.cat([input1, input2], dim=-1).unsqueeze(0).float()
                    out = pin_motion_flat_forward(model, z_ref, inp, spec)
                    seq[i] = out[0]
    dt_refine = time.time() - t_refine

    generated = seq[frames // 2 : length + frames // 2].abs().double()

    test_vec = []
    for j in range(generated.shape[0] - 16 + 1):
        test_vec.append(generated[j : j + 16].permute([1, 0, 2]).flatten(1))
    test_vec = torch.stack(test_vec, 0)

    val_model = Network(20)
    val_model.load_state_dict(
        torch.load(str(YAN_REPO / "ckpt_classification/199.pt"), map_location="cpu")
    )
    val_model.to(device)
    val_model.eval()

    with torch.no_grad():
        out_vec = val_model.conv(test_vec)
        real_ds = Pose_one_action(action_num=action_num)
        real_loader = DataLoader(real_ds, batch_size=64)
        real_features = []
        for data, _ in real_loader:
            real_features.append(val_model.conv(data.double().to(device)))
        real_features = torch.cat(real_features, 0)

    real_features = real_features.repeat([10, 1])

    kid_mean, kid_std = calculate_kid(real_features.cpu(), out_vec.cpu())
    mu1 = out_vec.mean(0).cpu().numpy()
    mu2 = real_features.mean(0).cpu().numpy()
    sigma1 = _torch_cov(out_vec).cpu().numpy()
    sigma2 = _torch_cov(real_features).cpu().numpy()
    fid = float(calculate_fid((mu1, sigma1), (mu2, sigma2)))
    div = float(calculate_diversity(out_vec).item())

    return {
        "action_num": action_num,
        "iter": iter_,
        "length": length,
        "frames": frames,
        "seed": seed,
        "device": device,
        "spec_n_mzi": spec.n_mzi,
        "spec_n_nl": spec.n_nl,
        "spec_n_total": spec.n_total,
        "spec_n_params": len(spec.param_order),
        "fid": fid,
        "kid_mean": float(kid_mean),
        "kid_std": float(kid_std),
        "diversity": div,
        "refine_seconds": dt_refine,
        "n_generated_windows": int(out_vec.shape[0]),
        "n_real_windows": int(real_features.shape[0]),
    }


def _parity_gate(stage0b: dict, stage0a: dict, tol: float = 0.05) -> str:
    fid_b = stage0b["fid"]
    fid_a = stage0a["fid"]
    if fid_a <= 0:
        return f"FAIL (stage0a FID={fid_a} non-positive)"
    rel = abs(fid_b - fid_a) / fid_a
    if rel <= tol:
        return f"PASS (|FID_b - FID_a| / FID_a = {rel:.4f} <= {tol:.2f})"
    return f"FAIL (|FID_b - FID_a| / FID_a = {rel:.4f} > {tol:.2f})"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", type=int, default=1)
    ap.add_argument("--iter", type=int, default=3)
    ap.add_argument("--length", type=int, default=200)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--seed", type=int, default=10835)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--tol", type=float, default=0.05)
    args = ap.parse_args()

    log_dir = WORKTREE / "logs" / "pin_motion_pilot"
    stage0a_path = log_dir / f"stage0a_action{args.action}_iter{args.iter}.json"
    if not stage0a_path.exists():
        print(f"[stage0b] ERROR: Stage 0a baseline not found: {stage0a_path}")
        print(f"[stage0b] run `python experiments/pin_motion_pilot/stage0a_yan_smoke.py "
              f"--action {args.action} --iter {args.iter}` first.")
        return 2
    with open(stage0a_path) as fh:
        stage0a = json.load(fh)

    t0 = time.time()
    result = run_stage0b(
        action_num=args.action,
        iter_=args.iter,
        length=args.length,
        frames=args.frames,
        seed=args.seed,
        device=args.device,
    )
    result["wall_seconds"] = time.time() - t0
    result["stage0a_fid"] = stage0a["fid"]
    result["stage0a_kid_mean"] = stage0a["kid_mean"]
    result["parity_tol"] = args.tol
    result["gate"] = _parity_gate(result, stage0a, tol=args.tol)

    out_path = log_dir / f"stage0b_action{args.action}_iter{args.iter}.json"
    with open(out_path, "w") as fh:
        json.dump(result, fh, indent=2)

    print(
        f"[stage0b] action={result['action_num']} iter={result['iter']} "
        f"FID={result['fid']:.3f} (stage0a={result['stage0a_fid']:.3f}) "
        f"KID={result['kid_mean']:.6f} DIV={result['diversity']:.3f} "
        f"refine={result['refine_seconds']:.1f}s"
    )
    print(f"[stage0b] spec: n_mzi={result['spec_n_mzi']} n_nl={result['spec_n_nl']} "
          f"n_total={result['spec_n_total']} n_params={result['spec_n_params']}")
    print(f"[stage0b] gate: {result['gate']}")
    print(f"[stage0b] report written: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
