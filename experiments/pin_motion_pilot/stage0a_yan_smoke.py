"""Stage 0a — Yan 2025 reference smoke.

Runs the exact inference loop from PIN_code/pose_generate/generate.py (no
parameterization changes) to confirm we can reproduce the paper-reported
FID ~= 8.4 for action_num=1, iter=3 under the published seed=10835.

Gate: FID within +/- 10% of 8.4 (i.e. in [7.56, 9.24]).

This establishes the reference number against which Stage 0b (parameterized
forward with detune=0) must match within a tighter +/- 5% band.

Usage
-----
    python experiments/pin_motion_pilot/stage0a_yan_smoke.py

Writes a JSON report to
    logs/pin_motion_pilot/stage0a_action{action}_iter{iter}.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

YAN_REPO = Path("/Users/fans/code/PIN_code/pose_generate")
WORKTREE = Path("/Users/fans/code/.claude/worktrees/clean-methodology")


def _prepare_yan_path() -> None:
    if not YAN_REPO.exists():
        raise FileNotFoundError(f"Yan 2025 pose_generate repo not found at {YAN_REPO}")
    sys.path.insert(0, str(YAN_REPO))
    os.chdir(YAN_REPO)  # Yan's code uses relative paths like './data/processed'

    # Yan's train.py top-level does `import cv2` but OpticalConvNetwork does
    # not use cv2. Inject a minimal empty ModuleType so the import succeeds
    # without pulling in the heavy opencv-python dependency.
    import types

    for mod in ("cv2",):
        if mod not in sys.modules:
            m = types.ModuleType(mod)
            m.__file__ = f"<stub:{mod}>"
            sys.modules[mod] = m

    # Yan's conv_nl_opt.py has hardcoded `.cuda()` calls (lines 132-133) used
    # to create zero/one helper tensors during forward. On machines without
    # CUDA we make `.cuda()` a no-op (returns self) so tensors stay on CPU.
    # This does not change numerics — downstream ops are device-agnostic.
    if not torch.cuda.is_available():

        def _tensor_cuda_noop(self, *a, **kw):
            return self

        def _module_cuda_noop(self, *a, **kw):
            return self

        torch.Tensor.cuda = _tensor_cuda_noop  # type: ignore[assignment]
        torch.nn.Module.cuda = _module_cuda_noop  # type: ignore[assignment]


def _pick_device(requested: str | None) -> str:
    if requested is not None:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    # Yan's model uses complex128; MPS does not support complex ops reliably.
    return "cpu"


def _torch_cov(X: torch.Tensor) -> torch.Tensor:
    D = X.shape[0]
    m = X.mean(dim=0, keepdim=True)
    X0 = X - m
    return (1.0 / (D - 1)) * X0.transpose(-1, -2) @ X0


def run_stage0a(
    action_num: int = 1,
    iter_: int = 3,
    length: int = 200,
    frames: int = 8,
    seed: int = 10835,
    device: str | None = None,
) -> dict:
    _prepare_yan_path()

    from train import OpticalConvNetwork  # noqa: E402
    from dataset_for_classification import Pose_one_action  # noqa: E402
    from train_classification import Network  # noqa: E402
    from metrics.fid import calculate_fid  # noqa: E402
    from metrics.kid import calculate_kid  # noqa: E402
    from metrics.diversity import calculate_diversity  # noqa: E402

    dev = _pick_device(device)
    print(f"[stage0a] device={dev}  torch={torch.__version__}")

    torch.manual_seed(seed)
    np.random.seed(seed)
    if dev == "cuda":
        torch.cuda.manual_seed(seed)

    # ---- model + checkpoint
    model = OpticalConvNetwork(6)
    ckpt_path = YAN_REPO / f"logs/ckpt_action{action_num}/99.pt"
    model.load_state_dict(torch.load(str(ckpt_path), map_location="cpu"))
    model.to(dev)
    model.eval()

    # ---- base sequence (mirrors generate.py lines 59-71)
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
    seq = torch.from_numpy(seq_np + noise).to(dev).double()

    # ---- iterative refinement (lines 74-84)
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
                    out = model(inp)
                    seq[i] = out[0]
    dt_refine = time.time() - t_refine

    generated = seq[frames // 2 : length + frames // 2].abs().double()

    # ---- 16-frame windows (lines 90-95)
    test_vec = []
    for j in range(generated.shape[0] - 16 + 1):
        test_vec.append(generated[j : j + 16].permute([1, 0, 2]).flatten(1))
    test_vec = torch.stack(test_vec, 0)

    # ---- feature extractor
    val_model = Network(20)
    val_model.load_state_dict(
        torch.load(str(YAN_REPO / "ckpt_classification/199.pt"), map_location="cpu")
    )
    val_model.to(dev)
    val_model.eval()

    with torch.no_grad():
        out_vec = val_model.conv(test_vec)
        real_ds = Pose_one_action(action_num=action_num)
        real_loader = DataLoader(real_ds, batch_size=64)
        real_features = []
        for data, _ in real_loader:
            real_features.append(val_model.conv(data.double().to(dev)))
        real_features = torch.cat(real_features, 0)

    real_features = real_features.repeat([10, 1])  # match generate.py

    # ---- metrics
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
        "device": dev,
        "fid": fid,
        "kid_mean": float(kid_mean),
        "kid_std": float(kid_std),
        "diversity": div,
        "refine_seconds": dt_refine,
        "n_generated_windows": int(out_vec.shape[0]),
        "n_real_windows": int(real_features.shape[0]),
    }


def _gate(result: dict, paper_fid: float = 8.4, tol: float = 0.10) -> str:
    lo, hi = paper_fid * (1 - tol), paper_fid * (1 + tol)
    fid = result["fid"]
    if lo <= fid <= hi:
        return f"PASS (FID={fid:.3f} in [{lo:.2f}, {hi:.2f}])"
    return f"FAIL (FID={fid:.3f} outside [{lo:.2f}, {hi:.2f}], paper={paper_fid})"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", type=int, default=1)
    ap.add_argument("--iter", type=int, default=3)
    ap.add_argument("--length", type=int, default=200)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--seed", type=int, default=10835)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--paper-fid", type=float, default=8.4)
    ap.add_argument("--tol", type=float, default=0.10)
    args = ap.parse_args()

    t0 = time.time()
    result = run_stage0a(
        action_num=args.action,
        iter_=args.iter,
        length=args.length,
        frames=args.frames,
        seed=args.seed,
        device=args.device,
    )
    result["wall_seconds"] = time.time() - t0
    result["gate"] = _gate(result, paper_fid=args.paper_fid, tol=args.tol)

    out_dir = WORKTREE / "logs" / "pin_motion_pilot"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"stage0a_action{args.action}_iter{args.iter}.json"
    with open(out_path, "w") as fh:
        json.dump(result, fh, indent=2)

    print(
        f"[stage0a] action={result['action_num']} iter={result['iter']} "
        f"FID={result['fid']:.3f} KID={result['kid_mean']:.6f} "
        f"DIV={result['diversity']:.3f} refine={result['refine_seconds']:.1f}s"
    )
    print(f"[stage0a] gate: {result['gate']}")
    print(f"[stage0a] report written: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
