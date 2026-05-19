"""Reconstruction-task deployment runner (§2.3 generality test).

Thin wrapper around :mod:`experiments.task_recovery_pilot.run` that reuses
the full drift / prior / probe / VI / controller / safety-floor machinery
bit-exact, but swaps the task metric from classification accuracy to
pixel-reconstruction RMSE/PSNR/SSIM.

Why a shim, not a fork: run.py is 1500 lines and its calibration stack
(drift sampling, Kalman predict, VI, probe selection, rollback, task-
basis-aware shrinkage) is metric-independent. Re-implementing that stack
for reconstruction would duplicate ~1200 lines of battle-tested code. The
shim keeps exactly ONE calibration implementation to audit.

Adaptations:
  1. Registry is extended with HybridClementsReconstructor and
     HybridReckReconstructor.
  2. ``run.evaluate_accuracy`` is monkey-patched to a polymorphic adapter:
     for a Classifier, it returns accuracy ∈ [0,1] as before; for a
     Reconstructor, it returns ``−RMSE`` (higher = better, so gain_search
     and safety_floor behave identically).
  3. ``run._compute_task_basis`` is monkey-patched to use MSE-pixel
     gradient when the model is a Reconstructor.
  4. After run.main() finishes, each seed JSON is post-processed: the
     ``acc_*`` keys (which hold −RMSE for reconstruction) are renamed to
     ``neg_rmse_*`` AND fresh ``rmse_*``, ``psnr_*``, ``ssim_*`` keys are
     computed from the stored z-vectors. Analysis scripts consume these
     proper names.

Invocation mirrors run.py:
    python -u experiments/task_recovery_pilot/run_recon.py \
        --config experiments/task_recovery_pilot/config_*_recon.yaml \
        --n-windows 50 --gain-grid 1.0 --controller gain_search \
        --output-suffix w50 --seed-start 0 --seed-end 0
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F
import yaml

# Import run.py AS A MODULE so we can monkey-patch its globals. Must happen
# BEFORE run.main() is dispatched.
from experiments.task_recovery_pilot import run
from src.tasks.mnist_reconstruction import (
    HybridClementsReconstructor,
    HybridReckReconstructor,
    evaluate_reconstruction,
    reconstruction_metrics,
)


# -----------------------------------------------------------------------
# Registry extension — tell run.py about the Reconstructor architectures.
# -----------------------------------------------------------------------

run._TOPOLOGY_REGISTRY.update(
    {
        "HybridClementsReconstructor": {
            "mesh_builder": run.build_clements_mesh,
            "unitary_fn": run.clements_unitary,
            "calibrator_cls": run.ClementsCalibrator,
            "classifier_cls": HybridClementsReconstructor,
        },
        "HybridReckReconstructor": {
            "mesh_builder": run.build_reck_mesh,
            "unitary_fn": run.reck_unitary,
            "calibrator_cls": run.ReckCalibrator,
            "classifier_cls": HybridReckReconstructor,
        },
    }
)


# -----------------------------------------------------------------------
# Metric-adapter monkey-patches.
# -----------------------------------------------------------------------

# Keep the originals so the dispatcher can fall through for Classifier models.
_orig_evaluate_accuracy = run.evaluate_accuracy
_orig_compute_task_basis = run._compute_task_basis


def _is_reconstructor(model: torch.nn.Module) -> bool:
    return isinstance(
        model, (HybridClementsReconstructor, HybridReckReconstructor)
    )


def _neg_rmse_scalar(
    model: torch.nn.Module,
    data,
    params: torch.Tensor,
    *,
    batch_size: int = 256,
) -> float:
    """−RMSE as a scalar float. Higher is better, matches accuracy semantics.

    Preserves gain_search / safety_floor / rollback behavior without any
    change to run.py: they all compare floats where higher = better.
    """
    out = evaluate_reconstruction(model, data, params=params, batch_size=batch_size)
    return -float(out["rmse"])


def _dispatch_evaluate_accuracy(
    model: torch.nn.Module,
    data,
    params: torch.Tensor,
    *,
    batch_size: int = 256,
) -> float:
    if _is_reconstructor(model):
        return _neg_rmse_scalar(model, data, params, batch_size=batch_size)
    return _orig_evaluate_accuracy(model, data, params, batch_size=batch_size)


def _task_basis_mse(
    model: torch.nn.Module,
    val_data,
    z_lin: torch.Tensor,
    *,
    n_samples: int,
    tau: float,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """MSE-gradient task basis — reconstruction analogue of run._compute_task_basis.

    G_T = (1/N) Σ_i ∇_z ‖f(x_i;z) − x_i‖²_2 · ∇_z⊤ — top eigenvectors by
    cumulative energy ≥ τ. Matches classifier variant's τ-selection logic.
    """
    xs = val_data.x[:n_samples]
    n_params = int(z_lin.numel())
    G = torch.zeros(n_params, n_params, dtype=torch.float64)
    for j in range(xs.size(0)):
        z = z_lin.detach().clone().to(torch.float32).requires_grad_(True)
        x_hat = model(xs[j : j + 1], params=z)
        tgt = xs[j : j + 1]
        if tgt.dim() != 4:
            tgt = tgt.view(1, 1, model.out_size, model.out_size)
        loss = F.mse_loss(x_hat, tgt)
        (g,) = torch.autograd.grad(loss, z)
        g64 = g.detach().to(torch.float64).view(-1, 1)
        G += g64 @ g64.T
    G = G / max(int(xs.size(0)), 1)
    eigvals, eigvecs = torch.linalg.eigh(G)
    order = torch.argsort(eigvals, descending=True)
    eigvals_desc = eigvals[order].clamp_min(0.0)
    eigvecs_desc = eigvecs[:, order]
    total = float(eigvals_desc.sum().item())
    if total <= 0.0:
        k = 1
    else:
        cum = torch.cumsum(eigvals_desc, dim=0) / total
        k = int((cum < tau).sum().item()) + 1
    k = max(k, 1)
    P_T = eigvecs_desc[:, :k].contiguous()
    info = {
        "k_task": int(k),
        "eig_top": eigvals_desc[: min(k, 8)].to(torch.float32).tolist(),
        "total_energy": total,
    }
    return P_T, info


def _dispatch_compute_task_basis(
    model: torch.nn.Module,
    val_data,
    z_lin: torch.Tensor,
    *,
    n_samples: int,
    tau: float,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if _is_reconstructor(model):
        return _task_basis_mse(
            model, val_data, z_lin, n_samples=n_samples, tau=tau
        )
    return _orig_compute_task_basis(
        model, val_data, z_lin, n_samples=n_samples, tau=tau
    )


run.evaluate_accuracy = _dispatch_evaluate_accuracy
run._compute_task_basis = _dispatch_compute_task_basis

# Patch at the SOURCE module too. `gain_search` and other helpers in
# `mnist_classification` resolve `evaluate_accuracy` via module-level
# globals at call time — rebinding only `run.evaluate_accuracy` would
# miss those call sites and we'd silently run classifier logic on
# Reconstructor models. Belt-and-braces.
from src.tasks import mnist_classification as _mc  # noqa: E402

_orig_mc_evaluate_accuracy = _mc.evaluate_accuracy
_mc.evaluate_accuracy = _dispatch_evaluate_accuracy


# -----------------------------------------------------------------------
# Post-processing: rewrite seed JSONs to expose reconstruction metrics.
# -----------------------------------------------------------------------


def _load_recon_model_from_ckpt(
    ckpt_path: Path,
) -> tuple[torch.nn.Module, str, int]:
    """Recreate the Reconstructor from its checkpoint for post-processing."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = ckpt["architecture"]
    n_modes = int(ckpt["mesh_n_modes"])
    image_size = int(ckpt.get("image_size", 28))
    if arch == "HybridClementsReconstructor":
        mesh = run.build_clements_mesh(n_modes)
        model: torch.nn.Module = HybridClementsReconstructor(
            mesh, image_size=image_size
        )
    elif arch == "HybridReckReconstructor":
        mesh = run.build_reck_mesh(n_modes)
        model = HybridReckReconstructor(mesh, image_size=image_size)
    else:
        raise ValueError(f"not a reconstructor checkpoint: arch={arch}")
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, arch, image_size


def _postprocess_seed_json(
    json_path: Path,
    *,
    model: torch.nn.Module,
    test_data,
    val_data,
) -> None:
    """In-place rewrite: add rmse_/psnr_/ssim_ keys, rename acc_ → neg_rmse_.

    Reads `seed_NNN.json`, which run.py wrote as a list of per-window
    records. For each record, reconstruct the three phase vectors
    (z_ref, z_uncal, z_cal) and recompute reconstruction metrics on
    the test split; do the same for val-split cal/uncal.

    Non-destructive: preserves original ``acc_*`` values under new keys
    ``neg_rmse_*`` so the exact −RMSE optimum picked by gain_search is
    still auditable.
    """
    if not json_path.exists():
        return
    try:
        records = json.loads(json_path.read_text())
    except Exception as e:
        print(f"[post] skip {json_path.name}: {e}", file=sys.stderr)
        return
    if not isinstance(records, list):
        return
    updated: list[dict[str, Any]] = []
    with torch.no_grad():
        for rec in records:
            r = dict(rec)
            # Rename acc_* (which hold -RMSE) to neg_rmse_* for audit.
            for old_k in ("acc_oracle", "acc_uncal", "acc_cal"):
                if old_k in r:
                    r["neg_rmse_" + old_k[len("acc_") :]] = r.pop(old_k)
            for old_k in ("val_acc_uncal", "val_acc_cal"):
                if old_k in r:
                    r["val_neg_rmse_" + old_k[len("val_acc_") :]] = r.pop(old_k)
            # Recompute proper reconstruction metrics.
            z_ref = torch.tensor(r["z_ref"], dtype=torch.float32)
            z_uncal = torch.tensor(r["z_uncal"], dtype=torch.float32)
            if "z_cal" not in r:
                # Old-schema JSONs predate the z_cal emission; cannot
                # recompute test-set cal metrics from those.
                continue
            z_cal = torch.tensor(r["z_cal"], dtype=torch.float32)

            for tag, z in (("oracle", z_ref), ("uncal", z_uncal), ("cal", z_cal)):
                m = evaluate_reconstruction(model, test_data, params=z)
                r[f"rmse_{tag}"] = float(m["rmse"])
                r[f"psnr_{tag}"] = float(m["psnr"])
                r[f"ssim_{tag}"] = float(m["ssim"])
            for tag, z in (("uncal", z_uncal), ("cal", z_cal)):
                m = evaluate_reconstruction(model, val_data, params=z)
                r[f"val_rmse_{tag}"] = float(m["rmse"])
                r[f"val_psnr_{tag}"] = float(m["psnr"])
                r[f"val_ssim_{tag}"] = float(m["ssim"])
            # Convenience: recovery on RMSE scale (oracle is min, uncal is max).
            gap = float(r["rmse_uncal"]) - float(r["rmse_oracle"])
            r["rmse_recovery_ratio"] = (
                float("nan")
                if gap < 1.0e-4
                else (float(r["rmse_uncal"]) - float(r["rmse_cal"])) / gap
            )
            updated.append(r)
    # Atomic write: tmp + os.replace prevents a SIGKILL mid-write from
    # leaving a truncated JSON on disk. The combination of (a) atomic
    # write here and (b) the seed-scoped iteration in main() — see the
    # race-safety note above the call site — together guarantee that
    # post-process never corrupts a sibling task's seed file.
    tmp_path = json_path.with_suffix(json_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(updated, indent=2))
    os.replace(tmp_path, json_path)
    print(f"[post] rewrote {json_path} (+rmse_/psnr_/ssim_)")


def _find_output_jsons(run_args_out_dir: Path) -> list[Path]:
    """Return all `seed_*.json` files in a directory, sorted.

    NOTE: This is **race-unsafe** when multiple SLURM array tasks share
    the same output directory: a task's post-process pass that iterates
    every sibling can read another task's still-incrementally-written
    seed file and overwrite the producer's later windows. Use
    :func:`_resolve_self_seeds` + per-seed iteration in production
    code. This helper is kept only for ad-hoc rewriting scripts run
    outside the SLURM array context.
    """
    return sorted(run_args_out_dir.glob("seed_*.json"))


def _resolve_self_seeds(argv: list[str], cfg: dict) -> list[int]:
    """Return the inclusive seed range this invocation will write.

    Mirrors the resolution order in :mod:`experiments.task_recovery_pilot.run`:
    CLI flags ``--seed-start`` / ``--seed-end`` override the config's
    ``seeds.start`` / ``seeds.end``; both ends are inclusive.

    Restricting post-processing to this range guarantees that the
    post-process pass touches only files this task wrote, eliminating
    the cross-task write race described in
    :func:`_find_output_jsons`.
    """

    def _flag(name: str) -> Optional[str]:
        if name in argv:
            return argv[argv.index(name) + 1]
        return None

    seeds_cfg = cfg.get("seeds", {})
    s_arg = _flag("--seed-start")
    e_arg = _flag("--seed-end")
    start = int(s_arg) if s_arg is not None else int(seeds_cfg["start"])
    end = int(e_arg) if e_arg is not None else int(seeds_cfg["end"])
    return list(range(start, end + 1))


def _infer_out_dir_from_cfg_and_args(cfg_path: Path, argv: list[str]) -> Path | None:
    """Best-effort: replicate run.py's out_dir derivation to locate the JSONs."""
    # This mirrors the logic in run.py between cfg load and out_dir.mkdir.
    # Kept brittle-but-simple; if run.py's derivation changes, update here.
    cfg = yaml.safe_load(cfg_path.read_text())
    base = Path(cfg["output_dir"])
    # Parse only the suffix-adjacent flags.
    def _flag(name: str, default: str | None = None) -> str | None:
        if name in argv:
            return argv[argv.index(name) + 1]
        return default

    gain_grid = _flag("--gain-grid")
    iekf_iterations = int(_flag("--iekf-iterations", "1") or "1")
    mhe_K = int(_flag("--mhe-K", "1") or "1")
    rollback_sigma = float(_flag("--rollback-sigma", "0.0") or "0.0")
    rollback_length = int(_flag("--rollback-length", "10") or "10")
    vi_family = _flag("--vi-family", "meanfield") or "meanfield"
    adaptive_probes = "--adaptive-probes" in argv
    probe_pool_size = int(_flag("--probe-pool-size", "500") or "500")
    probe_selector = _flag("--probe-selector", "greedy") or "greedy"
    freeze_task_basis = "--freeze-task-basis" in argv
    output_suffix = _flag("--output-suffix")

    out_dir = base
    if gain_grid is not None:
        tag = "_".join(gain_grid.replace(".", "p").split(","))
        out_dir = out_dir / f"gaingrid_{tag}"
    if iekf_iterations > 1:
        out_dir = out_dir / f"iekf_{iekf_iterations}"
    if mhe_K > 1:
        out_dir = out_dir / f"mhe{mhe_K}"
    if rollback_sigma > 0.0:
        out_dir = out_dir / f"rb{rollback_sigma:.1f}L{rollback_length}"
    if vi_family != "meanfield":
        out_dir = out_dir / f"vifamily_{vi_family}"
    if adaptive_probes:
        out_dir = out_dir / (
            f"adapt_probes_P{probe_pool_size}_sel-{probe_selector}"
        )
    if freeze_task_basis:
        out_dir = out_dir / "frozen_task_basis"
    if output_suffix is not None:
        out_dir = out_dir / str(output_suffix)
    return out_dir


# -----------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------


def main() -> None:
    # 1. Snapshot argv + config path for post-processing.
    argv = list(sys.argv[1:])
    cfg_idx = argv.index("--config") if "--config" in argv else -1
    cfg_path = Path(argv[cfg_idx + 1]) if cfg_idx >= 0 else None

    # 2. Dispatch to run.main() — does all the heavy lifting (dispatched
    #    evaluator and task-basis are already monkey-patched above).
    run.main()

    # 3. Post-process seed JSONs in the derived output dir. Locate ckpt
    #    for reconstruction metric recomputation.
    if cfg_path is None or not cfg_path.exists():
        print("[post] no --config; skipping JSON post-processing")
        return
    cfg = yaml.safe_load(cfg_path.read_text())
    ckpt_path = Path(cfg["pretrain_output"])
    if not ckpt_path.exists():
        print(f"[post] checkpoint missing {ckpt_path}; skip post-processing")
        return
    model, arch, image_size = _load_recon_model_from_ckpt(ckpt_path)
    if not _is_reconstructor(model):
        print(f"[post] ckpt arch={arch} is not a reconstructor; skip")
        return

    # Reload test/val splits the same way run.py did.
    from src.tasks.mnist_classification import load_mnist_test_val_split

    task_cfg = cfg["task"]
    pretrain_seed = int(
        torch.load(ckpt_path, map_location="cpu", weights_only=False)["pretrain_seed"]
    )
    test_data, val_data = load_mnist_test_val_split(
        task_cfg["dataset_root"],
        test_n=int(task_cfg["test_n"]),
        val_n=int(task_cfg.get("val_n", 200)),
        seed=pretrain_seed,
        dataset_kind=str(task_cfg.get("dataset", "mnist")),
    )

    out_dir = _infer_out_dir_from_cfg_and_args(cfg_path, argv)
    if out_dir is None or not out_dir.exists():
        print(f"[post] could not locate output dir ({out_dir}); skip")
        return

    # ----- race-safety note ------------------------------------------------
    # The post-process pass MUST be restricted to the seeds this task wrote.
    # Iterating every `seed_*.json` in `out_dir` (the old behaviour) creates
    # a write race when multiple SLURM array tasks share the directory:
    #   1. Task A finishes its main loop early and enters post-process.
    #   2. Task B is still in the main loop, with its `seed_NNN.json`
    #      sitting at <N_WINDOWS> records (incremental save after each
    #      completed window).
    #   3. Task A reads B's partial file, rewrites it with the same number
    #      of records (now in the post-process schema), and writes back.
    #   4. Task B's subsequent incremental save of the final window
    #      gets clobbered by A's earlier rewrite — file is left short by
    #      one window, and B's print statement still claims success.
    # The fix: scope post-processing to the seed range this invocation
    # owns, derived from the same CLI/config logic used by run.py. We
    # also use atomic writes inside `_postprocess_seed_json` so a SIGKILL
    # mid-write cannot leave a truncated JSON on disk.
    # ----------------------------------------------------------------------
    self_seeds = _resolve_self_seeds(argv, cfg)
    for seed in self_seeds:
        jp = out_dir / f"seed_{seed:03d}.json"
        if not jp.exists():
            print(f"[post] expected {jp} not found; skipping")
            continue
        _postprocess_seed_json(
            jp, model=model, test_data=test_data, val_data=val_data
        )


if __name__ == "__main__":
    main()
