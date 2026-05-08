"""Patch script — adds Sprint 2 model-mismatch flags to whichever
task_recovery_pilot/run.py is on disk, without rewriting unrelated content.

The local main-repo run.py and the Nandi-side run.py have diverged in
unrelated refactoring; bulk overwrite would clobber Nandi-side fixes.
This script applies only the additive Sprint 2 changes via string
substitution. It is idempotent — re-running will detect the patches
already applied and exit cleanly.

Usage:
    python experiments/clements_pilot/sprint2/patch_sprint2.py [--dry-run]
"""
from __future__ import annotations
import argparse
from pathlib import Path

PATCHES = [
    # 1. Add 4 CLI flags right before parser.parse_args.
    {
        "name": "argparse-flags",
        "old": "    args = parser.parse_args()\n",
        "new": (
            "    # Sprint 2 — model-mismatch / inverse-crime stress tests (additive,\n"
            "    # default-off; canonical numbers stay bit-identical).\n"
            "    parser.add_argument(\n"
            "        \"--drift-distribution\",\n"
            "        choices=[\"gaussian\", \"student_t3\"],\n"
            "        default=\"gaussian\",\n"
            "        help=\"Drift innovation distribution.\",\n"
            "    )\n"
            "    parser.add_argument(\n"
            "        \"--quantize-bits\",\n"
            "        type=int, default=0,\n"
            "        help=\"If >0, quantize control increments to a 2^bits grid in [-pi, pi].\",\n"
            "    )\n"
            "    parser.add_argument(\n"
            "        \"--readout-corr-length\",\n"
            "        type=float, default=0.0,\n"
            "        help=\"If >0, observation noise is AR(1)-correlated across windows.\",\n"
            "    )\n"
            "    parser.add_argument(\n"
            "        \"--deployment-lut-bias\",\n"
            "        type=float, default=0.0,\n"
            "        help=\"If non-zero, deployed device z_ref shifted by (bias x fab_std).\",\n"
            "    )\n"
            "    args = parser.parse_args()\n"
        ),
    },
    # 2. Patch sample_brownian_drift signature to accept distribution kwarg.
    {
        "name": "brownian-signature",
        "old": (
            "def sample_brownian_drift(\n"
            "    step_std: torch.Tensor,\n"
            "    n_windows: int,\n"
            "    rng: torch.Generator,\n"
            ") -> torch.Tensor:\n"
        ),
        "new": (
            "def sample_brownian_drift(\n"
            "    step_std: torch.Tensor,\n"
            "    n_windows: int,\n"
            "    rng: torch.Generator,\n"
            "    distribution: str = \"gaussian\",\n"
            ") -> torch.Tensor:\n"
        ),
    },
    # 3. Replace inside sample_brownian_drift loop with distribution-switch.
    {
        "name": "brownian-loop",
        "old": (
            "    n_params = step_std.shape[0]\n"
            "    traj = torch.empty(n_windows, n_params)\n"
            "    cum = torch.zeros(n_params)\n"
            "    for w in range(n_windows):\n"
            "        eps = torch.randn(n_params, generator=rng)\n"
            "        cum = cum + step_std * eps\n"
            "        traj[w] = cum\n"
            "    return traj\n"
        ),
        "new": (
            "    n_params = step_std.shape[0]\n"
            "    traj = torch.empty(n_windows, n_params)\n"
            "    cum = torch.zeros(n_params)\n"
            "    if distribution == \"gaussian\":\n"
            "        for w in range(n_windows):\n"
            "            eps = torch.randn(n_params, generator=rng)\n"
            "            cum = cum + step_std * eps\n"
            "            traj[w] = cum\n"
            "    elif distribution == \"student_t3\":\n"
            "        df = 3.0\n"
            "        scale = 1.0 / math.sqrt(df / (df - 2))\n"
            "        for w in range(n_windows):\n"
            "            num = torch.randn(n_params, generator=rng)\n"
            "            chi2 = torch.zeros(n_params)\n"
            "            for _ in range(int(df)):\n"
            "                g = torch.randn(n_params, generator=rng)\n"
            "                chi2 = chi2 + g * g\n"
            "            eps = (num / torch.sqrt(chi2 / df)) * scale\n"
            "            cum = cum + step_std * eps\n"
            "            traj[w] = cum\n"
            "    else:\n"
            "        raise ValueError(f\"Unknown drift distribution: {distribution}\")\n"
            "    return traj\n"
        ),
    },
    # 4. Pass distribution flag at call site.
    {
        "name": "brownian-call",
        "old": "            drift_traj = sample_brownian_drift(drift_std_vec, n_windows, gen)\n",
        "new": (
            "            drift_traj = sample_brownian_drift(\n"
            "                drift_std_vec, n_windows, gen,\n"
            "                distribution=args.drift_distribution,\n"
            "            )\n"
        ),
    },
    # 5. Insert deploy_bias generation after control_traj sampling.
    # Anchor is the control_traj line (which is followed by either an empty\n
    # or the per-K state init).
    {
        "name": "deploy-bias-init",
        "old": (
            "        control_traj = sample_control_trajectory(control_std_vec, n_windows, control_gen)\n"
        ),
        "new": (
            "        control_traj = sample_control_trajectory(control_std_vec, n_windows, control_gen)\n"
            "\n"
            "        # Sprint 2 — deployment LUT bias (per-coord systematic shift on z_uncal).\n"
            "        if args.deployment_lut_bias != 0.0:\n"
            "            deploy_bias_gen = torch.Generator().manual_seed(seed * 6151 + 91)\n"
            "            deploy_bias_sign = torch.sign(torch.randn(z_ref.shape, generator=deploy_bias_gen))\n"
            "            deploy_bias = args.deployment_lut_bias * fab_std * deploy_bias_sign\n"
            "        else:\n"
            "            deploy_bias = torch.zeros_like(z_ref)\n"
        ),
    },
    # 6. Wire deploy_bias into z_uncal.
    {
        "name": "z-uncal-bias",
        "old": "                z_uncal = z_ref + drift_traj[w] + control_traj[w]\n",
        "new": "                z_uncal = z_ref + deploy_bias + drift_traj[w] + control_traj[w]\n",
    },
    # 7. Replace iid readout noise block with AR(1)-aware version.
    # Anchor: the four-line block ending in I_obs = ...
    {
        "name": "readout-ar1",
        "old": (
            "                    obs_gen = torch.Generator().manual_seed(seed * obs_prime + w)\n"
            "                    I_obs = I_clean + sigma_obs * torch.randn(\n"
            "                        I_clean.shape, generator=obs_gen\n"
            "                    )\n"
        ),
        "new": (
            "                    obs_gen = torch.Generator().manual_seed(seed * obs_prime + w)\n"
            "                    fresh_eps = torch.randn(I_clean.shape, generator=obs_gen)\n"
            "                    if args.readout_corr_length > 0:\n"
            "                        if not hasattr(args, \"_obs_noise_state\") or args._obs_noise_state is None or args._obs_noise_state.shape != fresh_eps.shape:\n"
            "                            args._obs_noise_state = torch.zeros_like(fresh_eps)\n"
            "                            args._obs_rho = math.exp(-1.0 / args.readout_corr_length)\n"
            "                            args._obs_innov = math.sqrt(max(1.0 - args._obs_rho ** 2, 1e-12))\n"
            "                        args._obs_noise_state = args._obs_rho * args._obs_noise_state + args._obs_innov * fresh_eps\n"
            "                        eps_w = args._obs_noise_state\n"
            "                    else:\n"
            "                        eps_w = fresh_eps\n"
            "                    I_obs = I_clean + sigma_obs * eps_w\n"
        ),
    },
    # 8. Quantize control increment before commit. Symmetric grid with 0 as
    # exact level: step = 2π/2^bits, then round(ci/step)*step. Avoids the
    # off-center rounding bias of the [(ci+π)/(2π)*L] formulation.
    {
        "name": "quantize-control",
        "old": (
            "                    control_cumulative = control_cumulative + control_increment\n"
        ),
        "new": (
            "                    if args.quantize_bits > 0:\n"
            "                        q_step = 2.0 * math.pi / (2 ** args.quantize_bits)\n"
            "                        control_increment = (torch.round(control_increment / q_step) * q_step).clamp(-math.pi, math.pi)\n"
            "                    control_cumulative = control_cumulative + control_increment\n"
        ),
    },
]

SENTINEL = "# Sprint 2 — model-mismatch / inverse-crime stress tests"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--target",
        type=Path,
        default=Path("experiments/task_recovery_pilot/run.py"),
    )
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    text = args.target.read_text()
    if SENTINEL in text:
        print(f"[OK] Sprint 2 patches already present in {args.target}; nothing to do.")
        return

    n_applied = 0
    for p in PATCHES:
        if p["old"] not in text:
            raise RuntimeError(
                f"Patch {p['name']!r}: anchor not found. "
                f"Manual inspection required."
            )
        if text.count(p["old"]) > 1:
            raise RuntimeError(
                f"Patch {p['name']!r}: anchor matched {text.count(p['old'])}x; "
                f"too ambiguous to apply automatically."
            )
        text = text.replace(p["old"], p["new"], 1)
        n_applied += 1
        print(f"  [{n_applied}/{len(PATCHES)}] applied: {p['name']}")

    if args.dry_run:
        print("[DRY-RUN] no write performed.")
        return
    args.target.write_text(text)
    print(f"[DONE] wrote {args.target}; {n_applied} patches applied.")


if __name__ == "__main__":
    main()
