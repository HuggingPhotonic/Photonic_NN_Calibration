"""Sprint 2 — EKF baseline patch for task_recovery_pilot/run.py.

Adds --ekf-baseline flag. When set, replaces the VI fit_window call with
a single-step closed-form EKF update:

  J = ∂h(z, x_w)/∂z  evaluated at z = effective_prior_mean
  R = diag(sigma_obs^2)            (observation noise covariance)
  P = diag(effective_prior_std^2)  (prior covariance, diagonal Gaussian)
  S = J P J^T + R                  (innovation covariance)
  K = P J^T S^{-1}                 (Kalman gain)
  z_post = z_pred + K (y - h(z_pred))
  P_post = (I - K J) P

The patch is idempotent. The FAB-vs-no-prior comparison under EKF
inference directly answers reviewer concern #6: does the FAB prior
add value on top of state-space inference?
"""
from __future__ import annotations
import argparse
from pathlib import Path

SENTINEL = "args.ekf_baseline"

EKF_HELPER_FN = '''def _ekf_window_update(
    mesh,
    input_field_window: torch.Tensor,
    z_prior_mean: torch.Tensor,
    z_prior_std: torch.Tensor,
    I_obs: torch.Tensor,
    sigma_obs_grid: torch.Tensor,
    unitary_fn,
):
    """Single-step closed-form EKF posterior update at one window.

    Linearises the photonic forward map h(z, x) at the prior mean and
    applies a Kalman gain. Returns (mean, std) of the diagonal Gaussian
    posterior approximation.
    """
    z_lin = z_prior_mean.detach().clone()
    # Forward-mode Jacobian via torch.func.jacrev for efficiency
    from torch.func import jacrev
    def _fwd(z):
        U = unitary_fn(mesh, z)
        return intensity_from_unitary(U, input_field_window).flatten()
    J = jacrev(_fwd)(z_lin)                      # (n_obs, n_z)
    h_pred = _fwd(z_lin).detach()                # (n_obs,)
    n_z = z_lin.numel()
    P_diag = (z_prior_std.detach() ** 2)         # (n_z,)
    R_diag = (sigma_obs_grid.detach().flatten() ** 2)  # (n_obs,)
    # Innovation covariance S = J P J^T + R, scalar form via diag P/R
    JP = J * P_diag.unsqueeze(0)                 # (n_obs, n_z)
    S = JP @ J.T + torch.diag(R_diag)            # (n_obs, n_obs)
    innovation = (I_obs.flatten() - h_pred)      # (n_obs,)
    # Solve S a = innovation, then K = P J^T S^{-1}, but compute K @ innovation directly
    a = torch.linalg.solve(S, innovation)        # (n_obs,)
    z_post_mean = z_lin + (J.T @ a) * P_diag     # P J^T a, P diagonal
    # Posterior covariance P_post = P - P J^T S^{-1} J P
    PJt = (P_diag.unsqueeze(1) * J.T)            # (n_z, n_obs); same as P @ J.T
    M = torch.linalg.solve(S, J)                 # (n_obs, n_z)
    P_post = torch.diag(P_diag) - PJt @ M
    # Diagonal posterior std (clamp for numerical positivity)
    std_post = torch.sqrt(torch.clamp(torch.diag(P_post), min=1e-12))
    return z_post_mean.detach(), std_post.detach()


'''

PATCH_HELPER = {
    "name": "ekf-helper-fn",
    "old": "def sample_brownian_drift(\n",
    "new": EKF_HELPER_FN + "def sample_brownian_drift(\n",
}

PATCH_FLAG = {
    "name": "argparse-ekf-flag",
    "old": "    args = parser.parse_args()\n",
    "new": (
        '    parser.add_argument(\n'
        '        "--ekf-baseline",\n'
        '        action="store_true",\n'
        '        help="Replace VI fit_window with a single-step closed-form EKF "\n'
        '        "update at each calibrated window. Tests whether the FAB prior "\n'
        '        "is necessary on top of state-space inference (reviewer concern #6).",\n'
        '    )\n'
        "    args = parser.parse_args()\n"
    ),
}

# Splice EKF replacement around the cal.fit_window call.
EKF_INNER = '''                    if args.ekf_baseline:
                        ekf_mean, ekf_std = _ekf_window_update(
                            mesh, input_field_window,
                            effective_prior_mean, effective_prior_std,
                            I_obs,
                            sigma_obs,
                            clements_unitary,
                        )
                        from types import SimpleNamespace
                        post = SimpleNamespace(
                            mean=ekf_mean, std=ekf_std,
                            convergence=SimpleNamespace(
                                converged=True, steps_taken=1, final_elbo=0.0,
                            ),
                        )
                    else:
                        post = cal.fit_window(
'''

PATCH_INNER = {
    "name": "ekf-inner-loop",
    "old": (
        "                    post = cal.fit_window(\n"
    ),
    "new": EKF_INNER,
}

PATCHES = [PATCH_HELPER, PATCH_FLAG, PATCH_INNER]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=Path,
                    default=Path("experiments/task_recovery_pilot/run.py"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    text = args.target.read_text()
    if SENTINEL in text:
        print(f"[OK] EKF patches already present in {args.target}.")
        return

    n = 0
    for p in PATCHES:
        if p["old"] not in text:
            raise RuntimeError(f"patch {p['name']!r}: anchor not found.")
        if text.count(p["old"]) > 1:
            raise RuntimeError(
                f"patch {p['name']!r}: anchor matched {text.count(p['old'])}x"
            )
        text = text.replace(p["old"], p["new"], 1)
        n += 1
        print(f"  [{n}/{len(PATCHES)}] applied: {p['name']}")

    if args.dry_run:
        print("[DRY-RUN] no write performed.")
        return
    args.target.write_text(text)
    print(f"[DONE] wrote {args.target}; {n} patches applied.")


if __name__ == "__main__":
    main()
