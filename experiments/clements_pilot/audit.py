"""Effect-size audit for Claims A and C.

Two questions the smoke prompted but couldn't answer:

  (Q1)  Is the A1/A2 entropy_theta gap driven by posterior contraction
        (physics-informed prior + data → sharper posterior) or is it a
        mechanical artifact of prior-width (FAB's prior is already
        tighter than the data-only likelihood can achieve, so FAB
        "can't lose" regardless of identifiability gain)?

        The discriminating quantity is the data-only posterior σ
        (approximated by NO_PRIOR's posterior σ, since NO_PRIOR has
        σ ≈ 4·RMS(fab) ≈ 5 rad which is effectively flat). Compare:

            prior_ratio_FAB   = σ_prior_FAB   / σ_post_FAB     (FAB tightening)
            prior_ratio_NOPR  = σ_prior_NOPR  / σ_post_NOPR    (data tightening)
            beyond_data_gain  = σ_post_NOPR   / σ_post_FAB     (FAB tighter than data alone)

        If beyond_data_gain ≈ 1 (posterior σ under FAB ≈ under NO_PRIOR)
        but entropy gap is huge, the effect is prior-mechanical —
        Claim A as worded overstates the identifiability contribution.

  (Q2)  Is the C1 interaction direction (smoke showed +, predicted −)
        a stable sign or an n=2 artifact? Per-seed reporting of
        ΔFAB_WEAK(PHYSICS) − ΔFAB_WEAK(FROZEN) lets us see the sign
        distribution directly — if all 2/2 seeds are positive, the
        hypothesis is in trouble already.

Reads seed_*.json from --output-dir and prints a decomposition table.
Does not write files; this is a read-only diagnostic.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

# --- constants derived from config.yaml (frozen here; audit is not
#     parameterized — it's meant to reproduce EXACTLY what was seen in
#     the smoke that prompted the audit)
THETA_DIM = 28
PHI_DIM = 28

# Prior σ per mode, on the θ-block (what matters for entropy_theta).
# FAB: σ_fab_θ = 0.0953 from the Lumerical MC pushforward (config.yaml).
# WEAK: σ = RMS across all 56 fab_std entries = sqrt((28·0.0953² + 28·1.8138²)/56)
# NO_PRIOR: σ = max(4·RMS, 0.25). 4·1.284 = 5.14 rad.
SIGMA_PRIOR_THETA = {
    "fabrication_scale": 0.0953,
    "weak_gaussian": math.sqrt((THETA_DIM * 0.0953 ** 2 + PHI_DIM * 1.8138 ** 2) / (THETA_DIM + PHI_DIM)),
    "no_prior": 4.0 * math.sqrt((THETA_DIM * 0.0953 ** 2 + PHI_DIM * 1.8138 ** 2) / (THETA_DIM + PHI_DIM)),
}


def sigma_post_from_H(entropy_theta: float, dim: int = THETA_DIM) -> float:
    """Invert posterior_entropy: H = 0.5·d·log(2πe) + Σlog(σ_i).
    Under the isotropic-posterior approximation Σlog(σ_i) = d·log(σ_eq),
    so σ_eq = exp((H − 0.5·d·log(2πe))/d).
    Good enough for ordering-style audits; posterior-level anisotropy
    (FAB's θ dims with different identifiability) is not resolved here."""
    return math.exp((entropy_theta - 0.5 * dim * math.log(2 * math.pi * math.e)) / dim)


def _seed_means(records, *, mode, transition, snr, metric):
    vals_by_seed = defaultdict(list)
    for r in records:
        if (r["mode"] == mode
                and r.get("transition") == transition
                and r["snr_condition"] == snr):
            vals_by_seed[r["seed"]].append(float(r[metric]))
    return {s: mean(v) for s, v in vals_by_seed.items()}


def q1_effect_size_decomposition(records, snr="hi_snr"):
    """Decompose the FAB vs WEAK vs NO_PRIOR entropy_theta gap under
    FROZEN (the A1/A2 baseline) into three ingredients:

        (a) prior σ_θ (known, set by the prior construction)
        (b) posterior σ_θ_equiv (isotropic approx from entropy_theta)
        (c) ratios that indicate prior-driven vs data-driven contribution
    """
    H_fab = _seed_means(records, mode="fabrication_scale", transition="frozen",
                        snr=snr, metric="entropy_theta")
    H_weak = _seed_means(records, mode="weak_gaussian", transition="frozen",
                         snr=snr, metric="entropy_theta")
    H_none = _seed_means(records, mode="no_prior", transition="frozen",
                         snr=snr, metric="entropy_theta")

    seeds = sorted(set(H_fab) & set(H_weak) & set(H_none))
    if not seeds:
        raise RuntimeError("No seeds have all three FROZEN/prior-mode cells")

    print(f"\n== Q1: A1/A2 effect-size decomposition ({snr}, FROZEN) ==")
    print(f"{'mode':>18}  {'σ_prior_θ':>9}  {'σ_post_θ':>9}  "
          f"{'post/prior':>10}  {'post/NOPR_post':>15}  {'H_θ':>8}")
    print("-" * 84)
    for mode, H_map in [("fabrication_scale", H_fab),
                        ("weak_gaussian", H_weak),
                        ("no_prior", H_none)]:
        H_avg = mean(H_map.values())
        s_post = sigma_post_from_H(H_avg)
        s_prior = SIGMA_PRIOR_THETA[mode]
        post_no = sigma_post_from_H(mean(H_none.values()))
        print(f"{mode:>18}  {s_prior:>9.4f}  {s_post:>9.4f}  "
              f"{s_post/s_prior:>10.3f}  {s_post/post_no:>15.3f}  "
              f"{H_avg:>+8.2f}")

    s_fab_post = sigma_post_from_H(mean(H_fab.values()))
    s_none_post = sigma_post_from_H(mean(H_none.values()))
    s_fab_prior = SIGMA_PRIOR_THETA["fabrication_scale"]

    print("\nInterpretation:")
    print(f"  Data-only θ floor (NO_PRIOR posterior σ): {s_none_post:.4f} rad")
    print(f"  FAB prior σ:                              {s_fab_prior:.4f} rad")
    print(f"  FAB posterior σ:                          {s_fab_post:.4f} rad")
    if s_fab_prior <= s_none_post:
        print(f"  → FAB's prior ({s_fab_prior:.3f}) is ALREADY tighter than "
              f"the data-only floor ({s_none_post:.3f}).")
        print(f"    FAB's 'advantage' on A1/A2 is at least partly mechanical: "
              f"the data can't widen posterior below prior.")
        mechanical_nats = THETA_DIM * math.log(s_none_post / s_fab_prior)
        total_gap = mean(H_fab.values()) - mean(H_none.values())
        print(f"    Estimated mechanical component:           "
              f"{mechanical_nats:.1f} nats of the {total_gap:.1f} total (A2) gap "
              f"= {100 * mechanical_nats / abs(total_gap):.0f}%")
        actual_gain = THETA_DIM * math.log(s_none_post / s_fab_post)
        data_driven_nats = actual_gain - mechanical_nats
        print(f"    Estimated data-driven FAB tightening:     "
              f"{data_driven_nats:.1f} nats (FAB posterior σ={s_fab_post:.3f} < "
              f"FAB prior σ={s_fab_prior:.3f}).")
    else:
        print(f"  → FAB prior is already wider than data-only floor — "
              f"advantage is genuinely identifiability-driven.")


def q2_claim_c_sign_distribution(records, snr="hi_snr"):
    """For each seed, compute
        Δ_FROZEN    = H_θ(FAB, FROZEN)    − H_θ(WEAK, FROZEN)
        Δ_PHYSICS   = H_θ(FAB, PHYSICS)   − H_θ(WEAK, PHYSICS)
        interaction = Δ_PHYSICS − Δ_FROZEN   (predicted: negative)

    And print the sign pattern. With the smoke's 2 seeds this is
    a sanity snapshot, not a hypothesis test.
    """
    H_fab_frozen = _seed_means(records, mode="fabrication_scale",
                               transition="frozen", snr=snr, metric="entropy_theta")
    H_weak_frozen = _seed_means(records, mode="weak_gaussian",
                                transition="frozen", snr=snr, metric="entropy_theta")
    H_fab_phys = _seed_means(records, mode="fabrication_scale",
                             transition="physics_relay", snr=snr, metric="entropy_theta")
    H_weak_phys = _seed_means(records, mode="weak_gaussian",
                              transition="physics_relay", snr=snr, metric="entropy_theta")

    seeds = sorted(set(H_fab_frozen) & set(H_weak_frozen)
                   & set(H_fab_phys) & set(H_weak_phys))
    if not seeds:
        raise RuntimeError("No seeds have all four (FAB/WEAK × FROZEN/PHYSICS) cells")

    print(f"\n== Q2: Claim C direction per seed ({snr}) ==")
    print(f"{'seed':>4}  {'Δ_FROZEN':>10}  {'Δ_PHYSICS':>10}  "
          f"{'interaction':>12}  {'predicted?':>11}")
    print("-" * 54)
    signs = []
    for s in seeds:
        d_frozen = H_fab_frozen[s] - H_weak_frozen[s]
        d_phys = H_fab_phys[s] - H_weak_phys[s]
        inter = d_phys - d_frozen
        signs.append(inter)
        flag = "YES" if inter < 0 else "NO (reversed)"
        print(f"{s:>4}  {d_frozen:>+10.3f}  {d_phys:>+10.3f}  "
              f"{inter:>+12.3f}  {flag:>11}")

    n_neg = sum(1 for x in signs if x < 0)
    n_pos = sum(1 for x in signs if x > 0)
    print(f"\n  sign distribution: {n_neg}/{len(signs)} predicted (negative), "
          f"{n_pos}/{len(signs)} reversed")
    print(f"  mean interaction:  {mean(signs):+.3f}  "
          f"(SD: {stdev(signs) if len(signs) > 1 else 0:.3f})")
    if n_pos == len(signs):
        print("  → EVERY seed shows the reversed sign. Claim C as written is "
              "NOT supported; a reformulation or withdrawal is likely needed "
              "once the 5-seed pilot is in hand.")
    elif n_pos > n_neg:
        print("  → Majority of seeds reverse the predicted sign. Direction "
              "is questionable; await 5-seed pilot for a firm signal.")
    else:
        print("  → Direction mostly predicted; magnitude to be established "
              "by the 5-seed pilot.")


def _mechanism_analysis():
    """Why might PHYSICS erase the FAB/WEAK entropy_theta gap?

    Under PHYSICS_RELAY (w ≥ 1) all modes share the SAME prior std —
    the Kalman-predicted σ from (σ_post_{w−1}, σ_drift, σ_ctrl, ρ) — and
    the SAME prior mean (ρ·μ_post + (1−ρ)·z_ref). The only thing that
    differs between FAB_PHYSICS and WEAK_PHYSICS is the σ_post carried
    forward from w=0 (where PHYSICS collapses to FROZEN).

    So after a few windows of mixing, PHYSICS shrinks the prior-width
    disparity between FAB and WEAK, and the entropy gap on θ shrinks —
    which is exactly a SMALLER Δ_PHYSICS than Δ_FROZEN, i.e. a POSITIVE
    interaction, the reverse of Claim C.

    This is a plausible MECHANISM, not a proof. The 5-seed pilot will
    decide whether the effect is consistent across seeds.
    """


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--snr", type=str, default="hi_snr")
    args = ap.parse_args()

    records = []
    for p in sorted(args.output_dir.glob("seed_*.json")):
        with open(p, "r", encoding="utf-8") as f:
            records.extend(json.load(f))
    if not records:
        raise SystemExit(f"no seed_*.json under {args.output_dir}")

    q1_effect_size_decomposition(records, snr=args.snr)
    q2_claim_c_sign_distribution(records, snr=args.snr)

    print("\nMechanism note (Q2):")
    print(_mechanism_analysis.__doc__)


if __name__ == "__main__":
    main()
