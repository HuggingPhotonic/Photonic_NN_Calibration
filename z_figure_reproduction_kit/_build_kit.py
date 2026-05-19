#!/usr/bin/env python3
"""Build z_figure_reproduction_kit/ — one self-contained subdir per paper figure.

Layout per figure (under z_figure_reproduction_kit/<slug>/):
    render.py            ← copy of the generator script
    output/<file>.pdf    ← copy of the rendered figure (latest in z_paper_writing/figures/)
    source_data/         ← symlinks pointing back at the source dirs/files in repo
    README.md            ← per-figure pointer + how to re-render

Top-level README.md is the master index.

Re-run idempotently: rm -rf z_figure_reproduction_kit/<slug> first to refresh.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
KIT = REPO / "z_figure_reproduction_kit"
FIG_DIR = REPO / "z_paper_writing" / "figures"

# Catalog: figure slug → metadata.
# Each entry:
#   label       = LaTeX label (\label{fig:...})
#   loc         = 'main' or 'supp'
#   outputs     = list of (basename, paper_path) — basename is what we copy into output/
#   script      = (path_in_repo_or_None, basename_in_kit) — None if no programmatic generator
#   source_data = list of (kind, repo_path, basename_in_kit) — kind ∈ {'symlink_dir', 'symlink_file', 'copy_file', 'copy_dir'}
#   notes       = freeform description for README
FIGS = [
    # ---- Main article figures ----
    dict(
        slug="fig1_overview",
        label="fig:overview",
        loc="main",
        outputs=[("FIG1_overview.pdf", "figures/fig1/FIG1_overview.pdf")],
        script=("docs/fig1_overview/scripts/render_fig1_overview.py", "render.py"),
        sub_scripts=[
            ("experiments/figures/fig1/panel_a_overview.py", "scripts/panel_a_overview.py"),
            ("experiments/figures/fig1/panel_c_algorithm.py", "scripts/panel_c_algorithm.py"),
            ("experiments/figures/fig1/panel_d_mechanism.py", "scripts/panel_d_mechanism.py"),
            ("experiments/figures/fig1/panel_e_preview.py", "scripts/panel_e_preview.py"),
            ("experiments/figures/fig1/compose_fig1.py", "scripts/compose_fig1.py"),
            ("experiments/figures/fig1/_common.py", "scripts/_common.py"),
            ("docs/fig1_overview/scripts/extract_cross_arch_summary.py", "scripts/extract_cross_arch_summary.py"),
            ("docs/fig1_overview/scripts/extract_hero_trajectory.py", "scripts/extract_hero_trajectory.py"),
            ("docs/fig1_overview/scripts/render_task_icons.py", "scripts/render_task_icons.py"),
        ],
        source_data=[
            ("copy_file", "docs/fig1_overview/source_data/cross_arch_recovery.json",
                          "cross_arch_recovery.json"),
            ("copy_file", "docs/fig1_overview/source_data/hero_trajectory_clem_fashion_sig020.json",
                          "hero_trajectory_clem_fashion_sig020.json"),
        ],
        notes="Composite overview figure (5 panels: motivation, prior, loop, generality, effect). "
              "Driven by `render_fig1_overview.py` + per-panel scripts. Source data is the cross-arch summary "
              "JSON + the hero seed trajectory.",
    ),
    dict(
        slug="fig2_arch_drift_overview",
        label="fig:main_gap",
        loc="main",
        outputs=[("FIG2.pdf", "figures/fig1/FIG2.pdf")],
        script=(None, None),
        source_data=[],
        notes="Schematic + curated panels manually composed (no single Python generator). "
              "PDF source lives in z_paper_writing/figures/fig1/FIG2.pdf. To re-make: "
              "edit the underlying panels (per-arch transfer curves etc.) and recompose. "
              "This figure pre-dates the May-17 alignment work; its raw panels are unchanged.",
    ),
    dict(
        slug="fig3_identifiability",
        label="fig:results2",
        loc="main",
        outputs=[("fig_c4_s22_identifiability.pdf", "figures/fig_c4_s22_identifiability.pdf")],
        script=("experiments/figures/render_fig_c4_s22_identifiability.py", "render.py"),
        source_data=[
            ("symlink_dir", "outputs/clements_c4_n60",
                            "clements_c4_n60"),
        ],
        notes="Section 2.2 identifiability test (8-mode Clements, n=60). Source data is per-seed JSONs "
              "with VI traces + posterior diagnostics. Recomputable from "
              "`experiments/clements_pilot/run_section22.sh`.",
    ),
    dict(
        slug="fig4_cross_arch_recovery",
        label="fig:cross_arch",
        loc="main",
        outputs=[("section23_unified_recovery_fashion.png", "figures/section23_unified_recovery_fashion.png")],
        script=("experiments/figures/section23_unified_recovery.py", "render.py"),
        source_data=[
            # Clements / Reck CLASS
            ("symlink_dir", "outputs/task_recovery_s23sidecar_fashion_remote",
                            "clem_class_fashion_remote"),
            ("symlink_dir", "outputs/task_recovery_reck_s23sidecar_fashion_remote",
                            "reck_class_fashion_remote"),
            # Clements / Reck RECON
            ("symlink_dir", "outputs/task_recovery_s23sidecar_fashion_recon_remote",
                            "clem_recon_fashion_remote"),
            ("symlink_dir", "outputs/task_recovery_reck_s23sidecar_fashion_recon_remote",
                            "reck_recon_fashion_remote"),
            # MRR
            ("symlink_dir", "outputs/mrr_nandi_abl_fashion_remote",
                            "mrr_class_fashion_remote"),
            ("symlink_dir", "outputs/mrr_recon_abl_dual50w_remote",
                            "mrr_recon_fashion_remote"),
            # PIN
            ("symlink_dir", "experiments/pin_pilot/artifacts/nandi_fashion_prior_abl_20260425_0036_n12",
                            "pin_class_fashion"),
            ("symlink_dir", "experiments/pin_pilot/artifacts/nandi_fashion_recon_24_bugfix_20260426_0123",
                            "pin_recon_fashion_24"),
        ],
        notes="Cross-architecture deployment recovery on Fashion-MNIST (4 arch × 2 tasks). "
              "16 cells × 3 prior arms × 12 paired drift seeds. Source data is per-cell seed JSONs across "
              "Clements/Reck class+recon, MRR class+recon, PIN class+recon. The same `render.py` also "
              "writes the MNIST companion figure (ED, see fig_cross_arch_mnist/). Aligned to strict n=12 "
              "on 2026-05-17 after Phase 4/5 race-recovery; cross-listed in Table 1 "
              "(z_paper_writing/tables/cross_arch_recovery.tex).",
    ),
    dict(
        slug="fig5_rank_anisotropy",
        label="fig:rank_aniso",
        loc="main",
        outputs=[("section23_rank_vs_fabweak_correlation.png", "figures/section23_rank_vs_fabweak_correlation.png")],
        script=("experiments/figures/section23_rank_vs_fabweak.py", "render.py"),
        source_data=[
            # HARDCODED POINTS in script — provenance is the cross_arch_recovery seed JSONs.
        ],
        notes="Rank-anisotropy alignment criterion (8 classification cells). Δ(FAB-MM) per cell is "
              "**hardcoded in the script's POINTS table** (line 29), refreshed 2026-05-17 from strict "
              "n=12 alignment. To regenerate POINTS programmatically, compute FAB-MM raw-accuracy gap "
              "at w=49 from the same seed JSONs as fig4 (`section23_unified_recovery.py`); ratios are "
              "for each of {clem,reck,mrr,pin}×{fashion,mnist} class cells. Drives the abstract headline "
              "+21.2±7.0 / -0.8±1.9 pp.",
    ),
    dict(
        slug="fig6_stability",
        label="fig:stability",
        loc="main",
        outputs=[("section23_stability.png", "figures/section23_stability.png")],
        script=("experiments/figures/section23_stability_composite.py", "render.py"),
        source_data=[
            ("symlink_dir", "outputs/clem_sigma_sweep_remote",
                            "clem_sigma_sweep_remote"),
            ("symlink_dir", "outputs/clem_probe_sweep_fashion_remote",
                            "clem_probe_sweep_fashion_remote"),
        ],
        notes="Section 2.4 robustness composite: (a) drift-severity sweep across σ_θ, "
              "(b) probe-pool sweep, (c) drift trajectory vs published silicon-photonic refs. "
              "Source data is 2 large Nandi sweeps (`clem_sigma_sweep` and `clem_probe_sweep_fashion`). "
              "These are independent experiments — NOT touched by Phase 1-5 alignment work.",
    ),
    dict(
        slug="fig7_section25_w50_trajectory",
        label="fig:section25-w50",
        loc="main",
        outputs=[("section25_w50_trajectory.png", "figures/section25_w50_trajectory.png")],
        script=("experiments/pin_motion_pilot/_plot_w50_trajectory.py", "render.py"),
        source_data=[
            ("symlink_dir", "_remote_data/pin_motion_v2_section25_W50",
                            "pin_motion_v2_section25_W50"),
        ],
        notes="PIN motion-generation §2.5 confirmatory: 30 paired runs (5 seeds × 3 actions × 2 conds) "
              "at ε=20, W=50. Trajectory panels for high arm wave / forward punch / side kick. "
              "Independent experiment, not affected by cross-arch alignment.",
    ),
    dict(
        slug="fig8_vi_ieks_diagnostic",
        label="fig:vi_ieks_diagnostic",
        loc="main",
        outputs=[("vi_ieks_diagnostic.pdf", "figures/vi_ieks_diagnostic.pdf")],
        script=("experiments/figures/vi_ieks_diagnostic.py", "render.py"),
        source_data=[],
        notes="Methods diagnostic: VI vs IEKS optimisation comparison. Inline plotting; source data "
              "is computed at render time. No external JSONs required.",
    ),
    # ---- Supplementary / Extended Data figures ----
    dict(
        slug="ed_fig_s1_prior_derivation",
        label="fig:c4-prior-deriv",
        loc="supp",
        outputs=[("fig_c4_prior_derivation.pdf", "figures/fig_c4_prior_derivation.pdf")],
        script=("scripts/render_fig_c4_prior_derivation.py", "render.py"),
        source_data=[
            ("symlink_dir", "fabricated_prior",
                            "fabricated_prior"),
        ],
        notes="Per-control-parameter FAB-prior derivation: varFDTD LUT for θ_cpl, push-forward to "
              "the θ block, external-phase φ wrapping, MRR n_eff lookup, MRR resonance-shift folding, "
              "MRR round-trip phase. Source data is the foundry samples + LUTs under fabricated_prior/.",
    ),
    dict(
        slug="ed_fig_s2_intuition",
        label="fig:c4-intuition",
        loc="supp",
        outputs=[("fig_c4_s22_intuition.pdf", "figures/fig_c4_s22_intuition.pdf")],
        script=("experiments/figures/render_fig_c4_s22_intuition.py", "render.py"),
        source_data=[
            ("symlink_dir", "outputs/clements_c4_n60",
                            "clements_c4_n60"),
        ],
        notes="§2.2 intuition: per-parameter prior σ + per-seed θ-block posterior σ vs flat controls. "
              "Source data is the same 8-mode Clements n=60 identifiability sweep used by Fig 3 (main).",
    ),
    dict(
        slug="ed_fig_s3_steps",
        label="fig:c4-steps",
        loc="supp",
        outputs=[("fig_c4_s22_steps.pdf", "figures/fig_c4_s22_steps.pdf")],
        script=("experiments/figures/render_fig_c4_s22_steps.py", "render.py"),
        source_data=[
            ("symlink_dir", "outputs/clements_c4_n60",
                            "clements_c4_n60"),
        ],
        notes="Optimiser step-count distribution by prior mode (paired Wilcoxon evidence that FAB "
              "converges with fewer VI updates). Same data source as ed_fig_s2.",
    ),
    dict(
        slug="ed_fig_s4_per_arch_gap",
        label="fig:ed_per_arch_gap",
        loc="supp",
        outputs=[
            ("ed_per_arch_a.pdf", "figures/ed_per_arch_a.pdf"),
            ("ed_per_arch_b.pdf", "figures/ed_per_arch_b.pdf"),
            ("ed_per_arch_c.pdf", "figures/ed_per_arch_c.pdf"),
            ("ed_per_arch_d.pdf", "figures/ed_per_arch_d.pdf"),
        ],
        script=(None, None),
        source_data=[],
        notes="Per-architecture deployment-gap evidence (4 sub-panels: MRR classifier MNIST, "
              "PIN classifier MNIST-4, recon drift MRR/Reck, PIN motion drift). Composed manually "
              "from per-arch probe/confusion/transfer outputs. Source generators are scattered across "
              "experiments/{mrr_pilot,pin_pilot,task_recovery_pilot}/. Not regenerated by a single script.",
    ),
    dict(
        slug="ed_fig_s5_memristive_K_sweep",
        label="fig:ed_K_sweep",
        loc="supp",
        outputs=[("memristive_K_sweep.pdf", "figures/memristive_K_sweep.pdf")],
        script=("experiments/memristive_pilot/make_K_figure.py", "render.py"),
        source_data=[
            ("symlink_dir", "outputs/memristive_pilot_p1_Ksweep_K32",  "Ksweep_K32"),
            ("symlink_dir", "outputs/memristive_pilot_p1_Ksweep_K64",  "Ksweep_K64"),
            ("symlink_dir", "outputs/memristive_pilot_p1_Ksweep_K128", "Ksweep_K128"),
            ("symlink_dir", "outputs/memristive_pilot_p1_Ksweep_K256", "Ksweep_K256"),
            ("symlink_dir", "outputs/memristive_pilot_p1_Ksweep_K512", "Ksweep_K512"),
        ],
        notes="Cross-substrate exploratory PCM check (aihwkit). 2-layer MLP on PCM tile at amplified "
              "drift/program/read scales. Source data is one trajectories.json per probe-budget K "
              "(K∈{32,64,128,256,512}) under outputs/memristive_pilot_p1_Ksweep_K<K>/.",
    ),
    dict(
        slug="ed_fig_s6_cross_arch_mnist",
        label="fig:cross_arch_mnist",
        loc="supp",
        outputs=[("section23_unified_recovery_mnist.png", "figures/section23_unified_recovery_mnist.png")],
        script=("experiments/figures/section23_unified_recovery.py", "render.py"),
        source_data=[
            ("symlink_dir", "outputs/task_recovery_s23sidecar_remote",
                            "clem_class_mnist_remote"),
            ("symlink_dir", "outputs/task_recovery_reck_s23sidecar_mnist_remote",
                            "reck_class_mnist_remote"),
            ("symlink_dir", "outputs/task_recovery_s23sidecar_mnist_recon_remote",
                            "clem_recon_mnist_remote"),
            ("symlink_dir", "outputs/task_recovery_reck_s23sidecar_mnist_recon_remote",
                            "reck_recon_mnist_remote"),
            ("symlink_dir", "outputs/mrr_nandi_abl_remote",
                            "mrr_class_mnist_remote"),
            ("symlink_dir", "outputs/mrr_recon_abl_dual50w_mnist_remote",
                            "mrr_recon_mnist_remote"),
            ("symlink_dir", "experiments/pin_pilot/artifacts/nandi_prior_abl_20260424_1504",
                            "pin_class_mnist"),
            ("symlink_dir", "experiments/pin_pilot/artifacts/nandi_mnist_recon_24_bugfix_20260426_0134",
                            "pin_recon_mnist_24"),
        ],
        notes="MNIST companion to Fig 4 (cross-architecture recovery). Same render script as Fig 4, "
              "different dataset half. Aligned to strict n=12 on 2026-05-17.",
    ),
    dict(
        slug="ed_fig_s7_n25_fab_weak",
        label="fig:n25_fab_weak",
        loc="supp",
        outputs=[("clem_n25_fab_weak_acc_trajectory.pdf", "figures/clem_n25_fab_weak_acc_trajectory.pdf")],
        script=("experiments/task_recovery_pilot/analyse_clem_n25_fab_weak.py", "render.py"),
        source_data=[
            ("symlink_dir", "outputs/clem_n25_fashion_s23_remote",
                            "clem_n25_fashion_s23_remote"),
        ],
        notes="N-scaling check: 25-mode Clements vs 16-mode baseline. FAB holds ~65% across deployment, "
              "matches the n=16 baseline within 1pp. Source is the n=25 Fashion sidecar sweep.",
    ),
    dict(
        slug="ed_fig_s8_section25_K_mechanism",
        label="fig:section25-mechanism",
        loc="supp",
        outputs=[("section25_K_mechanism.png", "figures/section25_K_mechanism.png")],
        script=("experiments/pin_motion_pilot/_plot_K_mechanism.py", "render.py"),
        source_data=[
            ("symlink_dir", "_remote_data/pin_motion_v2_K_sweep",
                            "pin_motion_v2_K_sweep"),
            ("symlink_dir", "_remote_data/pin_motion_v2_section25_W50",
                            "pin_motion_v2_section25_W50"),
        ],
        notes="K_GN = 5 vs 10 ablation mechanism: probe-MSE vs MPJPE decoupling under cos/sin-folded "
              "nonlinear regime (ρ_nonlin(ε=20)=0.68). Six panels (probe MSE, MPJPE, over-fit ratio, "
              "joint scatter, pooled recovery, final-window MPJPE).",
    ),
    dict(
        slug="ed_fig_s9_section25_eps_scan",
        label="fig:section25-eps-scan",
        loc="supp",
        outputs=[("section25_eps_scan.png", "figures/section25_eps_scan.png")],
        script=("experiments/figures/section25_eps_scan.py", "render.py"),
        source_data=[
            ("symlink_dir", "_remote_data/pin_motion_v2_eps_scan",
                            "pin_motion_v2_eps_scan"),
            ("symlink_dir", "_remote_data/pin_motion_v2_section25_W50",
                            "pin_motion_v2_section25_W50"),
        ],
        notes="ε-robustness sweep at W=15, monotone decay from +0.485 (ε=5) to +0.339 (ε=30) above "
              "PASS_T1=0.30 threshold. ε=20 point sourced from the W=50 confirmatory run for tighter bounds.",
    ),
    dict(
        slug="ed_fig_s10_fab_vs_residual",
        label="fig:fab_vs_residual",
        loc="supp",
        outputs=[("fab_vs_residual_K_sweep.pdf", "figures/fab_vs_residual_K_sweep.pdf")],
        script=("experiments/baselines/figure_fab_vs_residual_K_sweep.py", "render.py"),
        source_data=[
            ("symlink_dir", "_remote_data/clem_sigma_sweep",
                            "clem_sigma_sweep"),
        ],
        notes="Bayesian (FAB) vs software-only correctors (output-residual ridge, MLP corrector) at "
              "varying probe budget K. FAB dominates both software baselines at K≤20 on Clems Fashion / "
              "Reck Fashion / Clems MNIST. Source: the clem_sigma_sweep bundle that holds FAB JSONs, "
              "output-residual baseline JSONs, and MLP-corrector JSONs at multiple K levels.",
    ),
]


def _link_or_copy(kind: str, src_rel: str, dst: Path) -> str:
    src = REPO / src_rel
    if not src.exists():
        return f"MISSING: {src_rel}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        elif dst.is_dir():
            shutil.rmtree(dst)
    if kind == "copy_file":
        shutil.copy2(src, dst)
        return f"copied file → {dst.relative_to(KIT)}"
    if kind == "copy_dir":
        shutil.copytree(src, dst)
        return f"copied dir → {dst.relative_to(KIT)}"
    if kind == "symlink_file":
        os.symlink(os.path.relpath(src, dst.parent), dst)
        return f"symlinked → {dst.relative_to(KIT)} → {src_rel}"
    if kind == "symlink_dir":
        os.symlink(os.path.relpath(src, dst.parent), dst)
        return f"symlinked dir → {dst.relative_to(KIT)} → {src_rel}"
    raise ValueError(kind)


def _write_fig_readme(slug: str, info: dict, log: list[str]) -> None:
    out = KIT / slug / "README.md"
    label = info["label"]
    loc = info["loc"].upper()
    outputs = info["outputs"]
    script_rel, script_dst = info.get("script") or (None, None)
    sub_scripts = info.get("sub_scripts") or []
    data = info["source_data"]
    notes = info["notes"]

    lines = []
    lines.append(f"# {slug}")
    lines.append("")
    lines.append(f"**Paper label**: `\\ref{{{label}}}` ({loc})")
    lines.append("")
    lines.append("## Output figure(s)")
    for basename, paper_path in outputs:
        lines.append(f"- `output/{basename}` — used as `{paper_path}` in the .tex")
    lines.append("")
    lines.append("## Generator")
    if script_rel:
        lines.append(f"- `{script_dst}` (copy of `{script_rel}`)")
        for src, dst in sub_scripts:
            lines.append(f"- `{dst}` (copy of `{src}`)")
        lines.append("")
        lines.append("### How to re-render")
        lines.append("```bash")
        lines.append("# From the repo root (NOT this kit dir), because data symlinks point at repo paths:")
        lines.append("cd $(git rev-parse --show-toplevel)")
        lines.append(f"PYTHONPATH=. python3 {script_rel}")
        lines.append("```")
        lines.append("")
        lines.append("Or use the copies in this folder (then update the data refs to point at `source_data/`):")
        lines.append("```bash")
        lines.append(f"cd z_figure_reproduction_kit/{slug}")
        lines.append("PYTHONPATH=$(git rev-parse --show-toplevel) python3 render.py")
        lines.append("```")
    else:
        lines.append("- _No single Python generator._ See **Notes** below for composition recipe.")
    lines.append("")
    lines.append("## Source data")
    if data:
        for kind, src, dst in data:
            kind_label = "📁 symlink" if kind.startswith("symlink") else "📄 copy"
            lines.append(f"- {kind_label} `source_data/{dst}` ← `{src}`")
    else:
        lines.append("- _No external source data_ (rendered from constants in the script, or no programmatic generator).")
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append(notes)
    lines.append("")
    lines.append("## Build log")
    lines.append("")
    for line in log:
        lines.append(f"- {line}")
    lines.append("")
    out.write_text("\n".join(lines))


def build_one(info: dict) -> None:
    slug = info["slug"]
    fig_root = KIT / slug
    if fig_root.exists():
        shutil.rmtree(fig_root)
    fig_root.mkdir(parents=True)
    log: list[str] = []

    # Output figure(s)
    out_dir = fig_root / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    for basename, paper_path in info["outputs"]:
        src = REPO / "z_paper_writing" / paper_path
        dst = out_dir / basename
        if src.exists():
            shutil.copy2(src, dst)
            log.append(f"output: copied {src.name}")
        else:
            log.append(f"output: MISSING {paper_path}")

    # Generator script(s)
    script_rel, script_dst = info.get("script") or (None, None)
    if script_rel:
        src = REPO / script_rel
        if src.exists():
            shutil.copy2(src, fig_root / script_dst)
            log.append(f"script: copied {script_rel}")
        else:
            log.append(f"script: MISSING {script_rel}")
        # Sub-scripts (only for fig1 right now)
        for src_rel, dst_rel in info.get("sub_scripts") or []:
            sub_src = REPO / src_rel
            sub_dst = fig_root / dst_rel
            sub_dst.parent.mkdir(parents=True, exist_ok=True)
            if sub_src.exists():
                shutil.copy2(sub_src, sub_dst)
                log.append(f"sub-script: copied {src_rel}")
            else:
                log.append(f"sub-script: MISSING {src_rel}")
    else:
        log.append("script: none (manually composed figure)")

    # Source data
    if info["source_data"]:
        for kind, src_rel, dst_basename in info["source_data"]:
            dst = fig_root / "source_data" / dst_basename
            log.append(_link_or_copy(kind, src_rel, dst))

    _write_fig_readme(slug, info, log)


def build_master_readme() -> None:
    lines = []
    lines.append("# Figure reproduction kit")
    lines.append("")
    lines.append("Self-contained per-figure subdirectories collecting the **latest rendered figure**, "
                 "the **generator script(s)** that produced it, and **symlinks/copies of the source data** "
                 "it consumes. Built 2026-05-17 from the post-Phase-5 strict-n=12 state.")
    lines.append("")
    lines.append("## Layout")
    lines.append("")
    lines.append("```")
    lines.append("z_figure_reproduction_kit/")
    lines.append("├── README.md                    ← this file (master index)")
    lines.append("├── _build_kit.py                ← rebuild script")
    lines.append("└── <fig_slug>/")
    lines.append("    ├── README.md                ← per-figure pointer + how to re-render")
    lines.append("    ├── render.py                ← copy of the generator script")
    lines.append("    ├── output/<file>.{pdf,png}  ← copy of the rendered figure")
    lines.append("    └── source_data/             ← symlinks into the repo's data dirs")
    lines.append("```")
    lines.append("")
    lines.append("**Symlink convention**: large data dirs (sigma/probe sweeps, recon-seed bundles) are "
                 "symlinked to the repo's original paths so the kit stays under ~20 MB. Small JSONs "
                 "(fig1 source-data summary, etc.) are copied. The per-figure README marks each entry "
                 "as 📁 symlink or 📄 copy.")
    lines.append("")
    lines.append("## Master index")
    lines.append("")
    lines.append("| Slug | Label | Loc | Output(s) | Source data root(s) | Notes |")
    lines.append("|---|---|---|---|---|---|")
    for info in FIGS:
        outs = ", ".join(f"`{b}`" for b, _ in info["outputs"])
        roots = ", ".join(f"`{src.split('/')[-1] or src}`" for kind, src, _ in info["source_data"]) or "—"
        notes = info["notes"].split(".")[0]
        if len(notes) > 80:
            notes = notes[:77] + "..."
        lines.append(f"| `{info['slug']}` | `{info['label']}` | {info['loc']} | {outs} | {roots} | {notes} |")
    lines.append("")
    lines.append("## How to rebuild this kit")
    lines.append("")
    lines.append("From the repo root:")
    lines.append("```bash")
    lines.append("python3 z_figure_reproduction_kit/_build_kit.py")
    lines.append("```")
    lines.append("")
    lines.append("Idempotent: it rm -rfs each per-figure subdir before rebuilding (the master README and "
                 "the _build_kit.py itself are preserved).")
    lines.append("")
    lines.append("## How to regenerate a specific figure")
    lines.append("")
    lines.append("1. `cd` into the figure's subdir, read its README.md for the exact command")
    lines.append("2. Run the generator from the **repo root** (the data symlinks resolve relative to repo paths)")
    lines.append("3. Compare `output/*.png|pdf` against your new render")
    lines.append("")
    lines.append("## Data-currency markers")
    lines.append("")
    lines.append("- **Post-Phase-5 (2026-05-17)**: fig4, fig5, ed_s6 — strict n=12, race-condition-clean")
    lines.append("- **Independent experiments (unchanged)**: fig6 (sigma/probe sweeps), "
                 "fig7/ed_s8/ed_s9 (PIN motion), ed_s5 (PCM), ed_s7 (n=25 N-scaling), ed_s10 (FAB-vs-residual)")
    lines.append("- **Manually composed (no Python regenerator)**: fig2, ed_s4 (per-arch evidence panels)")
    lines.append("")
    (KIT / "README.md").write_text("\n".join(lines))


def main():
    KIT.mkdir(parents=True, exist_ok=True)
    print(f"building kit at {KIT}")
    for info in FIGS:
        print(f"  -> {info['slug']}")
        build_one(info)
    build_master_readme()
    print(f"\nMaster README: {KIT / 'README.md'}")
    print(f"Per-figure: {sum(1 for _ in (KIT.glob('*/README.md')))} figures indexed")


if __name__ == "__main__":
    main()
