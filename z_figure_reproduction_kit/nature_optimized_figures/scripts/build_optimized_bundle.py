#!/usr/bin/env python3
"""Build a Nature-style optimized figure bundle from the reproduction kit.

The reproduction kit already contains the audited data-derived renders.  This
builder creates a clean submission/review bundle in one new folder, with stable
Nature-style filenames, vector-first formats where available, PNG previews, a
contact sheet, and a machine-readable manifest.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cairosvg
from PIL import Image, ImageDraw


THIS = Path(__file__).resolve()
OUT_ROOT = THIS.parents[1]
KIT_ROOT = THIS.parents[2]
REPO_ROOT = KIT_ROOT.parent

NATURE_PAGE_WIDE_PT = 9.7 * 72.0
NATURE_MAX_HEIGHT_PT = 9.0 * 72.0
MANUAL_REVIEW_ONLY = {
    "Fig1",
    "Fig2",
    "ExtendedDataFig4a",
    "ExtendedDataFig4b",
    "ExtendedDataFig4c",
    "ExtendedDataFig4d",
}


@dataclass(frozen=True)
class FigureSpec:
    name: str
    group: str
    slug: str
    claim: str
    sources: tuple[tuple[str, str], ...]
    note: str = ""


FIGURES: tuple[FigureSpec, ...] = (
    FigureSpec(
        "Fig1",
        "main",
        "overview",
        "Deployment drift motivates a fabrication-informed closed-loop Bayesian calibration framework.",
        (
            ("pdf", "z_paper_writing/figures/fig1/FIG1_overview.pdf"),
            ("png", "z_paper_writing/figures/fig1/FIG1_overview.png"),
            ("pdf", "z_figure_reproduction_kit/fig1_overview/output/FIG1_overview.pdf"),
        ),
        "schematic-led composite; PDF source retained as the highest-fidelity available render",
    ),
    FigureSpec(
        "Fig2",
        "main",
        "deployment_gap",
        "Uncalibrated deployment drift causes recurring failure signatures across classification, reconstruction and motion generation.",
        (("pdf", "z_paper_writing/figures/fig1/FIG2.pdf"),),
        "manual composite; no single generator exists in the kit",
    ),
    FigureSpec(
        "Fig3",
        "main",
        "identifiability",
        "The FAB prior makes the posterior identifiable on the Clements mesh while controls fail in low-information regimes.",
        (
            ("pdf", "z_paper_writing/figures/fig_c4_s22_identifiability.pdf"),
            ("png", "z_paper_writing/figures/fig_c4_s22_identifiability.png"),
        ),
    ),
    FigureSpec(
        "Fig4",
        "main",
        "cross_arch_fashion",
        "The calibration loop recovers most Fashion-MNIST deployment loss across four photonic primitives.",
        (
            ("svg", "experiments/figures/section23_unified_recovery_fashion.svg"),
            ("png", "experiments/figures/section23_unified_recovery_fashion.png"),
            ("png", "z_paper_writing/figures/section23_unified_recovery_fashion.png"),
            ("png", "z_figure_reproduction_kit/fig4_cross_arch_recovery/output/section23_unified_recovery_fashion.png"),
        ),
        "SVG-first export; PDF derived from SVG for a complete review bundle",
    ),
    FigureSpec(
        "Fig5",
        "main",
        "rank_anisotropy",
        "FAB anisotropy helps when prior high-variance directions align with the unidentified subspace.",
        (
            ("svg", "experiments/figures/section23_rank_vs_fabweak_correlation.svg"),
            ("png", "z_paper_writing/figures/section23_rank_vs_fabweak_correlation.png"),
        ),
        "compact mechanism summary with legend and statistical banner outside the data area",
    ),
    FigureSpec(
        "Fig6",
        "main",
        "stability",
        "The FAB-vs-MM advantage is stable to drift severity, probe density and realistic drift-rate comparisons.",
        (
            ("svg", "experiments/figures/section23_stability.svg"),
            ("png", "z_paper_writing/figures/section23_stability.png"),
        ),
        "SVG-first export; PDF derived from SVG for a complete review bundle",
    ),
    FigureSpec(
        "Fig7",
        "main",
        "w50_motion",
        "IEKS calibration maintains pooled motion recovery across 50 dynamic-drift windows.",
        (
            ("pdf", "z_paper_writing/figures/section25_w50_trajectory.pdf"),
            ("png", "z_paper_writing/figures/section25_w50_trajectory.png"),
        ),
    ),
    FigureSpec(
        "Fig8",
        "main",
        "vi_ieks_diagnostic",
        "The nonlinearity-ratio diagnostic separates VI-safe static drift from IEKS-required dynamic drift.",
        (
            ("pdf", "z_paper_writing/figures/vi_ieks_diagnostic.pdf"),
            ("png", "z_paper_writing/figures/vi_ieks_diagnostic.png"),
        ),
    ),
    FigureSpec(
        "ExtendedDataFig1",
        "extended",
        "fab_prior_derivation",
        "Device-physics lookup tables induce the block-structured FAB prior used by the calibration loop.",
        (
            ("pdf", "z_paper_writing/figures/fig_c4_prior_derivation.pdf"),
            ("png", "z_paper_writing/figures/fig_c4_prior_derivation.png"),
        ),
    ),
    FigureSpec(
        "ExtendedDataFig2",
        "extended",
        "prior_intuition",
        "The FAB, MM and WEAK priors differ in block scale and seed-level posterior width.",
        (
            ("pdf", "z_paper_writing/figures/fig_c4_s22_intuition.pdf"),
            ("png", "z_paper_writing/figures/fig_c4_s22_intuition.png"),
        ),
    ),
    FigureSpec(
        "ExtendedDataFig3",
        "extended",
        "optimizer_steps",
        "The FAB prior reaches the VI stopping criterion with fewer optimizer steps than controls.",
        (
            ("pdf", "z_paper_writing/figures/fig_c4_s22_steps.pdf"),
            ("png", "z_paper_writing/figures/fig_c4_s22_steps.png"),
        ),
    ),
    FigureSpec(
        "ExtendedDataFig4a",
        "extended",
        "per_arch_gap_mrr",
        "MRR-bank classification shows the same uncalibrated drift signature as Fig. 2.",
        (("pdf", "z_paper_writing/figures/ed_per_arch_a.pdf"),),
        "manual panel from curated primitive-response and confusion-matrix assets",
    ),
    FigureSpec(
        "ExtendedDataFig4b",
        "extended",
        "per_arch_gap_pin_class",
        "PIN classification shows simultaneous primitive-response and confusion-matrix drift.",
        (("pdf", "z_paper_writing/figures/ed_per_arch_b.pdf"),),
        "manual panel from curated primitive-response and confusion-matrix assets",
    ),
    FigureSpec(
        "ExtendedDataFig4c",
        "extended",
        "per_arch_gap_recon",
        "MRR/Reck reconstruction drift distorts image structure and device-transfer curves.",
        (("pdf", "z_paper_writing/figures/ed_per_arch_c.pdf"),),
        "manual panel from curated reconstruction and transfer-curve assets",
    ),
    FigureSpec(
        "ExtendedDataFig4d",
        "extended",
        "per_arch_gap_pin_motion",
        "PIN motion-generation primitive responses separate from the zero-drift reference.",
        (("pdf", "z_paper_writing/figures/ed_per_arch_d.pdf"),),
        "manual panel from curated primitive-response assets",
    ),
    FigureSpec(
        "ExtendedDataFig5",
        "extended",
        "memristive_k_sweep",
        "The information-budget scaling sanity check shows the structured prior matters most when probes are scarce.",
        (
            ("pdf", "z_paper_writing/figures/memristive_K_sweep.pdf"),
            ("png", "z_paper_writing/figures/memristive_K_sweep.png"),
        ),
    ),
    FigureSpec(
        "ExtendedDataFig6",
        "extended",
        "cross_arch_mnist",
        "The cross-architecture recovery ordering replicates on MNIST with smaller absolute gaps.",
        (
            ("svg", "experiments/figures/section23_unified_recovery_mnist.svg"),
            ("png", "experiments/figures/section23_unified_recovery_mnist.png"),
            ("png", "z_paper_writing/figures/section23_unified_recovery_mnist.png"),
            ("png", "z_figure_reproduction_kit/ed_fig_s6_cross_arch_mnist/output/section23_unified_recovery_mnist.png"),
        ),
        "SVG-first export; PDF derived from SVG for a complete review bundle",
    ),
    FigureSpec(
        "ExtendedDataFig7",
        "extended",
        "n25_scaling",
        "The FAB-vs-MM advantage holds when the Clements mesh increases from 16 to 25 modes.",
        (
            ("pdf", "z_paper_writing/figures/clem_n25_fab_weak_acc_trajectory.pdf"),
            ("png", "z_paper_writing/figures/clem_n25_fab_weak_acc_trajectory.png"),
        ),
    ),
    FigureSpec(
        "ExtendedDataFig8",
        "extended",
        "kgn_mechanism",
        "Over-iterating Gauss-Newton improves probe fit but worsens motion-relevant state recovery.",
        (
            ("pdf", "z_paper_writing/figures/section25_K_mechanism.pdf"),
            ("png", "z_paper_writing/figures/section25_K_mechanism.png"),
        ),
    ),
    FigureSpec(
        "ExtendedDataFig9",
        "extended",
        "eps_scan",
        "Motion-recovery remains above the pre-registered threshold across the drift-scale sweep.",
        (
            ("pdf", "z_paper_writing/figures/section25_eps_scan.pdf"),
            ("png", "z_paper_writing/figures/section25_eps_scan.png"),
        ),
    ),
    FigureSpec(
        "ExtendedDataFig10",
        "extended",
        "software_correctors",
        "Bayesian state inference dominates output-only correctors at deployment-realistic probe budgets.",
        (
            ("pdf", "z_paper_writing/figures/fab_vs_residual_K_sweep.pdf"),
            ("png", "z_paper_writing/figures/fab_vs_residual_K_sweep.png"),
        ),
    ),
)


def _resolve(rel: str) -> Path:
    p = REPO_ROOT / rel
    if p.exists():
        return p
    p = KIT_ROOT / rel
    if p.exists():
        return p
    return REPO_ROOT / rel


def _copy_first(spec: FigureSpec, fmt: str, dest: Path) -> Path | None:
    for source_fmt, rel in spec.sources:
        if source_fmt != fmt:
            continue
        src = _resolve(rel)
        if src.exists():
            shutil.copy2(src, dest)
            return src
    return None


def _pdf_to_png(pdf: Path, png: Path) -> None:
    prefix = png.with_suffix("")
    subprocess.run(
        ["pdftoppm", "-png", "-singlefile", "-r", "220", str(pdf), str(prefix)],
        check=True,
    )


def _pdf_page_size(pdf: Path) -> tuple[float, float] | None:
    proc = subprocess.run(
        ["pdfinfo", str(pdf)],
        check=True,
        capture_output=True,
        text=True,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("Page size:"):
            bits = line.split(":", 1)[1].strip().split()
            return float(bits[0]), float(bits[2])
    return None


def _fit_pdf_to_nature_box(pdf: Path) -> str:
    """Down-scale PDFs only when they exceed Nature page-wide bounds."""
    size = _pdf_page_size(pdf)
    if size is None:
        return "size_unknown"
    width, height = size
    if width <= NATURE_PAGE_WIDE_PT and height <= NATURE_MAX_HEIGHT_PT:
        return "size_ok"

    scale = min(NATURE_PAGE_WIDE_PT / width, NATURE_MAX_HEIGHT_PT / height)
    target_width = width * scale
    target_height = height * scale

    tmp = pdf.with_suffix(".nature-fit.pdf")
    subprocess.run(
        [
            "gs",
            "-q",
            "-dNOPAUSE",
            "-dBATCH",
            "-sDEVICE=pdfwrite",
            "-dCompatibilityLevel=1.7",
            "-dPDFSETTINGS=/prepress",
            "-dAutoRotatePages=/None",
            f"-dDEVICEWIDTHPOINTS={target_width:.3f}",
            f"-dDEVICEHEIGHTPOINTS={target_height:.3f}",
            "-dFIXEDMEDIA",
            "-dPDFFitPage",
            f"-sOutputFile={tmp}",
            str(pdf),
        ],
        check=True,
    )
    tmp.replace(pdf)
    new_size = _pdf_page_size(pdf)
    if new_size:
        return f"nature_fit_from_{width:.1f}x{height:.1f}_pt_to_{new_size[0]:.1f}x{new_size[1]:.1f}_pt"
    return f"nature_fit_from_{width:.1f}x{height:.1f}_pt"


def _ensure_png_from_any(pdf: Path, svg: Path, png: Path) -> str:
    if png.exists():
        return "source"
    if pdf.exists():
        _pdf_to_png(pdf, png)
        return "rasterized_from_pdf"
    if svg.exists():
        cairosvg.svg2png(url=str(svg), write_to=str(png), output_width=1800)
        return "rasterized_from_svg"
    raise FileNotFoundError(f"no PDF/SVG source for preview {png}")


def _ensure_pdf_from_svg_or_png(svg: Path, png: Path, pdf: Path) -> str:
    if pdf.exists():
        return "source"
    if svg.exists():
        cairosvg.svg2pdf(url=str(svg), write_to=str(pdf))
        return "converted_from_svg"
    if png.exists():
        im = Image.open(png).convert("RGB")
        im.save(pdf, "PDF", resolution=300.0)
        return "wrapped_from_png"
    raise FileNotFoundError(f"no SVG/PNG source for PDF {pdf}")


def _write_contact_sheet(previews: list[tuple[str, Path]]) -> None:
    tiles: list[Image.Image] = []
    for label, path in previews:
        im = Image.open(path).convert("RGB")
        im.thumbnail((620, 380), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (660, 450), "white")
        tile.paste(im, ((660 - im.width) // 2, 28))
        draw = ImageDraw.Draw(tile)
        draw.text((18, 410), label, fill=(20, 20, 20))
        tiles.append(tile)

    cols = 2
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 660, rows * 450), (242, 242, 242))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % cols) * 660, (i // cols) * 450))
    sheet.save(OUT_ROOT / "contact_sheet.png", quality=95)


def main() -> None:
    bundle_dir = OUT_ROOT / "bundle"
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True)

    manifest: list[dict[str, object]] = []
    previews: list[tuple[str, Path]] = []

    for spec in FIGURES:
        fig_dir = bundle_dir / spec.group / f"{spec.name}_{spec.slug}"
        fig_dir.mkdir(parents=True, exist_ok=True)
        base = fig_dir / spec.name
        pdf = base.with_suffix(".pdf")
        svg = base.with_suffix(".svg")
        png = base.with_suffix(".png")

        used_sources: dict[str, str] = {}
        for fmt, dest in (("pdf", pdf), ("svg", svg), ("png", png)):
            src = _copy_first(spec, fmt, dest)
            if src:
                used_sources[fmt] = str(src.relative_to(REPO_ROOT))

        pdf_status = _ensure_pdf_from_svg_or_png(svg, png, pdf)
        if spec.name in MANUAL_REVIEW_ONLY:
            size_status = "manual_review_only_no_resize"
        else:
            size_status = _fit_pdf_to_nature_box(pdf)
        png_status = _ensure_png_from_any(pdf, svg, png)
        previews.append((spec.name, png))

        (fig_dir / "README.md").write_text(
            "\n".join(
                [
                    f"# {spec.name}: {spec.slug}",
                    "",
                    f"**Claim.** {spec.claim}",
                    "",
                    f"**Group.** {spec.group}",
                    "",
                    f"**QA note.** {spec.note or 'data-derived render from the paper figure generator'}",
                    "",
                    "## Files",
                    f"- `{pdf.name}`",
                    f"- `{png.name}`",
                    *([f"- `{svg.name}`"] if svg.exists() else []),
                    "",
                    "## Source Formats",
                    *[
                        f"- {fmt}: `{src}`"
                        for fmt, src in sorted(used_sources.items())
                    ],
                    "",
                    f"PDF status: `{pdf_status}`",
                    f"PDF size status: `{size_status}`",
                    f"PNG status: `{png_status}`",
                    "",
                ]
            ),
            encoding="utf-8",
        )

        manifest.append(
            {
                "name": spec.name,
                "group": spec.group,
                "slug": spec.slug,
                "claim": spec.claim,
                "note": spec.note,
                "files": {
                    "pdf": str(pdf.relative_to(OUT_ROOT)),
                    "png": str(png.relative_to(OUT_ROOT)),
                    **({"svg": str(svg.relative_to(OUT_ROOT))} if svg.exists() else {}),
                },
                "source_formats": used_sources,
                "pdf_status": pdf_status,
                "pdf_size_status": size_status,
                "png_status": png_status,
            }
        )

    (OUT_ROOT / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_contact_sheet(previews)
    print(f"wrote {bundle_dir}")
    print(f"wrote {OUT_ROOT / 'manifest.json'}")
    print(f"wrote {OUT_ROOT / 'contact_sheet.png'}")


if __name__ == "__main__":
    main()
