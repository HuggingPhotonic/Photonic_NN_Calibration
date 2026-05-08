"""Generate 6-condition w=50 mirror set: 3σ × 2 transition at 50 windows, 5 seeds each.

Fills the 2×3 factorial grid at w=50 that we already have at w=30 (C3/C5/C6 + C2).

Conditions:
  D1 PHY  σ=0.030 w=50  — mild drift, long horizon
  D2 PHY  σ=0.050 w=50  — headline 50w (mirrors C4)
  D3 PHY  σ=0.080 w=50  — heavy drift, long horizon
  D4 FROZ σ=0.030 w=50  — FROZ mild drift
  D5 FROZ σ=0.050 w=50  — FROZ headline 50w
  D6 FROZ σ=0.080 w=50  — FROZ heavy drift
"""
from pathlib import Path
import yaml

base = Path(__file__).parent.parent / "config_abl4_phy_off150_3seed.yaml"
out_dir = Path(__file__).parent
template = yaml.safe_load(base.read_text())

template["seeds"] = {"start": 0, "end": 5}

CONDITIONS = [
    ("D1_phy_w50_s030",  dict(transition="physics_relay", sigma_step=0.030)),
    ("D2_phy_w50_s050",  dict(transition="physics_relay", sigma_step=0.050)),
    ("D3_phy_w50_s080",  dict(transition="physics_relay", sigma_step=0.080)),
    ("D4_froz_w50_s030", dict(transition="frozen",        sigma_step=0.030)),
    ("D5_froz_w50_s050", dict(transition="frozen",        sigma_step=0.050)),
    ("D6_froz_w50_s080", dict(transition="frozen",        sigma_step=0.080)),
]

for name, p in CONDITIONS:
    cfg = yaml.safe_load(yaml.safe_dump(template))
    cfg["prior"]["transition"] = p["transition"]
    cfg["drift"]["n_windows"] = 50
    cfg["drift"]["theta_step_std_rad"] = p["sigma_step"]
    cfg["output_dir"] = f"outputs/mrr_nandi_abl/{name}"
    fp = out_dir / f"{name}.yaml"
    fp.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"wrote {fp}")
