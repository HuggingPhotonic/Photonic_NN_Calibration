"""Generate 6-condition Nandi ablation configs from the abl4 PHY template.

Conditions:
  C1  PHY  σ=0.05 w=10  off=0.15  — original-ask baseline
  C2  PHY  σ=0.05 w=30  off=0.15  — headline (matches local 3-seed)
  C3  FROZ σ=0.05 w=30  off=0.15  — headline contrast
  C4  PHY  σ=0.05 w=50  off=0.15  — long-horizon stress
  C5  PHY  σ=0.030 w=30 off=0.15  — mild drift
  C6  PHY  σ=0.080 w=30 off=0.15  — heavy drift

Each config has seeds.start=0 / seeds.end=5 → 5 seeds × 6 conditions = 30 (cond, seed) jobs.
"""
from pathlib import Path
import yaml

base = Path(__file__).parent.parent / "config_abl4_phy_off150_3seed.yaml"
out_dir = Path(__file__).parent
template = yaml.safe_load(base.read_text())

# 5 seeds for paper figures
template["seeds"] = {"start": 0, "end": 5}

CONDITIONS = [
    ("C1_phy_w10_s050",  dict(transition="physics_relay", n_windows=10, sigma_step=0.05)),
    ("C2_phy_w30_s050",  dict(transition="physics_relay", n_windows=30, sigma_step=0.05)),
    ("C3_froz_w30_s050", dict(transition="frozen",        n_windows=30, sigma_step=0.05)),
    ("C4_phy_w50_s050",  dict(transition="physics_relay", n_windows=50, sigma_step=0.05)),
    ("C5_phy_w30_s030",  dict(transition="physics_relay", n_windows=30, sigma_step=0.030)),
    ("C6_phy_w30_s080",  dict(transition="physics_relay", n_windows=30, sigma_step=0.080)),
]

for name, p in CONDITIONS:
    cfg = yaml.safe_load(yaml.safe_dump(template))
    cfg["prior"]["transition"] = p["transition"]
    cfg["drift"]["n_windows"] = p["n_windows"]
    cfg["drift"]["theta_step_std_rad"] = p["sigma_step"]
    cfg["output_dir"] = f"outputs/mrr_nandi_abl/{name}"
    fp = out_dir / f"{name}.yaml"
    fp.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"wrote {fp}")
