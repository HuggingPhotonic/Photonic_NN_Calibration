# PIN motion-generation pilot — paper §2.5

> Subsection title (locked):
> *Sequential calibration tracks dynamic drift over 50 deployment windows*

## Required remote data

The §2.5 figures consume per-seed JSONs cached locally under `_remote_data/`:

| Subdirectory | Size | Purpose |
|---|---:|---|
| `_remote_data/pin_motion_v2_section25_W50/` | 1.6 MB | Fig. 7 W=50 trajectory + recovery panels |
| `_remote_data/pin_motion_v2_eps_scan/` | 900 KB | ε-robustness Extended Data Fig. |
| `_remote_data/pin_motion_v2_K_sweep/` | 900 KB | K_GN ablation panel |

These are small enough that fetching all of them costs <5 MB total:

```bash
bash scripts/fetch_remote_data.sh pin_motion_v2_section25_W50
bash scripts/fetch_remote_data.sh pin_motion_v2_eps_scan
bash scripts/fetch_remote_data.sh pin_motion_v2_K_sweep
```

## Fig. 7 W=50 trajectory

The 4-panel W=50 trajectory figure (per-window MPJPE / FID / diversity / pooled recovery) is regenerated from the cached per-seed JSONs by:

```bash
PYTHONPATH=. python experiments/pin_motion_pilot/_plot_w50_trajectory.py
```

Inputs: `_remote_data/pin_motion_v2_section25_W50/seed_*_act_*_eps_20_W_50.json` (30 files, 3 actions × 10 seeds; produced by Nandi jobs 30880 + 31151).
Outputs: `z_paper_writing/figures/section25_w50_trajectory.{pdf,png}`.

The pooling convention is: per-window mean ± s.d. across all 30 runs (the 5-seed original plus the pre-registered 5-seed N=10 extension). Recovery fraction $r_\mathrm{pred}(w)$ is computed per-run-per-window before pooling, so the band visualises run-to-run variability rather than a single ratio of pooled means. The plateau-band annotation reports the mean ± s.d.\ of $r_\mathrm{pred}(w)$ over $w\in[5, 49]$.

Primary dynamic-task experiment for the Bayesian-calibration paper:
PIN motion generation on MSR-Action3D, reusing the Yan 2025
`OpticalConvNetwork(6)` architecture and per-action checkpoints from
`/Users/fans/code/PIN_code/pose_generate`.

## Stage gating

| Stage | Artifact | Gate | Status |
|-------|----------|------|--------|
| 0a    | `stage0a_yan_smoke.py` — unmodified Yan forward, record reference FID/KID | FID at iter=3 byte-for-byte matches verbatim Yan `generate.py` (see `verify_yan_generate.py`, 2026-04-25) | **PASS** (FID=6.710 ≡ Yan body 6.709909, 2026-04-23 / verified 2026-04-25) |
| 0b    | `stage0b_parity.py` — same pipeline but every `model(x)` is replaced by `pin_motion_flat_forward(model, z_ref, x, spec)` | `|FID_0b − FID_0a| / FID_0a ≤ 0.05` | **PASS** (FID=6.710, bit-exact, 2026-04-23) |
| 1     | *(next)* `stage1_single_window.py` — drive `window_loop.run_window_loop` one window under AR(1) drift with IEKF posterior | post.std sane, MPJPE monotone in drift scale, probe-basis α_cross reported | TODO |
| 2     | *(next)* `stage2_main.py` — K-sweep × drift-scale sweep, seeds≥5, on Aston Nandi | statistically significant gap: cal vs uncal FID/MPJPE | TODO |

## Stage 0 baseline

```
action_num = 1
iter       = 3          # iterative refinement passes (Yan's generate.py loop)
length     = 200        # middle frames
frames     = 8          # 4 past + 4 future context window per sample
seed       = 10835      # matches Yan's generate.py seed
device     = cpu
```

Result: **FID = 6.710, KID_mean = 0.00165, diversity = 3.960,
refine ≈ 9 s (CPU, torch 2.9).**

**Paper benchmark check (audited 2026-04-25):** the earlier stage0a
gate cited "Supp Fig 18: FID ≈ 8.4". This claim was *not* verifiable
against Yan's released code or repo. Running Yan's `generate.py`
verbatim (with `.cuda()` no-op and `cv2` stub for CPU) produces
**FID = 6.709909** at action=1 ckpt=99 iter=3 seed=10835 — identical
to ours within floating-point noise (`verify_yan_generate.py`). The
"8.4" reference is treated as a phantom claim and dropped; our
pipeline is the authoritative reproduction of Yan's code.

**Audit results** (`audit_base_model.py`, 2026-04-25, 22 configs in 12 min):
- ITER trajectory: iter=0→1 dramatic drop (34.7→5.7); iter=1..4 plateau in 5.7–7.1
- CONVERGENCE: ckpt 49 (6.04) → 79 (6.30) → 99 (6.71) — released ckpt 99 is
  ~10 % above ckpt 49 (mild over-train); using ckpt 99 unchanged for
  PREREG hygiene
- SEED VARIANCE: N=10 seeds [10835..10844], FID = 5.30 ± 0.63 (CV 12 %).
  seed=10835 is at the 100th percentile (worst); §11.8/§11.9 use 10835
  by Yan-protocol convention
- MULTI-ACTION: action 1=6.71 / 5=5.45 / 10=7.52 / 15=3.08 — large
  inter-action variance; §11.8/§11.9 single-action results need
  multi-action confirmation (planned in PREREG §11.11)

## Parameterized forward

`src/tasks/generation/pin_motion_forward.py` exports

```python
build_pin_motion_spec(model)            -> PINMotionLatentSpec
pin_motion_pack(model, spec)            -> z_ref : Tensor[n_total]
pin_motion_unpack(z, spec, model=...)   -> {param_name: tensor}
pin_motion_flat_forward(model, z, x, spec, *, detune_nl=None) -> y
```

Latent layout for `OpticalConvNetwork(6)`:

```
n_mzi   = 10 080   (kernel1_1, kernel1_2, kernel2_1, kernel2_2 over 15 PIN layers)
n_nl    =  1 008   (nl_coef_in, nl_coef_out over 15 PIN layers)
n_total = 11 088   (90 parameter tensors)
```

`detune_nl=None` ⇒ parity mode; non-zero detune is the Stage 1+ Bayesian
calibration handle (additive shift on `nl_coef_in/out` before Yan's
internal `sigmoid(·)`).

## Env quirks handled inside `_prepare_yan_import_env`

- Yan's `train.py` top-level `import cv2` — stubbed with an empty
  `types.ModuleType`.
- Yan's `model/conv_nl_opt.py:132-133` hardcodes `.cuda()` on helper
  tensors — `torch.Tensor.cuda` / `torch.nn.Module.cuda` are monkey-patched
  to no-ops when CUDA is unavailable, so tensors stay on CPU.
- `os.chdir(YAN_REPO)` — Yan's dataset loaders use relative paths like
  `./data/processed` and `./ckpt_classification/199.pt`.

## Reproduction

```bash
cd /Users/fans/code/.claude/worktrees/clean-methodology
python experiments/pin_motion_pilot/stage0a_yan_smoke.py --action 1 --iter 3
python experiments/pin_motion_pilot/stage0b_parity.py   --action 1 --iter 3
```

Reports land in `logs/pin_motion_pilot/stage0{a,b}_action{N}_iter{K}.json`.
