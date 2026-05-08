# Presentation Script (English) — companion to `main.pdf` (40 frames)

> **Title.** A unified physics-informed Bayesian framework for online calibration of photonic neural networks.
> **Authors.** Fan Feng, Jaroslaw E. Prilepsky, Pedro Freire, Sergei K. Turitsyn — Aston AiPT.
> **Audience model.** Mixed: some attendees know photonic NNs, most do not. Each module begins with *what / who / why ours*; the speaker reads the **Why this** block on the slide and only then dives into specifics.
> **Time budget.** Roughly 35–40 minutes plus 5–10 minutes Q\&A.
> **Notation reminder.** \fab{} = our fabrication-informed prior. \mm{} = moment-matched isotropic prior. \noo{} = weakly informative prior. The same colour code (blue / orange / red) is used on every slide.

---

## Frame 1 — Title

> Good [morning / afternoon], thank you for the introduction.
> The work I will present today is about *deployment calibration of photonic neural networks*.
> Let me give you the punch line in one sentence: the open question in photonic AI is no longer whether light can compute — that has been settled by half a dozen *Nature* papers — the open question is **whether the photonic chip we deployed is still computing what we trained it to compute**, and how to keep it that way as the hardware drifts.

## Frame 2 — Outline and reading guide

> The deck has four parts: background and motivation; significance; methods; results.
> One thing worth flagging up front: **every module follows the same three-step structure** — the question or context, how others have approached it, and what our framework adds — so you know at every slide why we are doing what we are doing before we get into the details.

---

# Part I — Background and motivation (frames 3–8)

## Frame 3 — Why photonics for AI?

> Modern AI is bottlenecked not by arithmetic but by *moving data*.
> Neural inference is dominated by linear matrix multiplications $y = Wx$, and photonics offers *native* physical primitives — interference, resonance, wavelength multiplexing — for that operation.
> The promise people have been chasing for a decade is matrix multiplication at the speed of light, at femtojoule-per-MAC energies.

## Frame 4 — What others have shown

> Hardware demonstrations have arrived from every architectural family: coherent nanophotonic circuits in *Nature Photonics* 2017, optical convolutional accelerators in *Nature* 2021, photonic tensor cores in *Nature* 2021, on-chip silicon-photonic classifiers in *Nature* 2022.
> So the question we are asking in this paper is *not* whether photonics can compute. That is settled.
> Our question is whether the trained PNN, once embodied in imperfect hardware, **still realises the intended computation** — which is the slide's red box.

## Frame 5 — The three architectural families

> A statement about photonic AI is only credible if it works on more than one device family.
> We deliberately span three: the universal MZI mesh — Reck triangular and Clements rectangular — coming from quantum-optics, an MRR weight bank where each microring tunes one weight via its resonance shift, and the hybrid PIN that couples MZI convolution and microring nonlinearity in a single device.
> The three architectures encode parameters in *very different* physical degrees of freedom — phase shifters, ring detunings, coupler geometries — but they share one engineering constraint: **the deployed chip must stay close to the trained physical state**, and that is what we attack.

## Frame 6 — Why deployment is hard

> The reason this is hard, not just an engineering nuisance, is that a trained PNN is not stored as digital numbers — it lives as a physical operating point.
> Successful deployment means writing that state on the chip and *maintaining* it during operation.
> In practice, four physical phenomena fight against you, each on a different timescale: fabrication tolerances at deployment time, thermal cross-talk at the second-to-minute scale, slow phase drift at the minute-to-hour scale, and ageing at the hours-to-days scale — with citations on the slide for each.
> Together, this is what we call the **lab-to-deployment gap**.

## Frame 7 — What drift actually does — a Clements example

> The previous slide was conceptual. Now let me show you what drift looks like in numbers.
> On the left you see device-level transfer curves on a Clements mesh shifting away from the zero-drift reference. In the middle, the classifier confusion matrices progressively lose their diagonal as deployment windows accumulate. The right-hand panel summarises the consequence: mean uncalibrated accuracy collapses from ninety-eight percent to about thirty-four.
> The headline is: *modest device drift, severe model-level failure.*

## Frame 8 — The gap is universal

> A single-architecture, single-task collapse could be a coincidence.
> What we report instead is the same uncalibrated-vs-oracle gap on **four architectures and three task families** under one drift kernel and observation noise.
> Reconstruction RMSE rises 2.3-fold; outputs are not just noisier, they are structurally distorted. In sequential motion generation per-frame error rises from 0.006 to about 0.10. Same in classification on every primitive.
> The conclusion that drives the rest of the talk: deployment drift is a **systems-level model bottleneck**, not a per-device tolerance issue. So a *general* solution is needed.

---

# Part II — Significance: why a unified Bayesian framework (frames 9–13)

## Frame 9 — Hardware-side calibration

> Now, the field is not asleep. There are two camps that have been working on this.
> The first is hardware-side calibration: self-configuration in *Photonics Research* 2013; thermal-decoupling in *JLT* 2019; programmable-circuit feedback in *Nature Communications* 2020 and *Nature Photonics* 2024.
> These methods improve stability *for a specific platform* using dedicated sensing pathways. They are real, they are useful, and they are complementary to what we do — but they are not portable across device families.

## Frame 10 — Algorithmic / output correction

> The second camp is software-side: noise-aware training, dual adaptive training, residual or distribution-aligned correction, and architecture redesign for fault tolerance — all the way back to *Nature Communications* 2022 and as recent as 2025 papers we benchmark against.
> These methods are architecture-agnostic at the *output* level, so they port nicely.
> The limitation is fundamental: they do not see the hidden state $z_w$, so they cannot revert drift, and they have no calibrated uncertainty about what is going on inside the chip.

## Frame 11 — The unsolved inverse problem

> Both camps treat *symptoms*. Neither tells you which physical state has actually been realised in your device.
> Look at the diagram on the right: drift acts on $z_w$, the hidden state — a vector of thousands of phase shifters and ring detunings. Output correctors only ever see $y_w$, a 10-dim logit vector. We are *adding* the missing arrow on the left of the diagram.
> Bayesian inverse-problem framing is standard in geophysics and MRI, traceable back to Stuart's *Acta Numerica* 2010 review. We import that discipline.

## Frame 12 — Why Bayesian, why physics-informed

> Two questions a sceptical reviewer would ask. First, why Bayesian — why not just fit a point estimate? Because in sparse-observation regimes a generic prior leaves an underdetermined posterior with no operational use.
> Second, why physics-informed — why not just regularise the prior numerically? Because there is a body of literature in physics-informed Bayesian inverse problems — Yang's B-PINNs 2021, Spitieris 2023, Pensoneault 2024 — showing that mechanistic priors are what makes the inversion identifiable in this regime.
> What is new here is bringing those two ideas to the *deployed PNN itself* — using a prior derived from the actual fabrication geometry of each device class.

## Frame 13 — Our claim, in one sentence

> So our claim, condensed to a single sentence, is on the slide.
> We deliver three concrete things: a single inference-and-control loop that transfers across MZI mesh, MRR bank and hybrid PIN with no re-tuning; a *mechanism* that predicts which architectures benefit; and quantitative recovery up to ninety-two to ninety-seven percent of the deployment-induced loss across four architectures and three task families.
> The next ten frames are the methods that make this claim deliverable; the thirteen after that are the results.

---

# Part III — Methods (frames 14–23)

## Frame 14 — Method module 1: state-space modelling

> The first design choice. Why a state-space model?
> Because deployment is sequential — drift accumulates, observations arrive online, and control has to respond per window. A single-shot batch fit would be the wrong model.
> State-space modelling has been the standard for control-oriented inference for sixty years — Kalman 1960. Applying it to photonic deployment is what is new.
> The generative model is on the slide: AR(1) drift on $z_w$, a noisy probe-response observation, and the FAB prior at window zero. The inference object is the posterior; the output is the control update.

## Frame 15 — Method module 2: variational inference, not MCMC

> Why VI, not MCMC?
> The inference inner loop runs once per deployment window, *online*. MCMC would not finish in time.
> So we use mean-field variational inference, with a closed-form KL term and reparameterised gradients — Kingma–Welling 2014, Blei 2017, Adam optimiser Kingma–Ba 2015.
> The same inner loop is reused across all four architectures — only the forward map $h$ changes between them.

## Frame 16 — Method module 3: why a physics-informed prior

> Why physics-informed?
> Because in sparse-observation Bayesian inverse problems the prior is the *shape* of the posterior on the unidentified subspace — the directions the data does not constrain. A weakly informative prior makes a 56-dim posterior collapse; we will show that directly in Result 2.
> A moment-matched isotropic prior covers the right *size* but the wrong *shape*. The block-anisotropic FAB prior is the geometry the device physics actually imposes.
> Fortuin's 2022 ICML paper put it best: priors in deep learning are central, not optional.

## Frame 17 — Method module 4: constructing the FAB prior

> Now to the recipe. The prior must be derivable from *measured* fabrication tolerances, not assumed.
> We start with a Lumerical varFDTD or MODE-eigensolver lookup table for each device's control variable. We sample geometric tolerances by Monte Carlo. We push the samples through the table to get the control-variable distribution. We moment-match a Gaussian — wrapping on $[-\pi,\pi]$ when the spread exceeds the natural support.
> The result is the block-structured covariance on the slide: $\sigma_\theta \approx 0.10$ rad on the splitting block, $\sigma_\varphi \approx 1.81$ rad on the external phase block. Twenty-fold contrast — and that contrast turns out to matter enormously.

## Frame 18 — Method module 5: why anisotropy is load-bearing

> So why does that contrast matter?
> The splitting angles $\theta$ are physically tightly constrained — the directional couplers tolerate small geometry deviations. The external phases $\varphi$ are essentially uniform on $[-\pi,\pi]$ because the unwrapped one-sigma spread exceeds the natural support.
> FAB keeps that block contrast; the moment-matched and weakly informative controls erase it.
> The right panel of the figure shows that **every one** of fifty-one seeds gives a narrower posterior under FAB than under either flat-prior control. The block structure, not the variance scale, is what carries the work.

## Frame 19 — Method module 6: posterior to control

> The control map. Why closed-form ridge?
> Because the conjugate-Gaussian posterior on the residual displacement gives the closed-form ridge gain on the slide. We are not introducing extra hyperparameters.
> The bonus: the FAB block anisotropy automatically propagates into the gain. Tightly-constrained directions get $W \approx 0.997$ — aggressive correction. Loosely-constrained directions get $W \approx 1.000$ — essentially passed through.
> *Gain scheduling is automatic*. We do not tune it per architecture.

## Frame 20 — Method module 7: across-window relay

> The relay. Why a Kalman predict step?
> Because sequential drift means the next window's prior is *not* the same as today's posterior; it has to propagate forward.
> The Kalman predict step gives the closed form on the slide. The decay coefficients $\rho_{\mathrm{MZI}} = 0.992$ and $\rho_{\mathrm{NL}} = 0.905$ are not fitted — they are pulled directly from measured silicon-photonic correlation times in Milanizadeh 2019 and Cheng 2020.
> Diagonal-Gaussian structure is preserved across the relay, so next-window mean-field VI remains tractable. No code changes.

## Frame 21 — Method module 8: iterated EKF for the nonlinear regime

> One last methods slide. Why an iterated EKF for the motion experiment?
> Because under large drift the photonic state can enter a *cos/sin-folded* nonlinear regime, where mean-field VI traps in local minima.
> Bell 1994 showed that the iterated EKF is mathematically equivalent to a Hessian-free Gauss–Newton method. Skoglund 2015 added modern damping rules.
> We adapt this and make it matrix-free — Jacobian-vector products via forward-mode autodiff, conjugate-gradient inner solve, Levenberg–Marquardt accept/reject damping — so we never assemble the Jacobian explicitly.

## Frame 22 — Methods summary: the architecture-agnostic loop

> Putting it all together. This is the closed-loop diagram of the framework.
> Physics prior → posterior → control update → hardware drift → Kalman relay → next-window prior. Around the loop.
> Architecture-specific are only the dimension of $z$ and the forward map $h$. Everything else — the prior recipe, ELBO, shrinkage, relay — is shared. Reference implementations: \texttt{ClementsCalibrator}, \texttt{ReckCalibrator}, \texttt{MRRBankCalibrator}, \texttt{PINHybridCalibrator} — all share the same \texttt{fit\_window} interface.

## Frame 23 — Per-architecture instantiation and evaluation protocol

> The table on top is how each architecture instantiates the framework. State vector, forward map, FAB blocks loaded — three columns, three rows. Note that on MRR and PIN the FAB prior is *isotropic* across blocks; on Clements/Reck it is anisotropic. We will exploit that contrast in the mechanism analysis.
> The blue block lists the pre-registered evaluation: recovery ratio, PSNR, unitary fidelity, MPJPE; statistics with paired Wilcoxon plus Holm sequentially rejective, Bonferroni for cross-cell comparisons; and the registered confirmatory studies that the rest of the talk reports.
> *Pre-registered* is the key word: results were locked in before unblinding.

---

# Part IV — Results (frames 24–37)

## Frame 24 — Result 1: is drift architecture-specific?

> Result 1 is the foundational measurement.
> The deployment gap is not a one-off device wobble. We report uncalibrated-vs-oracle gaps under the *same* drift kernel and observation noise across all four architectures and three task families.
> Numbers on the slide: Clements classification 98 → 34 percent; PIN classification falls below oracle; reconstruction RMSE up 2.3-fold; motion error up 17–21-fold.
> Same signature on every architecture and every task. **Deployment drift is a systems-level model bottleneck, not a per-device tolerance issue** — and that is why a unified framework is needed.

## Frame 25 — Result 2 setup: identifiability test

> Before we claim task recovery, we test the more basic question: does FAB make the posterior actually identifiable?
> Standard practice in Bayesian inverse problems — Stuart 2010 — is to report posterior tightness, not just point-estimate accuracy.
> So we pre-registered three identifiability tests on a 51-seed confirmatory run, with Holm-corrected $\alpha = 0.05$ across six planned cells: a 90 percent convergence gate; per-dimension posterior entropy; RMS posterior-mean error.
> All cells share probe bank, optimiser budget and seed allocation, so any difference is attributable to the prior.

## Frame 26 — Result 2 evidence

> The evidence figure.
> Panel a, b: posterior entropy is tighter under FAB than under MM or NO. Panel c: RMS posterior-mean error is closer to ground truth. Panel d, the convergence gate: FAB passes the 90 percent gate in all six cells; the weakly-informative NO prior fails in four out of six and collapses to twelve to fifteen percent under the Kalman transition model.
> The headline: without structured prior, the 56-dim posterior often *cannot settle at all*.

## Frame 27 — Result 2 effect sizes

> Effect sizes after Holm correction.
> Posterior entropy: Cohen's $d$ minus ten point one at high SNR, minus sixteen point three at low SNR. RMS residual: $d$ from minus five point four to minus five point nine. All $p < 10^{-15}$.
> All six of six planned comparisons rejected in the predicted direction.
> One important alternative explanation we ruled out: FAB uses *fewer* optimiser steps than MM and NO, so the gain is not "FAB just iterates more". And the FAB prior's $\theta$-block coverage is 0.955 — inside the pre-registered admissibility band — so it is not a tight-prior artefact either.

## Frame 28 — Result 3 setup: cross-architecture recovery

> Result 3. Does the identifiability we just measured translate into actual task-level recovery, across architectures?
> Cross-architecture comparisons in PNN-calibration literature are rare — most papers test one device family.
> We run a 16-cell pre-registered grid: four architectures, two datasets, two task types — under the same loop, prior recipe, hyperparameters.
> The numbers: Clements classification recovers 0.92, Reck classification 0.97, Clements reconstruction 0.95. **FAB beats the unstructured prior in nine of nine non-trivial cells** under Bonferroni at $p < 10^{-3}$.

## Frame 29 — Result 3 mechanism: rank × anisotropy

> The favourite slide of the paper.
> A unified framework needs a *prediction* of where it works, not just where it has worked.
> We measure the gradient covariance $G_T$ at $z_{\mathrm{ref}}$ for each pretrained classifier and plot the FAB-vs-MM gap against the FAB block-anisotropy structure.
> All four primitives sit in a low-rank regime. Critically: rank alone does *not* predict the gap. What separates the cells is the FAB block anisotropy.
> The four anisotropic cells (Clements and Reck on both datasets) cluster at $+21.6$ pp; the four isotropic cells (MRR and PIN on both datasets) cluster at $-0.7$ pp. Welch $t$-test rejects equality at $p = 0.007$, Cohen's $d = +4.4$.
> **The structural prior wins exactly where the architecture supports a $\sigma_\theta \ll \sigma_\varphi$ contrast** — and the framework comes with a prediction of when that is.

## Frame 30 — Result 3: device-state recovery

> Task accuracy could in principle improve without recovering the device state. We must check.
> So we report unitary fidelity to the pre-deployment target.
> Random-Haar baseline is 0.063. Uncalibrated drifted is 0.04 — essentially random.
> Classification-driven calibration recovers 0.43; reconstruction-driven calibration recovers **0.88**. Welch $p = 4 \times 10^{-7}$ between the two.
> Why the gap? Reconstruction probes carry a 784-dim channel; classification probes only 10 dims. The framework converts the additional likelihood information into state-estimation gain *linearly*. We are not just patching outputs.

## Frame 31 — Result 3: posterior σ ablation

> The reviewer's question. *Is this just FAB prior plus a point estimate?*
> We isolated the role of posterior uncertainty in a paired ablation. Same prior, same drift trajectory, same controller, same probe budget. The only thing changed is per-window adaptive probe selection — we replace it with a fixed pre-registered probe bank.
> Bayesian arm: 66.6 percent, recovery 0.90. MAP arm: 57.1 percent, recovery 0.64.
> Paired Wilcoxon $p = 3.9 \times 10^{-3}$, Cohen's $d = +1.62$.
> The posterior $\sigma$ is *load-bearing*. It is what drives the per-window Fisher-information probe selection that closes the last quarter of the gap. Bayesian here is not decorative.

## Frame 32 — Result 3: vs software baselines

> The other reviewer question. *Why not just train a regression on outputs?*
> We benchmark against two strong, architecture-agnostic competitors that share drift trajectory and probe budget with the FAB arm: closed-form ridge regression with $D{+}1$ parameters per logit, and a residual MLP corrector.
> At deployment-realistic probe budgets — that is, $K \le 10$ — FAB beats them by **17 to 86 percentage points**, paired Wilcoxon $p < 10^{-3}$, Cohen's $d > 2.5$. Even at the saturated $K = 46$ on the Reck cell, FAB wins by 22 pp.
> And on the small-denominator MNIST cell, FAB's posterior correctly *refrains* from over-correcting — exactly what the rank-and-anisotropy mechanism predicts. Ridge looks like it wins there but is overfitting on a near-zero gap.

## Frame 33 — Result 4: drift-severity sweep

> Result 4. Robustness across drift severity.
> Real deployments span orders of magnitude in drift rate; a framework that wins only at one $\sigma$ is not useful.
> We sweep $\sigma_{\theta,\mathrm{step}}$ over five values and probe-pool $P$ over five values.
> The drift sweep is an inverted U. Below 0.010 rad/window even the unstructured prior recovers — the drift is too small to matter. The peak is at our pre-registered 0.020 rad/window with $\Delta = +26.5$ pp. Above 0.040 rad/window the per-window correction budget is exceeded and everything collapses.
> The probe-pool sweep is *flat*: gap stays in 19–29 pp across $P$ from 50 to 1000. The greedy probe selector saturates the relevant subspace at small $P$; the FAB advantage is therefore a structural property of the architecture, not a knob the protocol can move.

## Frame 34 — Result 4: scale-up and AR(1)

> Two reviewer concerns. The result might be an $N = 16$ artefact, or Brownian drift might be too kind to FAB.
> We pretrained a 25-mode Clements classifier — five-by-five DCT-2D — and re-ran the test. The FAB-MM gap is $+28.2$ pp, statistically indistinguishable from the $N=16$ baseline. The late-window plateau is *strictly larger* than $N = 16$, $p = 0.01$. Worth noting: the moment-matched MM prior over-regularises at the larger mesh, so the unstructured NO arm overtakes it.
> We then replaced Brownian drift with an AR(1) auto-correlated kernel at matched stationary variance. The gap *grows* to $+42.8$ pp. **Auto-correlated drift makes the FAB advantage larger, not smaller** — exactly as the structured-prior story would predict.

## Frame 35 — Result 4: chip-realistic projection

> One last robustness slide. Where does our reported gap sit relative to *real* silicon-photonic chips?
> Bandyopadhyay 2024 reports 0.010 rad cumulative drift over fifty windows; Milanizadeh 2019 reports 0.050 rad; Cheng 2020 extrapolates 0.092 rad. Our pre-registered 0.140 rad is **1.5 to 14 times more aggressive** than these.
> Projecting our $\sigma$-sweep onto each published rate by log-$\sigma$ interpolation: at the Cheng rate FAB recovers to 0.69 — within two percentage points of oracle. At the Milanizadeh rate the FAB-MM gap is no longer statistically significant.
> *Our reported gap is a stress test* beyond what current chips impose — at chip-realistic rates, the framework essentially closes the deployment gap.

## Frame 36 — Result 5: motion W = 50

> Result 5. Static drift was the easy case. Now sequential drift, where errors accumulate over time and you cannot revisit earlier observations.
> We deploy the framework on the Yan-2018 autoregressive pose-generation network on three MSR-Action3D archetypes — *high arm wave*, *forward punch*, *side kick* — five seeds each, 50 deployment windows.
> All three pre-registered tests pass at the pooled level: prediction-recovery is $+0.383$ with bootstrap CI safely above the registered threshold of 0.30; motion-recovery at the deepest window is $+0.548$; per-action Cohen's $d$ ranges 1.0–3.4.
> The crucial property is **no late-window collapse**: pooled motion-recovery stays at $+0.53 \pm 0.03$ for windows 5 through 49. The cal-vs-oracle MPJPE slope is 2.5 times smaller than uncal-vs-oracle.

## Frame 37 — Result 5: K = 5 wins, K = 10 loses

> A counter-intuitive ablation worth a slide.
> We swept the Gauss–Newton outer iteration count $K_{\mathrm{GN}}$ over three, five, seven and ten. The first three form a flat plateau in pooled prediction-recovery; only $K_{\mathrm{GN}} = 10$ drops significantly.
> The mechanism is paradoxical: $K_{\mathrm{GN}} = 10$ achieves *better* probe-likelihood fit but *worse* motion outcome. In the cos/sin-folded nonlinear regime, over-iteration trades probe-detected directions against motion-relevant ones.
> The Levenberg–Marquardt damping prevents catastrophic divergence, but it cannot recover the lost motion subspace once the iterate has departed the linearisation's basin of validity. Five iterations is the sweet spot.

---

# Part V — Discussion and conclusion (frames 38–40)

## Frame 38 — Mechanism summary and information ceiling

> What I want you to take away from the discussion.
> The mechanism reduces to one decision rule: physics-informed priors help when **rank-restricted task gradient × prior block anisotropy** are *both* present. Both ingredients required; cell-level Welch $t$ on eight cells is $p = 7 \times 10^{-3}$, Cohen's $d = +4.4$.
> The recovery ceiling is set by the task likelihood's information content — a property of the deployment cell, not of the optimiser. On small-gap cells FAB correctly refrains from over-correcting.
> Two open routes beyond the ceiling: joint multi-task calibration on the same chip (more independent likelihoods), and Fisher-information probe design (geometric prior–likelihood alignment). Both are problem-definition changes, not optimiser tweaks.

## Frame 39 — Conclusion and boundaries

> The conclusion in three bullets is on the slide. Deployment calibration of PNNs is best framed as sequential Bayesian state inference under a fabrication-informed prior. One inference-and-control loop transfers across MZI mesh, MRR bank, hybrid PIN. The advantage is *structural*, not numerical.
> But — and this is the discipline I want to emphasise — we declare the boundaries upfront, in the red box. Drift beyond the per-window correction budget; non-stationary aging without minute-cadence measurement infrastructure; cross-platform numerical re-derivation; wafer-level closed loop on physical hardware; scaling to $N \gtrsim 64$ as a posterior-fidelity question.
> These are scientific frontiers, not pipeline gaps. We do not paper over them.
> The bigger picture: practical photonic AI depends not only on fast optical compute, but on **principled inference over the physical state** of deployed analogue hardware. Reliability, not throughput, is the next bottleneck.

## Frame 40 — Acknowledgments and references

> Thanks to the Aston Institute of Photonic Technologies, the HPC service, Ansys/Lumerical academic licence, and the EU Horizon Europe MSCA "Postdigital Plus" doctoral network.
> The reference list on the right is grouped by theme.
> Thank you very much. Happy to take questions.

---

# Speaker logistics

| Section | Frames | Suggested time |
|---|---|---|
| Background and motivation | 3–8 | 6 min |
| Significance | 9–13 | 4 min |
| Methods | 14–23 | 11 min |
| Results | 24–37 | 14 min |
| Discussion / conclusion | 38–40 | 4 min |
| **Total speaking** | | **~39 min** |

# Anticipated Q&A — short answers

1. *"Is the Bayesian framework actually doing more than the FAB prior alone?"*
   See frame 31 (MAP ablation): same prior + point estimate loses 9.5 pp at $K = 46$.
2. *"Why not just regress on outputs?"*
   See frame 32: at $K \le 10$ FAB wins by 17–86 pp; even saturated $K = 46$, FAB wins by 22 pp on Reck.
3. *"How does this scale to $N \gtrsim 64$?"*
   See frames 34 (N = 25 already validates) and 39 (declared boundary: posterior-fidelity is the open question).
4. *"How realistic is your drift rate?"*
   See frame 35: our rate is 1.5–14× more aggressive than published silicon-photonic measurements; framework essentially closes the gap at chip-realistic rates.
5. *"Why MRR and PIN do not benefit — is that a counter-example?"*
   See frame 29: the rank-and-anisotropy mechanism *predicts* they should not benefit, because their FAB priors are isotropic. So the absence of a gap *confirms* the mechanism, not refutes it.
6. *"Is the prior just over-tight?"*
   See frame 27: FAB's $\theta$-block coverage is 0.955 — inside the pre-registered admissibility band. Not a tight-prior artefact.
7. *"Have you actually run on hardware?"*
   See frame 39: validation campaign in preparation, declared boundary, not claim.
