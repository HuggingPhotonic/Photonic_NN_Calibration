# Section-by-Section Plain-Language Walkthrough of the Paper

> Paper: *Physics-informed Bayesian calibration of photonic neural networks under hardware deployment drift*
>
> This document **does not assume any background in Bayesian inference, photonics, or VI**. Each section follows the same recipe: prerequisite knowledge first, then experimental design, then results, and finally a "lay analysis" that you could give to a peer.
>
> Companion documents:
> - Want analogies, not maths? Read [`calibration_intuitive_guide.md`](./calibration_intuitive_guide.md)
> - Want full mathematical derivations? Read [`calibration_math_tutorial.md`](./calibration_math_tutorial.md)
> - Need to brush up on the maths background? Read [`calibration_math_prerequisites.md`](./calibration_math_prerequisites.md)

---

## Table of contents

- [Section 0 — Prerequisite knowledge before reading the paper](#section-0--prerequisite-knowledge-before-reading-the-paper)
  - 0.1 What is a photonic neural network
  - 0.2 Deployment drift
  - 0.3 Calibration
  - 0.4 Bayesian inference
  - 0.5 Physics-informed prior (FAB)
  - 0.6 English terminology cheat sheet
  - 0.7 Overall structure of §2
  - 0.8 **Why use only 16 probes for 56 knobs?** (frequently asked question)
- [Section 1 — §1 Introduction: what problem is the paper solving?](#section-1--1-introduction-what-problem-is-the-paper-solving)
- [Section 2 — §2.1 Drift is universal](#section-2--21-drift-is-universal)
- [Section 3 — §2.2 The physics-informed prior makes inference more accurate](#section-3--22-the-physics-informed-prior-makes-inference-more-accurate)
- [Section 4 — §2.3 Calibration restores task performance](#section-4--23-calibration-restores-task-performance)
- [Section 5 — §2.4 Robustness tests](#section-5--24-robustness-tests)
- [Section 6 — §2.5 Dynamic drift over 50 windows](#section-6--25-dynamic-drift-over-50-windows)
- [Overall story arc — the logical chain of the paper](#overall-story-arc--the-logical-chain-of-the-paper)

---

## Section 0 — Prerequisite knowledge before reading the paper

Skipping this section will make the rest very hard to follow. **Reading this section takes about 10–15 minutes**, and the rest of the paper will then go much more smoothly.

### 0.1 What is a photonic neural network

Conventional neural networks run on GPUs — electrons shuttle data through transistors. The paper studies networks that **use light, not electrons, to compute**.

How can light do computation? The dominant operation in a neural network is **matrix multiplication** (input vector × weight matrix = output vector). A photonic chip routes light through a set of **interferometric devices** (mirrors, phase shifters, beam splitters) so that the optical superposition completes the matrix multiplication — **hundreds of times faster and tens of times more energy-efficient than a GPU**.

**Analogy**: imagine a piano with 56 knobs. Each knob controls the operating point of one interferometric device. Set those knobs to the right combination, and the piano "plays" MNIST classification (input image, output 10 class scores).

| Conventional neural network | Photonic neural network |
|---|---|
| Weights = floating-point numbers (in memory) | Weights = physical states of optical devices (on the chip) |
| Inference = GPU computes matmul | Inference = light through the chip naturally completes the matmul |
| After training, save a .pth file | After training, fix the knobs and lock them into the chip |

The paper studies **four** mainstream photonic architectures:
- **Clements MZI mesh**: 28 Mach–Zehnder interferometers arranged into an 8×8 grid
- **Reck MZI mesh**: similar to Clements but with a different arrangement (triangular vs rectangular)
- **MRR weight bank**: uses microring resonators as weights
- **Hybrid PIN**: a combination of MZIs and microrings

The "56 strings" take a different concrete form for each architecture, but **the logical role is the same** — every architecture is a programmable photonic circuit built from tunable knobs.

### 0.2 What is deployment drift

After being tuned, the piano **does not stay tuned**. Reasons:
- **Temperature changes** → interferometric devices expand or contract
- **Humidity changes** → the resonance condition of microrings shifts
- **Long-term use** → phase shifters slowly age
- **Voltage noise** → control signals have jitter

After a few hours, all 56 knobs have **drifted slightly from their original settings**. This kind of natural drift is called deployment drift.

**Analogy**: a piano's tuning naturally drifts with temperature and humidity, and after a few hours the difference is significant.

### 0.3 What is calibration

Calibration = **measure where the knobs have drifted to, and push them back**.

**Ideal approach**: retrain on a large dataset → but the deployment site has no data, and retraining is too costly.

**Realistic approach**: use a **small set of "test inputs"** (probe inputs) to listen to the chip's current response, infer the parameter offset from that, and adjust the knobs back.

**Core tension**:
- 56 knobs need to be pushed
- But only 16 test signals can be played (probe budget = K = 16)
- 16 numbers → infer 56 unknowns → **underdetermined system**

→ This is exactly the core problem the paper addresses.

### 0.4 Bayesian inference — you only need three concepts

**(1) Prior**: your belief about an unknown quantity before observation. For example, before any observation you might guess that a knob's position is 0 ± 0.1 (Gaussian).

**(2) Likelihood**: given the knob position, the probability of observing a particular probe response.

**(3) Posterior**: the updated belief after observation. **Bayes' rule** tells you how to combine prior and likelihood into the posterior:

$$
\text{Posterior} \;\propto\; \text{Likelihood} \;\times\; \text{Prior}
$$

**Intuition**: the posterior is a weighted average of "prior belief + data evidence". The stronger the evidence, the more it pulls towards the data; the stronger the prior, the more it pulls towards the prior.

### 0.5 Physics-informed prior — the paper's central innovation

The paper does not use a subjective prior such as "I guess each knob is at 0 ± 0.1".

**Instead**, the paper uses the **real tolerances** reported by the lithography process (gap tolerance ±10 nm, length tolerance ±500 nm, etc.) and propagates them into the parameter space via electromagnetic simulation (Lumerical varFDTD), yielding a **physically grounded** prior.

**Key phrase**: FAB prior (fabrication-scale prior).

**Key property**: the FAB prior is **anisotropic**:
- $\sigma_\theta = 0.095$ rad (the splitting-angle knob is tightly constrained by lithography)
- $\sigma_\varphi = 1.81$ rad (the external-phase knob is freely varying — almost a uniform distribution on $[-\pi, \pi]$)

**Why this anisotropy matters**: the directions the data can measure versus the directions the data cannot measure are **exactly complementary** to the prior's tight/loose directions. This is what the paper repeatedly calls "**information-theoretic alignment**".

→ Without grasping this point you cannot read §2.2. It is the punchline of the entire paper.

### 0.6 English terminology cheat sheet

| English | Plain-language meaning |
|---|---|
| **deployment drift** | Knobs drift naturally after deployment |
| **calibration** | Detect where the knobs have drifted to and push them back |
| **probe / probe input** | A small set of inputs used to test the chip's current response |
| **prior / posterior** | "Belief distribution" before / after observation |
| **forward map $h(z, x)$** | "If knobs are set to z and the input is x, what is the output?" |
| **Jacobian $J = \partial h / \partial z$** | "How a small change in the knobs affects the output" |
| **Variational inference (VI)** | An approximate algorithm that fits a Gaussian to the true posterior |
| **ELBO** | The objective function VI optimises |
| **identifiability** | "Can data + prior together pin down the knob positions uniquely?" |
| **null space** | The set of directions that the data cannot measure at all |
| **Cohen's $d$** | An effect size — the "standardised magnitude" of a difference; $|d| > 0.8$ is large |
| **paired Wilcoxon** | Non-parametric statistical test for paired samples |
| **Holm correction** | Holm correction for multiple comparisons; prevents "many tests → inflated false-positive rate" |
| **deployment window** | The time interval between calibrations (e.g. one minute) |
| **trained-state reference** | The ideal accuracy with no drift (the upper bound) |
| **uncalibrated drifted** | The accuracy with no calibration applied (the lower bound) |

### 0.7 The overall structure of §2 — five subsections answering five questions

| Subsection | Title | Question |
|---|---|---|
| §2.1 | drift creates recurring gap | "Is drift a quirk of one architecture, or a universal phenomenon?" |
| §2.2 | physics priors yield identifiable posterior | "Is the FAB prior really better mathematically?" |
| §2.3 | unified framework restores performance | "Does it actually recover task accuracy?" |
| §2.4 | robust across drift / noise / probe | "Does it still work when drift severity, noise, or probe count change?" |
| §2.5 | dynamic drift 50 windows | "Does it stay stable across an hour of continuous drift?" |

**The order matters**: first show the phenomenon (§2.1) → then show the prior is mathematically useful (§2.2) → then show the prior recovers task performance (§2.3) → then show it is robust across conditions (§2.4) → then show dynamic stability (§2.5). **The argument builds layer by layer, each subsection focused on one thing.**

### 0.8 Why use only 16 probes for 56 knobs? (frequently asked question)

First reaction: 56 dimensions are underdetermined → just bump the probe count to 56 and the system becomes well-determined, right?

**Wrong.** Three independent reasons.

#### Reason 1 (physics): even 56 probes do not give 56 dimensions of information

The probe Jacobian $J$ has an **effective rank** (the number of components carrying 90% of the energy) that is constrained by the intrinsic physical structure of the forward map, and **does not grow linearly with the number of probes**:

| Architecture | Number of parameters $d$ | Effective rank @ 90% |
|---|---|---|
| Clements (8-mode) | 56 | $\approx 24$ |
| Clements (16-mode) | 240 | $\approx 102$ |
| MRR | 1024 | $\approx 587$ |
| PIN | 960 | $\approx 249$ |

→ The effective rank is typically **much smaller** than $\min(\text{probes}, \text{params})$. Reasons:
- The cos/sin periodicity makes multiple $z$ values map to the same $y$
- Network symmetries make some directions intrinsically indistinguishable
- Different probes carry overlapping information

**Empirical evidence in §2.4**: a probe sweep $K \in \{5, 10, 20, 46\}$ shows that at $K = 46$ the FAB-MM gap is close to zero — the effective rank has saturated, and adding more probes brings no further benefit.

#### Reason 2 (engineering): probes consume real inference budget

Every probe is an operation that **consumes a chip inference cycle**:

| $K$ | Inference-time overhead | Impact |
|---|---|---|
| 16 | ~0.016% | deployment-realistic |
| 56 | ~0.056% (3.5×) | affects actual inference performance |
| 100 | ~0.1% | dominates inference time |

Real deployments allow only a finite "calibration overhead budget" per minute. **K = 16 is the engineering sweet spot**: diverse enough to be informative, but not so many that they choke inference.

Piano analogy: playing 56 test notes takes 18 seconds of tuning time (16 notes take 5 seconds). For those 18 seconds the piano cannot play normal music.

#### Reason 3 (methodological): adding more probes "bypasses" the physics prior, invalidating the paper's thesis

This is the deepest reason. The paper's claim is:

> "**When the probe budget is constrained (deployment-realistic)**, the physics-informed prior fills in the data's blind spots, letting 16 probes do the work of 56 probes."

If $K \to 56$:
- The effective rank rises towards 56 → the data alone can identify all directions
- The "blind-spot patching" function of the physics-informed prior is **no longer necessary**
- FAB-MM gap → 0 (empirically confirmed in §2.4)

→ The paper's thesis would collapse. The choice $K = 16$ is deliberate, **precisely targeting the data-scarce regime where FAB has the greatest value**.

#### One-line summary

| Question | Short answer |
|---|---|
| Why not 56 probes? | (1) Even 56 are not enough (rank ceiling); (2) they cost 3.5× the inference time; (3) they would invalidate the paper's thesis |
| How was 16 chosen? | From the empirical sweep $K \in \{5, 10, 20, 46\}$ (§2.4), 16 is the sweet spot |
| 16 + FAB equals how many probes' worth of accuracy? | Close to the data-only accuracy at 56 probes — that is the paper's headline claim |

→ **The paper is not "we are stuck with 16 probes"; it is "16 probes + a physics-informed prior = full information", carefully designed.**

---

## Section 1 — §1 Introduction: what problem is the paper solving?

### Background

AI systems are getting larger and their energy footprint is exploding. **Photonic neural networks** are one of the most promising paths to break the energy bottleneck of electronic computation. **However**:

> Photonic chips **can compute** — this has been demonstrated many times. **The real open question is: can they sustain trained performance after deployment?**

— That is the **research question** of the paper.

### State of the art: limitations of existing methods

§1 of the paper groups existing approaches into three categories, **none of which are sufficient**:

| Category | Examples | Limitation |
|---|---|---|
| **Self-configuration / on-chip self-calibration circuits** | Adding extra detector circuits to the chip | Tightly bound to a specific chip; switching architectures requires redesign |
| **Noise-aware training** | Adding noise robustness during training | Merely "tolerates" inaccuracy rather than "measuring the current state and pushing it back" |
| **Bayesian photonic NN** | Treating weights as distributions | Only represents uncertainty; does not actively recover the deployed state |

**The paper's framing**: all of these are "passive" approaches — either tied to specific hardware, or tolerant of inaccuracy, or oblivious to it. **There is no unified framework that actively infers the current state and applies feedback control.**

### The paper's "three contributions" (stated at the end of the Introduction)

1. **Construct a physics-informed prior**: propagate lithography tolerances into parameter space, yielding a structured Gaussian prior
2. **Closed-loop Bayesian calibration**: each deployment window uses probe data to update the posterior, then drives a controller to push the chip back to the reference
3. **Cross-architecture / cross-substrate generality**: the same method works across Clements / Reck / MRR / PIN photonic architectures plus a memristive crossbar

### Plain-language explanation

> "We built a software-only 'piano tuner'. It knows the physical specifications from the lithography report (the FAB prior), uses 16 test signals to listen to the chip's current state, and automatically retunes the knobs every minute. The tuner is independent of the specific piano model — swap in a different chip, and it still works."

---

## Section 2 — §2.1 Drift is universal

### What this section asks

> "Is deployment drift a quirk of niche chips, or a fundamental problem **shared by all photonic architectures**?"

If it is a niche bug, the research value is small (just fix it). If it is a universal problem, a **general solution framework** is required.

### Experimental design

**Subjects under test**: cells across 4 architectures × 3 tasks

| Architecture | Task | Dataset |
|---|---|---|
| Clements MZI mesh | Classification | MNIST |
| Clements autoencoder | Reconstruction | MNIST |
| MRR weight bank | Classification | MNIST |
| Hybrid PIN | Classification | MNIST 4-class |
| Hybrid PIN | Motion generation | MSR-Action3D skeleton |

**Simulation platform**: Lumerical varFDTD computes the real electromagnetic response of every cell — **not a mathematical toy model**. Drift kernels are taken from published silicon-photonic experimental measurements (Bandyopadhyay 2024, Milanizadeh 2019, Cheng 2020).

**Experimental procedure**:
1. Train every network (reaching the reference accuracy in simulation)
2. Simulate deployment drift: each window, the 56 parameters take a random walk with σ = 0.020 rad
3. **Apply no calibration**, and watch how each cell's accuracy decays over 50 windows
4. Record the gap between "trained-state reference accuracy" and "post-deployment accuracy"

Piano analogy: train five different models of piano (each can play one piece), shut all of them in a room with drifting temperature, and every minute test whether they still play their piece correctly.

### Data collection

- Each cell runs for 50 deployment windows
- Task performance is evaluated in every window
- Confusion matrices, reconstruction RMSE, and motion-generation errors are recorded

### Results

**Concrete numbers from Fig 2 (paper fig:main_gap)**:

| Task / architecture | Trained-state reference | After 50 windows, uncalibrated |
|---|---|---|
| Classification (Clements MZI, MNIST) | ~98% | **34%** (close to chance) |
| Reconstruction (Clements autoencoder) | RMSE 0.083 | RMSE **0.194** (2.34×) |
| Reconstruction (MRR weight bank) | — | 2.32× zero-drift |
| Motion generation (Hybrid PIN, Hand Clap) | 0.0057 | 0.097–0.121 (~17×) |

**Key observations**:
- **All three tasks collapse** (it is not just classification)
- **All three architectures collapse** (it is not just MZI or MRR)
- **The magnitude differs** (MZI severe / MRR moderate / coupled to architecture details)

→ The paper's conclusion: **"deployment drift creates a recurring performance gap across architectures"** — it is a **universal phenomenon**, not a niche engineering bug.

### Why this section is placed first

§2.1 is "motivating evidence" — it tells the reviewer:

> "The problem we are solving is real. Anyone trying to deploy a photonic NN will hit this wall."

Without establishing this, none of the later "our framework is great" claims would be persuasive.

### Boundary statements

§2.1 **does not**:
- Introduce any calibration (that comes in §2.3)
- Analyse mechanism (that comes in §2.4)
- Show dynamic drift (that comes in §2.5)

→ Its sole job: **make the reader believe "this is a real problem"**.

### Plain-language analysis

> "Imagine you bought five different brands of piano, tuned them all to play accurately, and then put them all in a basement where temperature and humidity drift freely. After an hour, **every one of the five pianos is out of tune** — the MNIST piano drops from 98% accuracy to 34%, the reconstruction piano produces noisy images, and the motion-generation piano's dance moves turn into spasms.
>
> The key point: **it is not that one brand is poorly built; all brands fail**. This shows the problem is in 'no one tunes after deployment', not in 'a particular piano model'."

---

## Section 3 — §2.2 The physics-informed prior makes inference more accurate

### What this section asks

> "At the level of **mathematical inference**, is the FAB physics-informed prior really better than 'an averaged prior' or 'a near-uninformative prior'?"

— It does **not** ask about task accuracy directly; it only asks about **the quality of the posterior**. This is the prerequisite for every later task-level claim.

### Prerequisite knowledge

**(a) 56-D parameter space vs 16-D data**: the 8-mode Clements has 56 knobs, and each window provides 16 probes → the data are **severely underdetermined** (40 directions are unmeasured by data).

- ==The Clements mesh is a **rectangular array of interferometers** designed to implement an arbitrary $N\times N$ unitary matrix (any linear transformation can be decomposed into it). Number of parameters: $N(N-1)$.==
- **Probe = input vector** (a light signal you **actively** send into the chip); **observation = output vector** (the signal **passively** measured after the light traverses the chip).

**(b) Three priors** (see [§5 of the intuitive guide](./calibration_intuitive_guide.md)):

- **FAB**: physically propagated, anisotropic, $\sigma_\theta = 0.095, \sigma_\varphi = 1.81$
- **MM (moment-matched)**: total FAB variance averaged out, isotropic, $\sigma = 1.28$ (same total information as FAB)
- **NO (weakly informative)**: 4× MM, $\sigma = 5.1$, almost no information

**(c) Three posterior-quality metrics**:
- **Convergence rate**: whether the VI optimiser reaches the stopping criterion (≥ 90% counts as pass)
- **Posterior entropy**: how narrow the posterior is (narrower = more confident)
- **Posterior mean RMSE**: how far the estimated centre is from the truth

### Experimental design (highly disciplined)

**Pre-registered protocol**: the test plan is **frozen** before running 51 seeds. This is a hallmark of statistical rigour.

**Frozen items**:
- 6 paired comparisons (A1–A3 + B1–B2 + C1, see the table above)
- α = 0.05 with **Holm correction**
- Per-comparison test = paired Wilcoxon signed-rank
- Effect size = Cohen's $d$

**Experimental scale**:
- 51 random drift seeds × 12 windows = **612 calibrations per condition**
- Every seed is run with all three priors → paired comparison

Piano analogy: 51 piano tuners each tune a piano 12 times, trying three "prior information" settings each time — every tuner is compared to themselves (paired), not to other tuners, which cancels out individual differences.

### Results

#### Test 1: convergence rate

| Prior | Cells passing (out of 6) | Worst-case convergence rate |
|---|---|---|
| **FAB** | **6/6** | 99.5% |
| MM | 6/6 | 95.3% |
| **NO** | **2/6** | **12–15%** ← in most cases the optimiser does not even converge |

→ Without a structured prior, the VI optimiser **frequently fails to converge** in the 56-dimensional space.

#### Test 2: posterior entropy (how narrow)

| Comparison | Cohen's $d$ | $p$ |
|---|---|---|
| FAB vs MM @ high SNR | $-10.1$ | $< 10^{-15}$ |
| FAB vs MM @ low SNR | $-16.3$ | $< 10^{-15}$ |
| FAB vs NO @ high SNR | $-10.6$ | $< 10^{-15}$ |

→ The FAB posterior is **more than an order of magnitude narrower** than the other two.

The advantage grows under low SNR (−16.3 vs −10.1) — **the worse the observation, the more critical the prior**.

#### Test 3: posterior mean RMSE (how accurate)

| Comparison | Cohen's $d$ | $p$ |
|---|---|---|
| FAB vs MM @ high SNR | $-5.4$ | $< 10^{-15}$ |
| FAB vs MM @ low SNR | $-5.9$ | $< 10^{-15}$ |
| FAB vs NO @ high SNR | $-5.7$ | $< 10^{-15}$ |

→ The 56 knob values inferred by FAB are **significantly closer to the truth** than those from the other two priors.

### Sanity check (anticipating reviewer pushback)

Reviewer: **"Is FAB just better because it spends more compute?"**

| Prior | Mean VI steps |
|---|---|
| **FAB** | **1,114** ← fewest |
| MM | 1,324 |
| NO | 2,399 |

→ FAB is **not only more accurate but also faster**! The physics-informed prior saves time by "pointing in the right direction".

### Boundary statements

§2.2 **does not**:
- Demonstrate task-accuracy improvement (→ §2.3)
- Span architectures (→ §2.4)
- Treat dynamic drift (→ §2.5)
- The main analysis uses diagonal VI; full-rank VI is rerun in the supplement.

→ The claim is only that "**FAB makes the 56-D Bayesian inference better**" — laying the foundation for later task-level experiments.

### Plain-language analysis

> "The piano tuners run a controlled experiment: 51 tuners each tune an out-of-tune 56-string piano 12 times, given 16 test signals plus one of three 'prior information' settings each time.
>
> **A clean three-way sweep: the FAB tuner (a) gives an answer 100% of the time, (b) the answer's uncertainty is more than 10× narrower than the other two, and (c) the answer's centre is 5× closer to the truth.** Moreover, the FAB tuner **is also faster than the other two** — proving the win is not just from "more compute".
>
> This section says nothing about task accuracy, but it lays the groundwork: **if even the 56-D inference is bad, task accuracy will of course be bad too.** Task accuracy is the focus of the next section."

---

## Section 4 — §2.3 Calibration restores task performance

### What this section asks

> "FAB makes inference better (proven in §2.2). But **does this 'better inference' translate into better task accuracy?** Does this hold across architectures?"

### Prerequisite knowledge

**Recovery ratio** (the paper's central metric):
$$
r = \frac{\text{cal} - \text{drifted}}{\text{ref} - \text{drifted}}
$$

- $r = 1$ → calibration completely restores the trained state
- $r = 0$ → calibration has no effect
- Larger $r$ → calibration is more effective

Piano analogy: a piano was 70% accurate when in tune, drifted to 30%, and the tuner restored it to 65%; then $r = (65 - 30)/(70 - 30) = 0.875$ → 87.5% of the loss has been recovered.

### Experimental design

**Matrix layout** (paper Table cross_arch_recovery):

```
                MNIST                 Fashion-MNIST
              ┌──────────┐         ┌──────────┐
              │ class    │         │ class    │
   Clements   │ recon    │   ×     │ recon    │   = 4 cells × 2 ds = 8
   Reck       │ class    │         │ class    │
   MRR        │ class    │         │ class    │   = 4 cells × 2 ds = 8
   PIN        │ class    │         │ class    │
              └──────────┘         └──────────┘
```

A total of **16 cells** = 4 architectures × 2 tasks × 2 datasets.

Each cell tests FAB / MM / NO independently.

**Statistical rigour**:
- 16 cells × 3 prior pairs = 48 comparisons
- **Bonferroni** correction at family-wise α = 0.05 → per-cell significance threshold $p < 1.04 \times 10^{-3}$

### Results

#### Headline result: cross-architecture mean recovery

| Architecture + task | FAB recovery $r$ |
|---|---|
| Clements classification (Fashion) | $0.92 \pm 0.07$ |
| Reck classification (Fashion) | $0.97 \pm 0.05$ |
| Clements reconstruction (Fashion) | $0.95 \pm 0.03$ |
| MRR/PIN classification | $0.44$–$0.94$ (cell-dependent) |

→ On 9/9 cells with **non-trivial gaps**, FAB beats NO under Bonferroni correction.

#### Key finding: FAB does not beat MM in every cell

**Only 4/8 cells** show a significantly positive FAB-vs-MM gap. **Mechanism**: FAB's anisotropy must be **aligned** to the data's unidentified subspace to be useful — in cells where it is misaligned (PIN and MRR), FAB is no better than MM.

→ This sets up the **"rank-anisotropy mechanism"** of §2.4.

### Mechanism analysis (second half of §2.3)

The paper proposes a **falsifiable prediction**:

> FAB's advantage = when the **block anisotropy** ($\sigma_\theta \ll \sigma_\varphi$) lies within the **unidentified subspace** (the null space of $J^\top J$); otherwise FAB ≈ MM.

Test procedure:
1. Compute the task-gradient covariance $G_T = \mathbb E[\nabla L \nabla L^\top]$ for each cell
2. Quantify the principal directions of $G_T$ (the rank carrying 90% of the energy)
3. Check whether FAB's anisotropy is aligned with those principal directions

**Results**:
- **Aligned anisotropic cells (4 cells)**: mean gap $+21.6 \pm 6.9$ pp ✓
- **Misaligned cells (4 cells)**: mean gap $-0.7 \pm 1.3$ pp (essentially zero)
- Cohen's $d = +4.4$ (**very large** effect size)

→ FAB is not "always useful when you add a prior"; it is "useful only when the prior's shape is right". This **mechanism-level claim** is far more informative than "FAB is on average better".

### Deep dive: what does "anisotropy aligned with the unidentified subspace" mean?

This is the deepest concept in the paper, but really it just requires looking at the relationship between **three sets of directions**.

#### Three sets of directions

```
   ┌──── Set A ─────┐    ┌──── Set B ─────┐    ┌──── Set C ─────┐
   │ Data informed   │    │ Prior strict    │    │ Task relevant   │
   │ directions      │    │ directions      │    │ (loss-gradient  │
   │ (J strong)      │    │ (Σ_prior^-1     │    │  dense)         │
   │                 │    │  large)         │    │ (G_T principal) │
   └─────────────────┘    └─────────────────┘    └─────────────────┘
```

- **Set A** (data informed): directions the probe signals can distinguish
- **Set B** (prior strict): directions the FAB prior tightly constrains
- **Set C** (task relevant): directions to which the task loss is sensitive

#### The condition under which FAB actually helps

$$
\text{B must lie in the blind spot of A} \;\cap\; \text{B must lie in the directions C cares about}
$$

Concretely:
1. **B ⊂ (complement of A)**: the directions where the prior is tight must be the directions data cannot measure (otherwise the prior competes with the data for the same information and provides no value)
2. **B ∩ C ≠ ∅**: the directions where the prior is tight must overlap with the directions the task cares about (otherwise the prior locks down directions the task is indifferent to)

— **All three must coincide on the same set of directions**.

#### Piano analogy: comparing two pianos

**Piano A — Clements MZI mesh** (aligned ✓):

```
56 strings split into two groups:
   28 "tension θ" strings  ←─ FAB tightly constrained, σ_θ = 0.095
   28 "tone φ" strings     ←─ FAB freely varying, σ_φ = 1.81

Probe-measurable: mainly the φ direction (cos/sin at small angles is insensitive to θ)
Probe-blind: mainly the θ direction ✓ ← FAB tightly constrains exactly here
Task-relevant: the θ direction is also where task gradients concentrate (G_T principal directions)

→ A's blind spot + B's tight directions + C's relevant directions: all in θ, three sets coincide ✓
→ FAB uses factory-spec information to fill the task-critical blind spot → +21 pp advantage
```

**Piano B — Hybrid PIN** (misaligned ✗):

```
All parameters partition into three blocks:
   28 "tension θ" strings    ←─ FAB tightly constrained (anisotropy lives here)
   28 "tone φ" strings       ←─ FAB freely varying
   32 "microring r" knobs    ←─ FAB single block, no anisotropy

Task-relevant directions: live mainly in the microring r block (not θ)
   ← Empirically (paper §2.4): the top 3 principal directions of G_T are all in the microring block

→ B (prior tight, θ) ≠ C (task relevant, microring r)
→ FAB tightens many directions the task does not care about; the task-relevant directions are isotropic instead
→ The difference between FAB and MM disappears → +0 pp gap (essentially zero)
```

**Piano C — MRR weight bank** (misaligned, but for a different reason):

```
All parameters = microring parameters, a single block (no θ/φ partition)
   FAB on this single block is isotropic (there is no anisotropy to speak of)

→ Structurally, FAB and MM are the same on this architecture
→ FAB ≈ MM ✓
```

#### Why this is a **falsifiable** mechanism

The paper provides a **prerequisite computable condition**:

> "**Prediction**: on any architecture + task, first compute the rank-90% principal directions of $G_T$, then check whether FAB's anisotropy lies in that block. If yes → FAB should beat MM substantially; if no → FAB should ≈ MM."

The prediction is **fully borne out** on the 8 cells of §2.4:
- 4 aligned cells: FAB-MM gap = $+21.6 \pm 6.9$ pp
- 4 misaligned cells: FAB-MM gap = $-0.7 \pm 1.3$ pp

→ **Cohen's $d = +4.4$, the two groups separate cleanly**.

In the future, anyone testing a new architecture could verify or refute this prediction — that is what makes a mechanistic claim deeper than the trivial claim "our prior is always better".

#### A counterintuitive point worth highlighting

Many ML papers operate on the principle that "adding a prior always helps". This mechanism says **not necessarily**:

> **Prior value = (tightness) × (alignment with the right direction)**
>
> Tight + wrong direction = wasteful (and even harmful — MM slightly underperforms NO on PIN, because MM is more "rigid in the wrong direction" than NO)

→ The paper's elegant contribution: a predictive rule for **when FAB helps and when it does not**.

### Plain-language analysis

> "The tuners run a much larger experiment: 4 piano types × 2 pieces × 2 datasets = 16 cells. Each cell is tested with FAB / MM / NO tuning strategies.
>
> **The result has two layers**:
>
> **Layer 1 (task level)**: across all 9 cells with a meaningful gap, FAB pulls performance back to 92–97% of the reference — task accuracy is recovered.
>
> **Layer 2 (mechanism level)**: but FAB does not clearly beat MM in every cell — **only when FAB's anisotropy is aligned with the data's blind spots**. This is a testable, mechanistic prediction — all 4 aligned cells win by +22 pp, all 4 misaligned cells are essentially zero.
>
> This is the most elegant part of the paper: **FAB is not 'more prior is always better', it is 'a prior in the right place is better'**."

---

## Section 5 — §2.4 Robustness tests

### What this section asks

> "If we change (a) drift severity, (b) observation noise, (c) the number of probes, does FAB still work?"

— These are reviewer-mandatory robustness questions, and the paper proactively answers them with three sweeps.

### Prerequisite knowledge

**Three control axes**:
1. $\sigma_{\theta,\text{step}}$: drift size per window
2. $\sigma_\eta$: observation-noise size
3. $K$: number of probes

Each axis is a sweep of "change this parameter and see how the FAB-MM gap behaves".

### Experimental design: three sweeps

#### Sweep 1: drift severity

**Sweep** $\sigma_{\theta,\text{step}} \in \{0.005, 0.010, 0.020, 0.040, 0.080\}$ rad/window.

**Expectation**: the FAB-MM gap should follow an **inverted-$U$**:
- Drift too small: any prior works, gap close to 0
- Drift too large: exceeds the prior's assumed range, FAB fails
- Middle: FAB advantage maximal

#### Sweep 2: noise level

**Sweep** $\sigma_\eta \in [10^{-4}, 10^{-1}]$ (5 values).

**Expectation**: the larger the noise, the bigger the FAB advantage (the prior dominates when the data are weak).

#### Sweep 3: probe budget

**Sweep** $K \in \{5, 10, 20, 46\}$.

**Expectation**: small $K$ → maximal FAB advantage (the data null space is largest); large $K$ → data dominates and FAB's advantage shrinks.

#### **Additional sweep**: real chip drift rates (anchored to the literature)

**Sweep** the real chip drift rates reported by Bandyopadhyay 2024, Milanizadeh 2019, Cheng 2020, to see how FAB performs **under actual chip conditions**.

### Results

#### Sweep 1 result: inverted-$U$

| $\sigma_{\theta,\text{step}}$ | FAB-MM gap |
|---|---|
| 0.005 | nearly 0 (drift too small) |
| 0.010 | moderate |
| **0.020** | **+26.5 ± 8.4 pp** ← peak |
| 0.040 | substantially smaller |
| 0.080 | close to 0 (drift too large) |

→ A clean inverted-$U$, exactly as predicted.

#### Sweep 2 result: FAB advantage grows with noise

Low noise → FAB ≈ data-driven approaches; high noise → FAB pulls performance back via the prior.

#### Sweep 3 result: FAB is strongest in the data-scarce regime

| $K$ | FAB-MM gap |
|---|---|
| **5** | **largest** (data severely underdetermined) |
| 10 | large |
| 20 | medium |
| 46 | small (data dominates, FAB advantage disappears) |

→ Confirms the theory: **FAB is a tool for filling the data null space; the more data you have, the less it is needed**.

#### Sweep 4 (chip drift rate): FAB under real chip conditions

Real chip drift rates (Bandyopadhyay / Milanizadeh / Cheng) are **1.5–14× smaller** than the paper's standard $\sigma=0.020$ rad.

→ Under real chip drift:
- FAB cal accuracy ≈ 0.69–0.71 (vs reference 0.71)
- FAB-MM gap shrinks to +11.4 pp (Cheng) and NS (Milanizadeh)

→ The paper is candid: **"our standard regime is a stress test, 1.5–14× more aggressive than real chips"**. On real chips, FAB still pulls performance to within 2 pp of the reference, but the FAB-MM gap shrinks (because the data are sufficient and the prior is no longer essential).

### Software-baseline comparison

§2.4 also introduces two **software baselines**:
- **Output-residual ridge**: a ridge regression that directly corrects the network output
- **NN-corrector**: a small MLP trained to correct the output

→ In the data-scarce regime ($K=5$), FAB beats both baselines by 17–86 pp. In the data-rich regime ($K=46$) it is comparable.

→ Confirms: **FAB's core value is "patching with a physics-informed prior when data are insufficient"** — when data are abundant, it ties pure software baselines, but when data are sparse, it dominates them.

### Deep dive: are data sufficient on real chips? (a frequently asked question)

Reading this far, you naturally ask: **"If real chip drift rates are 1.5–14× smaller than the standard regime, is FAB even necessary?"**

Honest answer: **it depends on what you mean by 'real'**. There are four levels.

#### Level 1: at current real chip drift rates, data are largely sufficient

Projecting the §2.4 sweep back onto three publicly reported drift rates:

| Drift-rate source | FAB cal accuracy | FAB-MM gap |
|---|---|---|
| Bandyopadhyay 2024 (lowest) | $\approx 0.71$ (close to reference) | nearly $0$ |
| Cheng 2020 (medium) | $\approx 0.69$ | $+11.4$ pp |
| Milanizadeh 2019 (mild) | within reference | NS (not significant) |
| **Paper's standard regime (stress)** | $0.66$ | **$+26.5$ pp** |

→ On current 8–16 mode chips under laboratory conditions: FAB cal is still **effective** (within 2 pp of reference), but **the FAB-MM gap shrinks to nearly zero** — meaning isotropic prior + frequent calibration ≈ FAB.

#### Level 2: but several scenarios make data severely insufficient

##### A. Larger chips (chip scaling)

```
N (number of modes)   d (parameters)    K (probe budget)    K/d ratio
─────────────────────────────────────────────────────────────────────
8                     56                16                  0.29
16                    240               16-32               0.07-0.13
32                    992               ~32                 0.03
64                    4032              ~64                 0.016
```

→ **Doubling N quadruples d, but K typically cannot be quadrupled in tandem** (calibration overhead constraints).

→ At 64-mode, K/d = 1.6%; the effective rank is far smaller than d = 4032, so FAB is **necessarily load-bearing**.

##### B. More demanding tasks

Tasks with high accuracy requirements (high-dimensional generation / long-sequence inference / quantisation-sensitive applications) → more principal directions in the task gradient, the unidentified subspace dominates, and the prior is more valuable.

##### C. Long-term cumulative drift

After 30 days / 6 months of real chip deployment, drift accumulates beyond the single-window calibration range. FAB provides constraints that "preserve physical feasibility under cumulative drift".

##### D. Extreme environments / accelerated ageing

```
Laboratory environment        ~ 0.010 rad/h
Industrial deployment (T/EMI) ~ 0.05-0.5 rad/h
Military/space (high temp,
  radiation)                  ~ 1-10 rad/h
```

The further from laboratory conditions, the closer to the paper's standard regime → the more critical FAB becomes.

#### Level 3: why the paper insists on a stress test

σ=0.020 rad/window is **deliberately** 1.5–14× more aggressive than current chips. Reasons:

1. **Expose the mechanism**: under mild drift, FAB / MM / NO are indistinguishable. Only a stress test exposes the **mechanism-level claim** that "FAB's block anisotropy is load-bearing".

2. **Future-proofing**: that current chips do not need FAB does not mean future chips will not. The paper anticipates the predictable conditions under which FAB will be needed.

3. **Cross-substrate generality**: the FAB framework is also applied to memristive PCM crossbars (§4.6). Memristive drift is far worse than photonic drift, so data are **far from sufficient** there, and FAB is critical.

#### Level 4: an honest summary table

| Scenario | Are data sufficient? | FAB value |
|---|---|---|
| Current 8–16 mode chip + laboratory + MNIST | **Largely yes** | FAB ≈ MM (gap ≈ 0) |
| Current chip + higher drift (Cheng 2020) | **Borderline** | FAB advantage +11 pp |
| Paper's standard regime | **No** | FAB advantage +26 pp |
| 64+ mode chip or extreme environment | **Far from sufficient** | FAB decisive (predicted) |
| Cross-substrate (memristive / neuromorphic) | **Far from sufficient** | FAB critical (validated in §4.6) |

#### What the paper says itself (end of §2.4)

> "Our headline FAB-MM gap is therefore a **stress test beyond what current silicon-photonic chips impose**; on chip-realistic drift rates the framework recovers within a few percent of the reference, with the FAB anisotropy advantage diminishing as drift becomes small enough that any prior recovers."

→ The paper **proactively states**: "On current chips, FAB's anisotropy advantage shrinks. We deliberately stress-test in order to expose when the mechanism fires."

#### How to respond to "what is the use of FAB on current chips?"

> "(1) We honestly acknowledge: on current silicon-photonic chips, the FAB-MM gap shrinks, and MM is largely sufficient — consistent with our §2.4 chip drift-rate projection.
>
> (2) But the paper's contribution is not 'you should immediately deploy FAB on current chips'; it is providing a predictable mechanism (rank-anisotropy alignment) for **when FAB will be load-bearing**.
>
> (3) That mechanism is **fully falsifiable and verifiable** for chip scaling, cross-substrate (memristive), and accelerated-ageing scenarios. The paper has already validated cross-domain transfer on a memristive crossbar (§4.6), which itself is evidence that 'FAB is critical in the data-scarce regime'."

→ The paper's honest framing: **do not oversell present value, but build the mechanistic foundation for long-term value**.

### Boundary statements

§2.4 is **explicit**:
- "Our standard sweep is more aggressive than real chips" — this is a stress test, not actual deployment rates
- Under real chip drift rates, the FAB advantage shrinks but remains effective (within 2 pp of reference)
- It does not claim "FAB beats every baseline" — in the data-rich regime, it ties software baselines

### Plain-language analysis

> "The tuners run a 'stress test': five drift speeds × five microphone-noise levels × four probe budgets, looking for the regime where FAB advantage peaks.
>
> **The results match theory perfectly**:
> - Drift too slow (no need to calibrate) → FAB ≈ MM
> - Drift too fast (beyond the FAB assumption) → FAB fails
> - Middle → FAB advantage peaks (+26 pp)
> - **Few probes** (data insufficient) → FAB advantage maximal
> - **Noisy** (data unreliable) → FAB advantage maximal
> - Conversely: data sufficient and noise small → FAB ties pure software baselines
>
> **Honest disclosure**: the paper's standard test is 1.5–14× more aggressive than real chips. Under chip-realistic drift rates, FAB still pulls performance to within 2 pp of reference, but the gap to MM shrinks.
>
> This is the paper's honest framing: **FAB is not a panacea; it is the key weapon when 'data are insufficient'**. Reviewers therefore cannot find fault with 'you only work in the data-poor regime' — because the paper has already said so."

---

## Section 6 — §2.5 Dynamic drift over 50 windows

### What this section asks

> "All previous tests are single-window snapshots. **Real deployments are continuous drift over 50 windows (one hour)**. Does the FAB framework hold up dynamically, or does cumulative error make it collapse?"

### Prerequisite knowledge

**Sequential calibration** (see [§7 of the intuitive guide](./calibration_intuitive_guide.md)):

For each window:
1. The previous window's posterior is propagated forwards by one drift step to become the current window's prior
2. The 16 probes in the current window produce new observations
3. VI (or IEKS) computes the current window's posterior
4. Posterior-shrinkage control computes a knob update $u_w$
5. Apply $u_w$ + natural drift $\xi$ → next window

The closed loop runs autonomously for 50 iterations.

**Dynamic-specific failure modes**: errors **accumulate** — 1% error in a single window becomes 1.65× after 50 windows. Or worse, transient oscillations across windows lead to system collapse.

### Quick reference: the five motion-generation evaluation metrics

§2.5 evaluates **human-skeleton motion generation** (not classification), so its metrics differ from MNIST/Fashion-MNIST. The paper uses five metrics that evaluate "how accurate, natural, and diverse the generated motion is" at different levels.

#### Metric 1: MPJPE — mean per-joint position error (the most direct)

**Definition**:
$$
\text{MPJPE} \;=\; \frac{1}{T \cdot J} \sum_{t,j} \;\bigl\|\, p_{t,j}^\text{pred} - p_{t,j}^\text{gt} \,\bigr\|_2
$$

- $J = 20$ joints (head, shoulders, elbows, hands, hips, knees, feet, ...)
- $T = 120$ evaluation frames
- $\|\cdot\|_2$ = Euclidean distance, **units in metres**
- Smaller is better

**Intuition**:
| MPJPE | Meaning |
|---|---|
| 0.01 m | nearly perfect (cm-level accuracy) |
| 0.05 m | accurate (5 cm offset, visible but does not affect recognisability) |
| 0.15 m | poor (15 cm, motion clearly distorted) |
| 0.30 m | very poor (joints drift everywhere) |

**In the paper**: cal slope $+1.7\times 10^{-3}$/window vs uncal slope $+4.2\times 10^{-3}$/window.

#### Metric 2: evaluation-frame error — L1 error on evaluation frames (Fig 2c)

**Definition**: similar to MPJPE but using **L1 distance** (sum of absolute values) instead of L2.

**In §2.1**:
- Reference: $5.7\times 10^{-3}$ m
- After deployment: $0.097$–$0.121$ m (**17× degradation**)

**Difference between MPJPE and eval-frame error**:

| Metric | Distance type | Physical meaning |
|---|---|---|
| MPJPE | L2 (Euclidean) | Absolute joint displacement in 3D space (more sensitive to large deviations) |
| eval-frame error | L1 (Manhattan) | Sum of absolute deviations across coordinate components |

→ The paper reports both for cross-checking.

#### Metric 3: recovery fraction $r$ — percentage of calibration recovery

**Definition**:
$$
r \;=\; \frac{\text{cal} - \text{drifted}}{\text{ref} - \text{drifted}}
$$

- $r = 1$: full recovery to reference
- $r = 0$: calibration has no effect
- $r > 0$: calibration improves things
- $r < 0$: calibration makes things worse

**Two flavours of $r$** (for different evaluation targets):

| Name | What it evaluates |
|---|---|
| **pred recovery (pred_rec)** | The accuracy of the model's **last-frame prediction** for the motion |
| **motion recovery (motion_rec)** | The quality of the **whole motion sequence** (computed via cumulative MPJPE) |

**In the paper**:
```
Pre-registered threshold: PASS_T1 = 0.30 (recovery must exceed 30% to pass)

Pooled prediction recovery: +0.383 ± 0.08    ✓ above threshold
Pooled motion recovery @ w=49: +0.548 ± 0.15  ✓ above threshold
```

#### Metric 4: FID — Fréchet Inception Distance (distributional distance for generation quality)

**Origin**: a metric commonly used in image generation (GANs etc.). The paper borrows and adapts it for skeleton-motion generation.

**Core idea**: feed both "a batch of generated motions" and "a batch of ground-truth motions" into a **pretrained classifier** (the paper uses Yan motion classifier), extract the penultimate-layer activations, and compute the Fréchet distance between the two activation distributions.

**Intuition**: FID = the distance between two motion sets in "semantic feature space".

| FID | Intuition |
|---|---|
| 0 | perfect (the two motion distributions match) |
| 5 | very good (minor deviation) |
| 10 | moderate (motion-style drift) |
| 20+ | poor (motion clearly misaligned) |

**In the paper**:
```
reference FID ~ 4.5
uncal FID ~ 14-19
cal FID ~ 9                ← calibration brings 14-19 back to ~9, close but not full recovery
```

#### Metric 5: Diversity — generation diversity (detecting mode collapse)

**Definition**:
$$
\text{Diversity} \;=\; \frac{1}{N(N-1)} \sum_{i \neq j} \;\bigl\|\, \text{seq}_i - \text{seq}_j \,\bigr\|_2
$$

— The mean pairwise distance between $N$ generated sequences in a batch.

**Function**: detect **mode collapse** (a common generative-model failure: all generations converge to the same mode and diversity vanishes).

| Diversity | Meaning |
|---|---|
| close to reference | diverse generation, different inputs yield different motions |
| clearly below reference | partial mode contraction (partial collapse) |
| 0 | total mode collapse, all generations identical |

**In the paper**:
```
reference: ~2.5 (constant)
uncal: not reported
cal: ~1   ← 50% of reference, partial mode contraction but not catastrophic collapse
```

→ The paper candidly admits "partial mode contraction" — not hidden.

#### How the five metrics complement each other

Each metric covers only **one level** of motion quality:

```
        Joint-position accuracy (low level)
        ┌─────────────────┐
        │   MPJPE         │  ← L2 distance
        │   eval-frame    │  ← L1 distance
        └─────────────────┘
                                              
        Task-level recovery (mid level)
        ┌─────────────────┐
        │   pred recovery │  ← last-frame accuracy
        │   motion recovery│ ← whole-sequence accuracy
        └─────────────────┘
                                              
        Generation quality (high level)
        ┌─────────────────┐
        │   FID           │  ← distributional similarity in style
        │   Diversity     │  ← mode-collapse detector
        └─────────────────┘
```

→ Using five metrics simultaneously avoids any "cherry-picking on a single metric" framing. The paper requires **all five to be acceptable** to count as a pass.

#### Concrete §2.5 numbers across the five metrics

| Metric | reference | uncal | cal (FAB) | recovery |
|---|---|---|---|---|
| MPJPE growth rate / window | 0 | $+4.2\times 10^{-3}$ | $+1.7\times 10^{-3}$ | 60% slower |
| eval-frame error | $5.7\times 10^{-3}$ | $0.097$–$0.121$ | (~0.04) | ~50% recovery |
| pred recovery $r$ | 1.0 (by definition) | 0 (by definition) | $+0.383$ | 38% |
| motion recovery $r$ | 1.0 (by definition) | 0 (by definition) | $+0.548$ | 55% |
| FID | 4.5 | 14–19 | ~9 | ~50–60% |
| Diversity | 2.5 | not reported | ~1 | partial mode contraction |

→ **All five metrics show meaningful recovery**, all clear the PASS_T1 = 0.30 threshold.

#### One-sentence summary of each metric

| Metric | One-line summary |
|---|---|
| **MPJPE** | "Mean per-joint deviation from ground truth in metres" (L2, smaller is better) |
| **eval-frame error** | "Mean per-joint, per-component deviation" (L1, smaller is better) |
| **Pred recovery $r$** | "Fraction of prediction error recovered by calibration" |
| **Motion recovery $r$** | "Fraction of motion error recovered by calibration" |
| **FID** | "Distributional distance between generated motion style and real motion style" |
| **Diversity** | "How different generated motions are from each other; detects mode collapse" |

### Experimental design

**Test bed**: MSR-Action3D skeleton motion generation (**the hardest task** — every window outputs a whole motion sequence, and errors accumulate spatio-temporally).

**Action selection**: 3 archetypes
- *high arm wave* (a01) — periodic, large-amplitude
- *forward punch* (a05) — discrete strike
- *side kick* (a15) — impulsive extension

**Protocol**: 3 actions × 5 seeds = 15 runs per condition.

**Pre-registered hypotheses (Holm-corrected)**:
- **H1**: at the deepest window ($w = 49$), the calibrated error is strictly smaller than the uncalibrated error
- **H2**: the lower bound of the 95% bootstrap CI for pooled prediction recovery $r$ is > 0.30
- **H3**: same condition for pooled motion recovery $r$

**Additional stress test**: drift severity sweep $\varepsilon \in \{5, 10, 20, 30\}$ (the standard is 20).

### Results

#### Headline result: 50 windows, rock-stable

| Metric | Result |
|---|---|
| Pooled prediction recovery | $+0.383 \pm 0.08$ |
| Pooled motion recovery $@ w=49$ | $+0.548 \pm 0.15$ |
| H1, H2, H3 all pass Holm correction | ✓ |

**Crucial stability**: pooled motion recovery stays at $+0.53 \pm 0.03$ throughout $w \in [5, 49]$ — **no late-window collapse**.

#### Slope test: error-accumulation rate

- **Calibrated MPJPE growth rate**: $+1.7 \times 10^{-3}$/window
- **Uncalibrated MPJPE growth rate**: $+4.2 \times 10^{-3}$/window (**2.5× faster**)

→ Calibration **more than halves** the error-accumulation rate — extrapolated linearly to 50 windows, the gap is huge.

#### Cross-action consistency

All three archetypes show stable recovery:
- *side kick* maintains recovery $\geq 0.65$ for $w \geq 30$
- *high arm wave* moderate
- *forward punch* lower but stable

#### Drift-severity robustness

$\varepsilon \in \{5, 10, 20, 30\}$ all maintain $r \geq 0.30$ — the framework works across a 6× range of drift severities.

### Implementation details (the §2.5 "recipe")

The optimal recipe identified through pre-experiment ablation:
- **Inference engine**: IEKS (not VI, because motion generation enters the cos/sin folding regime)
- **GN iterations**: $K_\text{GN} = 5$
- **CG inner iterations**: $C_\text{CG} = 15$
- **Levenberg-Marquardt damping**: $\mu_{\text{LM},0} = 10^{-3}$
- **Posterior shrinkage**: $\sigma_q = 0.005$

— These numbers were **all committed before the 50-window run**; they are not tuned post hoc.

### Boundary statements

§2.5 is **explicit**:
- Only 3 actions are tested (out of 20 in MSR-Action3D) — cannot generalise to the whole benchmark
- $N = 5$ seeds limits Wilcoxon information (paired-$t$ is reported alongside)
- IEKS at $\varepsilon = 5$ also achieves $r \geq 0.30$, but a single action ($a05$) is slightly lower — reported faithfully

### Plain-language analysis

> "Earlier sections were snapshots; §2.5 is the first time the framework runs **continuously for one hour** (50 windows × ~1 min).
>
> The test bed is skeleton motion generation — **the hardest task**: each minute outputs a whole dance sequence, and errors accumulate spatio-temporally.
>
> **Results**:
> - The MPJPE gap to reference grows slowly at $1.7 \times 10^{-3}$ rad per window with calibration
> - Without calibration the rate is $4.2 \times 10^{-3}$ rad — **2.5× faster**
> - After 50 windows, calibrated motion recovery sits stably at $+0.53$ on a plateau
> - No 'late-window collapse' — the common dynamic-calibration failure mode does not appear
>
> **Methodological rigour**:
> - 3 action archetypes, 3 hypotheses H1/H2/H3 — all pre-registered
> - All clear Holm correction
> - The $\varepsilon$ sweep verifies the result does not depend on the specific drift severity
>
> This section answers the reviewer's question 'can it run stably for an hour?' — yes."

---

## Overall story arc — the logical chain of the paper

The five §2.x subsections are not five independent experiments — they are an **argument chain that builds layer by layer**:

```
§2.1 Drift is universal
  ↓ "OK, this is a real problem"
§2.2 Physics-informed prior makes inference more accurate
  ↓ "OK, the prior is mathematically useful"
§2.3 Calibration restores task performance + reveals the rank-anisotropy mechanism
  ↓ "OK, not only is inference more accurate, task performance comes back too;
     and we know why"
§2.4 Robust across parameters / noise / probe budget + comparison with software baselines
  ↓ "OK, it holds across many conditions, and the boundaries are stated honestly"
§2.5 50-window dynamic drift
  ↓ "OK, it works even in the hardest continuous-deployment scenario"
————————————————————————————————
Conclusion (§3 Discussion):
  "FAB physics-informed Bayesian calibration framework
   is a general solution for photonic NN deployment"
```

### The five subsections answer five progressive reviewer questions

| Reviewer question | Subsection that answers it |
|---|---|
| "Is drift a real problem or niche?" | §2.1 |
| "Is FAB prior really better at inference?" | §2.2 |
| "Does task performance recover? Across architectures?" | §2.3 |
| "Does it still work when conditions change?" | §2.4 |
| "What about continuous dynamic deployment?" | §2.5 |

Each subsection **focuses on one thing**, **does not oversell**, and **proactively states the boundary** — the canonical Nature-grade progressive argument structure.

### The combined claim of all five subsections

> "FAB physics-informed Bayesian framework:
>
> 1. Solves a **universal and unsolved** problem (§2.1)
> 2. Is more accurate at the level of **mathematical inference** (§2.2)
> 3. Restores task accuracy to 92–97% of reference across **four mainstream photonic architectures** (§2.3)
> 4. Predicts when the prior helps and when it does not, via the **rank-anisotropy mechanism** (second half of §2.3)
> 5. Is **robust across deployment conditions**, ties software baselines in the data-rich regime, and dominates them in the data-scarce regime (§2.4)
> 6. **Under real chip drift rates**, brings performance back to within 2 pp of reference (§2.4)
> 7. Operates stably under **one hour of continuous dynamic drift** (§2.5)"

---

## One-line take-away for non-experts

> "Photonic neural networks are fast and energy-efficient, but they go out of tune naturally after deployment. The paper builds a software-only 'piano tuner': it uses the factory lithography report as a physics-informed prior + 16 test signals worth of data + Bayesian inference, **automatically retuning every minute**, recovering performance from a collapse to 30% back to 92–97%. **The whole method is independent of the specific photonic architecture** — the same code works on 4 photonic architectures + 1 memristive chip."

---

## Appendix: which subsection defends against which reviewer pushback

| Possible reviewer pushback | Where the paper defends it |
|---|---|
| "Isn't drift just an engineering bug?" | §2.1 (4 architectures × 3 tasks all collapse) |
| "Is FAB just hyperparameter tuning?" | §2.2 (FAB comes from the factory lithography report; not tunable) |
| "Is FAB better just because it spends more compute?" | §2.2 sanity check (FAB uses the fewest steps) |
| "You only tested Clements?" | §2.3 (4 architectures, 16 cells) |
| "You only tested MNIST?" | §2.3 (Fashion-MNIST + MNIST, two datasets) |
| "You only tested classification?" | §2.3 (classification + reconstruction); §2.5 (motion generation) |
| "Does FAB win on every cell?" | §2.3 (honestly: 4/8 cells win + a mechanistic explanation) |
| "Change drift severity / noise / probe count, does it still work?" | §2.4 (3 sweeps + chip drift-rate projection) |
| "Is FAB only useful in stress tests, useless on real chips?" | §2.4 (proactively stated: in the chip-realistic regime, FAB-MM gap shrinks but recovery is still within 2 pp of reference) |
| "Can you compare with software baselines?" | §2.4 (output-residual ridge + NN-corrector comparison) |
| "You only test single-window; what about 50-window cumulative drift?" | §2.5 (50-window dynamic, no collapse) |
| "You only tested one action?" | §2.5 (3 archetypes, all pass Holm) |
| "Does it work on memristive substrates?" | §2.6 (cross-domain demo, the paper's last section, not expanded here) |

— Almost every subsection corresponds to the prevention of a **canonical reviewer pushback**. This is the framing philosophy of a Nature-grade paper: **answer every concern in advance**.

---

## How to use this document

### Reading mode 1: cover to cover
- Read Section 0 (10–15 min) to build vocabulary and intuition
- Read §2.1 → §2.5 in sequence, 5–10 min each
- Total time about one hour

### Reading mode 2: by reviewer role
- Look at the reviewer-pushback list in the appendix
- Pick the pushback you care about most, and jump to the corresponding subsection

### Reading mode 3: as a cheat sheet
- When discussing with peers, flip to the relevant subsection's plain-language analysis
- Memorise the one-line analysis paragraph

### Companion reading
- Intuition + piano analogy throughout: [`calibration_intuitive_guide.md`](./calibration_intuitive_guide.md)
- Mathematical derivation + matrix form: [`calibration_math_tutorial.md`](./calibration_math_tutorial.md)
- Maths prerequisites: [`calibration_math_prerequisites.md`](./calibration_math_prerequisites.md)
