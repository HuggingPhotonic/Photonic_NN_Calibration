# Photonic NN Deployment Calibration — An Intuitive Guide

> You don't need to know Bayesian inference, Kalman filtering, or matrix algebra to follow what this method does and why it works.
>
> **Central analogy**: think of a photonic chip as a piano with 56 tuning knobs.
>
> Suitable for: experimentalists, PIs, cross-disciplinary reviewers, and anyone who wants the big picture without first reading §4 in full.

---

## One-sentence overview

> A photonic chip is like a piano with 56 knobs. It was tuned to play a complex piece, but temperature and humidity slowly detune it. **The challenge**: you can only play 16 test notes to listen for how far it has drifted — so how do you tell **how much each of the 56 knobs has shifted individually**?
>
> **The paper's answer**: rely on the manufacturer's signed physics report to fill in the 40 knobs that "16 notes can't hear".

---

## 1. Why this problem is hard

Think of a photonic neural network as a very particular kind of piano:

- **56 strings** (control parameters $z$): the tension of each string corresponds to one phase shifter, one ring-resonator coupler, and so on.
- **Trained state** $z_\text{ref}$: the 56 strings are tuned to a precise combination of tensions, allowing the piano to play MNIST classification flawlessly.
- **What happens after deployment**: temperature changes cause the strings to expand and contract; long-term use slowly fatigues them; humidity warps the wooden frame slightly — **after a few hours, all 56 strings have drifted by some amount**.

Why not simply retrain? Too expensive — retraining requires the full dataset, which is not available at the deployment site, and it interrupts service.

Worse still: **you cannot play a thousand test notes**. On-chip bandwidth is limited, so you can only play **16** test notes ($K = 16$ probe inputs) and listen for how out-of-tune they are.

> **The core tension**: 56 unknown string positions vs 16 test notes (the information ceiling) → **a 40-dimensional information deficit**.

---

## 2. Piano vs real chip — a side-by-side glossary

| Real chip | Piano analogy |
|---|---|
| 56 control parameters $z$ | 56 tuning knobs |
| Forward function $h(z, x)$ | "Play a note $x$, hear sound $h$" |
| 16 probe inputs $x$ | 16 test notes (combinations of different keys) |
| Noisy observation $y$ | A noisy microphone recording of the sound |
| Drift $z \to z + \xi$ | Strings naturally going out of tune over time |
| Control $u_w$ | The tuner's act of turning a knob |
| **FAB physics-informed prior** | **The manufacturer's QC report**: "which strings drift easily, which are stable" |
| Posterior $p(z\mid y)$ | After listening to the test notes, the "guess distribution" over each string's position |
| Bayesian inference | Combining "what the manufacturer says" with "what was heard" to make the best guess |
| Closed-loop calibration | Listen → infer → turn knobs → wait → listen again → … |

All subsequent explanations rely on this analogy.

### A clarification: what is a "cell" physically?

What concrete device does each of the "56 strings" correspond to on the chip? Consider the schematic below (an 8-mode Clements MZI mesh):

```
                        cell 1     cell 2     cell 3 ...
   port 1 ─────[MZI]──────[MZI]──────[MZI]── ... ── port 1'
                  │           │           │
   port 2 ─────[MZI]──────[MZI]──────[MZI]── ... ── port 2'
                  │           │           │
   port 3 ─────[MZI]──────[MZI]──────[MZI]── ... ── port 3'
   ...
```

Each `[MZI]` block is one **cell** — the smallest repeatable unit of the network. An MZI cell consists of 2 directional couplers and 1 phase shifter, providing **two tunable parameters**:

- **$\theta$ (splitting angle)**: the cell's "splitting ratio" — how much light is sent to the upper port versus the lower port.
- **$\varphi$ (external phase)**: the phase offset at the cell's output.

| Piano analogy | Real chip |
|---|---|
| The "tension" of the $c$-th string | The $\theta$ of the $c$-th cell |
| The "effective length" of the $c$-th string | The $\varphi$ of the $c$-th cell |
| 56 strings | 28 cells × 2 params/cell = **56 parameters** |

Playing a test note ≈ injecting a probe input into the entire mesh and listening for the combined response at the output ports after all cells have acted on the light.

**Analogously**:
- In an MRR weight bank, **a cell** = "one microring + its bus waveguide".
- In a hybrid PIN, **a cell** = "one MRR + one MZI sub-component".

The physical form of a cell differs across architectures, but its **logical role is identical**: an independent physical unit with a few tunable parameters.

---

## 3. Key intuition I: the physics-informed prior tells you "which strings drift easily"

If you have **no prior knowledge whatsoever**, then 16 test notes can at best resolve the offsets of 16 strings. The remaining 40 strings are completely inaudible — they could have moved in any direction.

**But you already know the manufacturer's specifications for this piano**:
- The factory holds the "string-tension knobs $\boldsymbol\theta$" tightly (lithography constrains the splitting angle to ±0.095 rad).
- The factory has loose control over the "timbre knobs $\boldsymbol\varphi$" (the external phase has a wide range of freedom, up to ±1.8 rad).

Intuitively: **no matter how much these 28 $\boldsymbol\theta$ knobs drift, they can't drift far; the 28 $\boldsymbol\varphi$ knobs, on the other hand, can wander wildly**.

> **Key insight**: the physics-informed prior is not a "subjective guess" — it is a **manufacturer-signed, known constraint**. Lithography-measured tolerances are physical fact.

### Why $\sigma_\theta$ is so small and $\sigma_\varphi$ so large — the physical origin

These two numbers ($\sigma_\theta \approx 0.095$ rad versus $\sigma_\varphi \approx 1.81$ rad) differ by a factor of **19** — a difference dictated by physics, not by "poor factory management" and not by hyperparameter tuning in the paper.

**Why tension $\theta$ is stable**:
- $\theta$ is set by the **gap** of the directional coupler (the spacing between two waveguides).
- The gap is a sub-wavelength structure of a few hundred nanometres.
- A precision lithography tool can hold the gap to **±10 nm**.
- A 10 nm geometric variation corresponds to a $\theta$ change of only about **0.1 rad**.
- → physically "lithography-bound".

**Why length $\varphi$ is unstable**:
- $\varphi$ is set by the **propagation length** $L$ of the phase shifter via $\varphi = \beta \cdot L$.
- $L$ is a structure of tens of micrometres (**tens of thousands of nanometres**).
- Even if the factory can hold $L$ to $\pm 500$ nm (already a precise figure),
- $\beta$ (the propagation constant of the light) is approximately **0.01 rad/nm**.
- so the raw $\sigma_\varphi^\text{raw} = \beta \cdot \sigma_L \approx 0.01 \times 500 = 5$ rad.
- This is **larger than a full $2\pi$ period**, meaning $\varphi$ has no idea which period it sits in.

**What is the "which-period" problem**: phase is cyclic, so $\varphi$ and $\varphi + 2\pi$ are physically equivalent (cosine periodicity). When the raw $\sigma_\varphi$ exceeds $\pi$, $\varphi$ becomes **almost uniformly distributed** on $[-\pi, \pi]$ — you have no idea where on the circle it lies.

The standard deviation of a uniform distribution on $[-\pi, \pi]$ is $\pi/\sqrt 3 \approx 1.81$ rad, which is the origin of the paper's $\sigma_\varphi = \pi/\sqrt 3$.

**Piano analogy**:

| Analogy | Physical correspondence |
|---|---|
| The factory can precisely measure the "thickness" of a string (→ tension) | The gap is a sub-wavelength precision structure, lithography ±10 nm |
| But cannot measure which vibration period the string's "exact length" corresponds to | The accumulated path-length error exceeds the $2\pi$ phase period |
| You know the tension precisely → tension knobs are "tight" | $\sigma_\theta$ is small |
| You have no idea which period the string is in → length knobs are "loose" | $\sigma_\varphi$ is large (wraps to a uniform distribution) |

— **$\sigma_\theta \ll \sigma_\varphi$ is a gift from physics**, not a design choice. The FAB prior simply **computes** this gift into a numerical value, nothing more.

---

## 4. Key intuition II: test notes + manufacturer report = complete information

There is a **wonderful physical coincidence** here (which is not really a coincidence, but a consequence of physics):

**The $\boldsymbol\theta$ knobs happen to be precisely the part that the test notes "cannot hear well"!**

Why? In the chip's output formula, $\boldsymbol\theta$ enters through $\sin\theta \cos\theta$. At small angles, the derivative is small, so $\boldsymbol\theta$ contributes weakly to the output. **The "audible signal" of the 16 test notes therefore lands mostly on $\boldsymbol\varphi$**.

Putting this together, here is who is responsible for what:

| String type | Can the data (test notes) hear it? | Does the factory report constrain it? | Who locates it? |
|---|---|---|---|
| $\boldsymbol\varphi$ (timbre, 28 strings) | **Yes** (data-strong) | Not really (prior weak) | **The data tells you** |
| $\boldsymbol\theta$ (tension, 28 strings) | **No** (data-weak) | Tightly (prior strong) | **The prior tells you** |

— **complementary**! The data handles the 28 strings it can handle; the prior handles the 28 it can handle; **all 56 strings get pinned down**.

> **This is what the paper repeatedly calls "information-theoretic alignment with the task-gradient subspace"**:
> the directions in which the prior is "hard" are precisely the directions the data "cannot hear".

**Counterexample**: replace this with an "isotropic prior" (every string equally loose), and the $\boldsymbol\theta$ direction becomes "weak prior + weak data" — leaving you completely in the dark about how much it has drifted. The posterior over $\boldsymbol\theta$ says "any value is fine", which is equivalent to no calibration at all.

This is why the paper insists that the FAB prior must be **anisotropic** ($\sigma_\theta \ll \sigma_\varphi$) — an isotropic prior throws away the crucial "alignment".

---

## 5. The inference engine: how to recover drift from test notes

You now have:
- the auditory data $\mathbf y_w$ from 16 test notes,
- the manufacturer-signed string-tightness report $\Sigma_\text{prior}$.

How do you fuse them into a "best guess of where the 56 strings currently sit"?

In principle there is a formula (Bayes' theorem), but the chip's forward map is **nonlinear** and the formula cannot be evaluated directly. The paper uses two approximations.

### 5a. VI (Variational Inference) — "Fit a Gaussian curve"

**The VI idea**: the true posterior shape is unknown, but I'll **assume it looks like a Gaussian curve** (the familiar bell shape) and then tune the Gaussian's centre and width to **match the true posterior as closely as possible**.

Analogy: you don't know the exact contour of an unknown mountain, but you know it is roughly bell-shaped. So you fit it with an "idealised bell" and adjust the centre and width until it most resembles the true mountain.

**How is it tuned?** Using an objective called the ELBO (you don't need its precise formula — only the fact that it measures "how well the Gaussian curve fits the true posterior"). An optimiser such as Adam adjusts iteratively until convergence.

**Strengths of VI**: simple and reliable. Whenever the true posterior is approximately unimodal Gaussian, VI gives a decent approximation.

### 5b. IEKS (Iterated Extended Kalman Smoother) — "Re-linearise carefully and zoom in repeatedly"

VI **breaks down** in one specific scenario: **cos/sin folding**.

What is folding? Take the microring resonator (MRR): its output formula contains $\cos\varphi$, and $\cos$ has period $2\pi$:

$$\cos(\varphi) \;=\; \cos(\varphi + 2\pi) \;=\; \cos(\varphi + 4\pi) \;=\; \ldots$$

So "the timbre knob turned 0 degrees" and "turned a full revolution back to 0" produce identical sounds at the microphone. **The instrument simply cannot distinguish them**.

**The consequence**: the true posterior has **multiple equally tall peaks** (one every 360°). VI assumes a unimodal Gaussian and cannot capture the multimodality → it converges on one peak and misses the others → its mean drifts far from the truth.

**The IEKS strategy**: abandon "fit a single bell shape globally" and instead **finely linearise around the current best guess**.

The workflow resembles a hill-climb to find the lowest point:
1. Start: the prior mean (a hazy initial guess).
2. Look at the "local slope" at the current point (compute the Jacobian).
3. Take a step along the slope (Kalman update formula).
4. Look at the slope at the new point and take another step.
5. Settle on a nearby peak.

This is a deterministic "greedy hill-climb" — it is not knocked off course by VI's stochastic gradient noise, and even when the posterior is multimodal it converges stably to **the peak nearest the starting point**.

**Comparison**:

| | VI | IEKS |
|---|---|---|
| Analogy | Photograph the mountain from a distance | Walk over and feel it |
| Suited to | Smooth terrain | Complex (multimodal) terrain |
| Speed | 100–500 Adam steps | 5–10 Gauss–Newton steps |

### 5c. When to use which

§4.2 of the paper gives the precise switching condition:
- **Mild regime** ($\boldsymbol\varphi$ uncertainty is small, far from folding) → VI is fast and accurate.
- **Heavy drift** ($\boldsymbol\varphi$ uncertainty $> \pi$, cos/sin folding active) → switch to IEKS.

You can think of it this way: if the piano has drifted only slightly, observing from a distance is enough; if it has drifted heavily and you can no longer tell middle C from C an octave up, you must walk closer and feel it.

---

## 6. Feedback control: knowing the drift, how to correct it

After inference you have a posterior: a best guess $\boldsymbol\mu_w$ for each string plus an uncertainty $\Sigma_w$.

### 6a. Naive tuning

The most direct strategy: turn each knob back by however much it has drifted.
$$u_w \;=\; -\bigl(\boldsymbol\mu_w - z_\text{ref}\bigr)$$

**The problem**: if your "heard offset" is itself unreliable ($\Sigma_w$ is large), forcing the knob back may overshoot.

### 6b. The paper's posterior-shrinkage tuning

**Tune in proportion to confidence**:

- You are **highly confident** about a string's offset → **turn boldly**.
- You are **uncertain** → **turn gently**.
- Along directions where the prior is tight ($\boldsymbol\theta$) → **turn more** (because you trust the physics in that direction).
- Multiply by a safety factor $\alpha < 1$ to avoid one-shot overshoot.

**Analogy**: driving in heavy fog. You roughly know where you are but are unsure → turn the steering wheel slowly; in clear weather, you can see ahead → accelerate normally.

---

## 7. End-to-end pipeline: what happens in each window

Putting all the pieces together. For each window $w$ (about one minute, corresponding to one calibration cycle):

```
┌──────────────────────────────────────┐
│  Step 1: Predict from previous       │
│           window's posterior         │
│           (q_{w-1} + natural drift)  │
│                                      │
│  Obtain this window's prior π_w⁻     │
└──────────────────────────────────────┘
                  │
                  ▼
┌──────────────────────────────────────┐
│  Step 2: Play 16 test notes,         │
│           record the response        │
│           y_w = the recording        │
└──────────────────────────────────────┘
                  │
                  ▼
┌──────────────────────────────────────┐
│  Step 3: Inference engine            │
│           (VI or IEKS)               │
│           Fuse prior + data          │
│                                      │
│  Obtain posterior q_w                │
│   = best guess + uncertainty         │
│     for each string                  │
└──────────────────────────────────────┘
                  │
                  ▼
┌──────────────────────────────────────┐
│  Step 4: Compute control u_w         │
│   = "knob turn weighted by           │
│       confidence"                    │
└──────────────────────────────────────┘
                  │
                  ▼
┌──────────────────────────────────────┐
│  Step 5: Chip applies u_w            │
│           Then waits to next window  │
│           (natural drift ξ accrues)  │
└──────────────────────────────────────┘
                  │
                  └─────► Back to Step 1 (next window)
```

The whole loop is **fully automated**, requires no retraining of the network, and does not need the full dataset.

---

## 8. Why the same pipeline works for any "instrument" (architecture independence)

One of the paper's most important engineering contributions: **switching chips does not require rewriting the code**.

Looking at steps 1–7 above:
- "How to listen (forward map $h$)" depends on the chip ← MZI, MRR, and hybrid PIN are all different.
- "The manufacturer's report" depends on the chip ← different devices have different geometric tolerances.

**However**:
- the ELBO formula (used by VI),
- the Kalman gain formula (used by IEKS),
- the control law,
- the sequential propagation,

— **none of these depend on which chip you swap in**.

**Analogy**:
> A tuner's ear and tuning logic (how to listen → how to judge → how to adjust) are independent of the instrument. Swap a piano for a violin or a saxophone, and the tuner's "auditory theory" still applies. The only changes are:
> - 56 strings on the piano / 4 on the violin / 23 keys on the saxophone,
> - each instrument detunes differently (different manufacturer reports).

The paper demonstrates that the same calibration framework transfers directly to four photonic architectures (Clements / Reck MZI mesh / MRR weight bank / hybrid PIN) plus a memristive PCM crossbar with a completely different physical substrate — **without modifying a single line of inference code** — only the forward map $h$ and the FAB-prior construction pipeline change.

---

## 9. Concrete numbers (piano → real chip mapping)

Translating the numbers from the 8-mode Clements MZI mesh in the paper into the piano version:

| Piano version | Real chip |
|---|---|
| 56 strings | 28 splitting angles θ + 28 external phases φ |
| Play 16 test notes | 16 probe inputs ($K = 16$) |
| Listen to a recording (10 frequency bins per note) | 16 × 10 = 160-D output (10-D MNIST logit × 16 probes) |
| Factory string-tension error ±10 nm | $\sigma_g = 10$ nm (lithography gap tolerance) |
| Factory string-length error ±500 nm | $\sigma_L = 500$ nm (lithography length tolerance) |
| Tension-knob "stiffness" | $\sigma_\theta = 0.095$ rad |
| Timbre-knob "stiffness" | $\sigma_\varphi \approx 1.81$ rad |
| Tension is about 370× stiffer than timbre | $\sigma_\theta^{-2} / \sigma_\varphi^{-2} \approx 370$ |
| Drift speed | $\sigma_\xi = 0.02$ rad / window |
| Microphone noise | normalised $\sigma_\eta \approx 10^{-3}$ |
| One window = how long | about one minute |
| Total observation duration | 50 windows ≈ 1 hour |

**Result** (Fig. 1e of the paper):

| Strategy | MNIST accuracy after 1 hour |
|---|---|
| No calibration (let the piano drift on its own) | 71% → 30% (close to chance) |
| Calibration with FAB prior | 71% → 66% (largely preserved) |
| Calibration with isotropic prior (control) | 71% → 40% (much worse) |
| Oracle (idealised, true state known) | 71% → 71% |

— **FAB preserves 26 percentage points more accuracy than the isotropic prior**. This is the practical payoff of information alignment.

---

## 10. Five frequently asked questions

**Q1: Why not just retrain?**

A: Retraining requires the full MNIST training set (60K samples) and backpropagation; the deployment site has no data and cannot afford the time. Calibration uses only 16 probes, once per minute. **It is the only viable approach at the deployment stage.**

**Q2: How are the 16 probes chosen?**

A: The paper uses "adaptive probes": at each step it selects the 16 inputs that maximise current posterior information (akin to Bayesian active learning). Typically the $K$ most informative inputs are pre-selected on the oracle.

**Q3: When does calibration fail?**

A: When the deployed "actual factory state" deviates from the prior centre by more than ~2σ (the paper calls this the deployment envelope). Physically this means the chip is damaged or the process variation is enormous, beyond the tolerance of the "original chip". **This is a physical boundary, not a bug** — §4.6 of the paper quantifies this envelope.

**Q4: How does this differ from a standard Kalman filter?**

A: A Kalman filter assumes a linear forward map and Gaussian noise. In calibration, $h$ is highly nonlinear (cos/sin), so at minimum one needs an EKF (Extended Kalman) or UKF (Unscented Kalman); under cos/sin folding one needs IEKS (iterated extended). **VI is a separate route** (variational rather than Kalman) that is more accurate than Kalman when the linearisation is good. The paper switches between VI and IEKS by regime.

**Q5: What if the prior is wrong?**

A: The prior comes from FDTD simulation plus lithography tolerance measurements. Both have uncertainty. If the prior deviates from the true factory distribution by more than ~2σ, calibration degrades to baseline (equivalent to using no prior). The stress tests in §4.6 of the paper give a quantified envelope — that is, **the cost of a wrong prior is bounded and measurable**.

---

## 11. The whole story in one diagram

```
┌─────────────────────────────────────────────────────────┐
│                                                         │
│   The piano has 56 strings                              │
│   You can only listen to 16 test notes                  │
│   You don't know how far each string has drifted        │
│                                                         │
│         ┌──────────────────┬──────────────────┐         │
│         ▼                  ▼                  ▼         │
│                                                         │
│   ┌──────────┐      ┌──────────┐       ┌──────────┐    │
│   │ Test     │  +   │ Factory  │   →   │ Inference│    │
│   │ notes    │      │ report   │       │ engine   │    │
│   │ (16)     │      │ (FAB     │       │ (VI/IEKS)│    │
│   │ data on:φ│      │  prior)  │       │          │    │
│   │ data off:θ│     │ tight: θ │       │          │    │
│   │           │     │ loose: φ │       │          │    │
│   └──────────┘      └──────────┘       └──────────┘    │
│        │                  │                   │         │
│        └─── complementary ┘                   │         │
│                                               ▼         │
│                                       ┌──────────────┐  │
│                                       │ Best estimate│  │
│                                       │ + uncertainty│  │
│                                       │ for 56 strings│ │
│                                       └──────────────┘  │
│                                               │         │
│                                               ▼         │
│                                       ┌──────────────┐  │
│                                       │ Tuner turns  │  │
│                                       │ knobs (by    │  │
│                                       │ confidence)  │  │
│                                       └──────────────┘  │
│                                               │         │
│                                               ▼         │
│                                       Piano back near   │
│                                       original tune     │
│                                       (loop next minute)│
│                                                         │
└─────────────────────────────────────────────────────────┘
```

---

## 12. Three takeaways

1. **The physics-informed prior is not "regularisation" — it is "blind-spot completion"**. The directions the data cannot hear, the physics-informed prior anchors for you — provided the prior is **anisotropic** (the "stiffness" of each string differs). An isotropic prior is no better than no prior.

2. **The inference engine is chosen by the terrain**. Smooth terrain → use VI (a single bell-shaped fit); cos/sin folding makes the terrain multimodal, so switch to IEKS (climb to the nearest peak).

3. **The whole method is independent of the chip**. Switching instruments only changes the "forward function" and the "manufacturer report"; the tuner's ear and tuning logic (VI / IEKS / control law) do not change by a single line — this is the paper's most important engineering contribution.

---

> **Companion reading**: for a complete mathematical derivation in matrix form, see [`calibration_math_tutorial.md`](./calibration_math_tutorial.md).
