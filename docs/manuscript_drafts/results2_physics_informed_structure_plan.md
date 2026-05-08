# Results II 实验方案（专家评审通过版）

## 1. 这一节真正要回答的问题

本节的目标不是单独证明 `fabrication prior` 一定优于所有 baseline，而是回答：

> **physics information 对在线贝叶斯推理究竟起什么作用，以及这种作用如何转化为更稳定的部署校准。**

在当前在线校准问题中，物理信息并不只有一类，而是同时存在于三个位置：

1. `static prior`
   - 对应 fabrication-induced persistent residuals
   - 即芯片相关、缓慢变化、持续存在的静态偏差
2. `transition model`
   - 对应 thermal drift / control-induced disturbance 的动态演化
   - 即状态转移中的物理结构
3. `likelihood`
   - 对应 photonic transfer physics 和 readout model
   - 即 forward model 与 measurement model

因此，Results II 的正确问题应该是：

> 在固定 photonic likelihood 的前提下，引入 physics-informed static prior 与 physics-aware transition，是否能够提高 identifiability，并进一步提升 calibration stability。


## 2. 旧实验方案的问题是什么

旧方案的核心问题不是“结果不好看”，而是**实验定义与论文主旨不对齐**。

### 2.1 Claim 和实验对象不一致

论文总主旨是 `physics-informed Bayesian inference`，但旧实验主要只比较三种 prior：

- wide isotropic
- moment-matched isotropic
- physics-informed prior

这等于把全部物理信息都压缩成 `fabrication prior` 的比较。  
这会导致 Results II 无法回答“physics information 对推理的作用是什么”，最多只能回答“fabrication prior 在某些设置下有没有帮助”。

### 2.2 旧 prior 曾经没有定义在正确的 latent 上

在修正之前，`physics-informed prior` 并没有真正定义在当前使用的 `effective layer-wise residual latent` 上，而是从 fabrication statistics 粗略映射成两个常数尺度。  
这样即便结果不理想，也无法区分：

- 是 physics prior 思想本身无效
- 还是 prior 与实际推理 latent 失配

### 2.3 旧主场景把 static prior 和 dynamic confounder 混在一起

旧方案直接在 `mixed` regime 下比较 prior。  
但在 `mixed` 条件下，误差来源同时包含：

- static fabrication residual
- thermal drift
- control noise
- dynamic diffusion
- readout noise

而 `fabrication prior` 天然只对应 persistent static component。  
如果主实验一开始就放在 mixed 条件下，static prior 的作用会被 dynamic disturbance 淹没，机制证据不干净。

### 2.4 static 与 dynamic 在概率结构上没有被彻底解耦

当前代码中，calibrator 已经显式区分了：

- `static latent`
- `dynamic latent`

但如果 dynamic 仍继承 fabrication-scale prior，那么：

- `fabrication prior` 的作用
- `transition physics` 的作用

就仍然会混在一起，无法进行组分归因。

### 2.5 极低预算点接近退化，不适合作为主结论

当前 Clements setting 下，`budget=4` 更接近几乎不可识别的边界点。  
在这样的点上要求 physics prior 稳定压过 isotropic，不符合第一性原理。

因此，旧实验可以作为内部诊断，但不足以作为主文中“physics information improves inference”的干净证据。


## 3. 当前通过评审后的总体思路

Results II 不再写成单纯的“prior-only comparison”，而写成：

> **Physics-informed structure improves identifiability and calibration stability.**

这里的 `physics-informed structure` 指：

- fabrication-informed static prior
- physics-aware dynamic transition
- fixed photonic likelihood

本节实验要分两层证据：

1. **机制层**
   - 哪一类物理信息改善了可识别性
2. **过程与任务层**
   - 这种可识别性改善是否转化为更稳定的在线 calibration


## 4. 需要满足的建模前提

在正式实施 Results II 之前，实验代码必须满足以下结构约束：

1. `fabrication-informed prior` 只作用于 `static latent`
2. `dynamic latent` 只由 transition model 约束
3. `likelihood` 固定为 photonic transfer + readout physics
4. 所有 ablation 共享：
   - inference engine
   - optimizer
   - VI steps
   - initialization
   - probe bank
   - truth seed
   - control rule

只有在这些条件满足后，组分归因才是可信的。


## 5. 主比较矩阵

Results II 主文不再只比较三种 prior，而是比较四种 `inference structure`：

| 组别 | Static Prior | Dynamic Transition | Likelihood | 作用 |
|---|---|---|---|---|
| Full Physics | fabrication-informed | physics-aware | fixed physics likelihood | 完整 physics-informed inference |
| No Static Physics | moment-matched isotropic | physics-aware | fixed physics likelihood | 去掉 static physics |
| No Transition Physics | fabrication-informed | generic random walk | fixed physics likelihood | 去掉 dynamic physics |
| No Static + No Transition | moment-matched isotropic | generic random walk | fixed physics likelihood | 去掉两类额外物理结构 |

Extended Data 中再补：

| 组别 | 用途 |
|---|---|
| Wide Isotropic | 排除“只是更强正则化” |
| Permuted Static Prior | 排除“任意结构都有效” |
| No Prior | negative control，不进入主因果比较 |


## 6. 子实验设计

### Exp-A: Static Identifiability Mechanism

**目的**  
隔离 `static prior` 对 persistent residual identifiability 的作用。

**场景**  
使用 `fabrication-dominated` deployment regime。  
这里不是否认真实在线噪声，而是为了在机制层面先回答：当 persistent residual 是主要不确定性来源时，static physics prior 是否真的减少后验歧义。

**比较组**  

- Full Physics
- No Static Physics

**固定不变**  

- likelihood
- transition model
- optimizer
- VI steps
- initialization
- probe bank
- truth seed

**主要指标**

- static-latent RMSE
- pre-control operator mismatch
- posterior concentration / posterior spread

**解释目标**

- 证明 physics-informed static prior 主要改善的是 `persistent residual state` 的识别，而不是“万能地解释所有在线扰动”


### Exp-B: Whole-Inference Budget Sweep

**目的**  
在真实在线 `mixed` regime 下，看完整 physics-informed inference 是否更稳、更准。

**场景**  
使用 `mixed` deployment regime。  
这是主文最接近真实 deployment 的实验。

**比较组**

- Full Physics
- No Static Physics
- No Transition Physics
- No Static + No Transition

**budget 设计**

- 主文建议展示：`8, 16, 32, 64`
- `budget=4` 放 Extended Data，作为近退化边界，不作为主文支撑点

**主要指标**

- pre-control operator mismatch
- post-control operator mismatch
- recovery ratio

**解释目标**

- 回答在真实 online regime 下，physics information 是否提升整体 inference 质量
- 区分 static physics 和 transition physics 的贡献


### Exp-C: Repeatability and Calibration Stability

**目的**  
把“stable”量化成分布和轨迹，而不是只看平均值。

**场景**

- `mixed`
- 预算固定在 `budget=8`
  - 当前 quick check 表明这里仍是 measurement-limited，但不完全退化

**随机性来源**

- measurement noise realization
- probe subset
- VI random seed

**比较组**

- Full Physics
- No Static Physics
- No Transition Physics
- No Static + No Transition

**主要指标**

- final recovery ratio 的均值与方差
- final post-control operator mismatch 的分布
- convergence speed
- failure rate
- control oscillation

**解释目标**

- 证明 physics information 不仅影响最终值，也影响 calibration 的 run-to-run stability


### Exp-D: Dynamic Stress Test

**目的**  
证明 dynamic physics 的优势主要在更困难的在线条件下出现。

**场景**

- `mixed`

**比较重点**

- Full Physics
- No Transition Physics
- No Static + No Transition

**建议扫描维度**

- dynamic drift magnitude
- readout noise

如资源有限：

- 主文做 1D stress curve
- Extended Data 补 2D heatmap

**主要指标**

- post-control operator mismatch
- recovery ratio
- failure rate

**解释目标**

- 证明当 deployment 更 noisy、更 drifting 时，transition physics 对稳定性尤其重要


## 7. 可视化方案

### Fig. 2a: Physics-Informed Inference Decomposition + Static Posterior Slice

这张图分两部分：

1. 左侧：推理结构示意图
   - `static prior`
   - `transition`
   - `likelihood`
2. 右侧：`fabrication-dominated` 下的 static posterior slice
   - 比较 Full Physics 与 No Static Physics
   - 标出 `z_true`
   - 背景画 measurement objective
   - 叠加 posterior-surrogate contour

**目的**

- 让审稿人明确看到：physics information 不是只有 prior
- 同时给出 static identifiability 的机制证据


### Fig. 2b: Mixed-Regime Budget Sweep

**横轴**

- calibration budget

**纵轴**

- pre-control operator mismatch

**曲线**

- Full Physics
- No Static Physics
- No Transition Physics
- No Static + No Transition

**目的**

- 证明 physics-informed inference 在 measurement-limited regime 下更有优势


### Fig. 2c: Calibration Trajectory

**横轴**

- online calibration window / iteration

**纵轴**

- recovery ratio 或 post-control operator mismatch

**绘制方式**

- 多条细线：重复实验
- 粗线：均值
- 阴影：标准差

**目的**

- 展示稳定性来自过程，而不是只来自 final mean


### Fig. 2d: Final Outcome Distribution

**建议使用**

- violin plot
- box plot
- swarm plot

**纵轴**

- last-3-window mean recovery ratio
  或
- final post-control operator mismatch

图中同时标注：

- failure rate

**目的**

- 用分布而不是均值支撑 “stability”


## 8. Extended Data 方案

### ED-A: Extreme Low-Budget Boundary

- 展示 `budget=4`
- 用来说明极低预算下问题本身接近退化
- 不是 physics information 无效，而是 inference 几乎不可识别

### ED-B: Negative Controls

- Wide Isotropic
- Permuted Static Prior
- No Prior

用来排除：

- 只是正则更强
- 任意结构都有效

### ED-C: Stress Heatmap

- dynamic drift magnitude × readout noise

### ED-D: Static vs Dynamic Error Decomposition

- 分别展示 static component 和 dynamic component 的误差变化


## 9. 主文和边界表述建议

### 可以支持的表述

- `Physics-informed structure improves identifiability and calibration stability in online photonic inference.`
- `Fabrication-informed static priors improve persistent-state identifiability.`
- `Physics-aware transition models improve calibration robustness under drifting deployment conditions.`

### 不应支持的表述

- `Fabrication prior alone constrains the whole inference.`
- `Physics-informed prior is universally superior under all budgets and all deployment conditions.`

### Results II 中应明确写出的边界

- `budget=4` 这类极低预算点接近退化边界，不应作为主文核心结论支撑
- 在强 mixed dynamic regime 下，static prior 的作用会被 dynamic disturbance 部分掩盖
- 因此 Results II 的结论应当是“physics-informed structure 的作用可分解、可归因、且 regime-dependent”，而不是单一 prior 的普适优势


## 10. 当前方案相对于旧方案的根本改进

旧方案问的是：

> `fabrication prior 有没有用`

新方案问的是：

> `physics information 通过 static prior、transition、likelihood 分别如何作用于 inference，并如何转化为更稳定的 calibration`

这使 Results II 与论文标题和主旨重新对齐：

- 框架层面是 `physics-informed Bayesian inference`
- 本节则是对其中关键物理结构的机制性归因


## 11. 实施顺序建议

1. 先在代码中完成 `static prior` 与 `dynamic transition` 的彻底解耦
2. 再实现四组主比较
3. 先跑 Exp-A 的机制验证
4. 再跑 Exp-B / Exp-C / Exp-D 的正式结果
5. 最后统一生成 Fig. 2 与 Extended Data 图


## 12. 一句话总结

Results II 不应再被写成单纯的 prior ablation；  
它应被写成：

> **在完整 physics-informed Bayesian online calibration 框架中，static prior 与 dynamic transition 分别如何改善 identifiability 与 calibration stability。**


## 13. B+C Reframing (Post Phase-0 Review)

### Key findings from Phase 0 review (43/187 experiments):

**Data facts:**
1. Under fabrication-dominated noise (mechanism experiment), full_physics wins on ALL metrics:
   - static_rmse_theta: 0.039 vs 0.047 (17% better)
   - static_rmse_phi: 0.347 vs 0.448 (23% better)
   - post_control_mismatch: 0.925 vs 1.431 (35% better)
   - mean_est_error_norm: 5.09 vs 7.37 (31% better)

2. Under mixed noise (budget sweep), fabrication_scale prior has LOWER recovery_ratio than weak_gaussian at EVERY budget:
   - Budget 8: 0.617 vs 0.876
   - Budget 16: 0.197 vs 0.641
   - Budget 32: 0.203 vs 0.334
   - Budget 64: 0.030 vs 0.008 (both near zero -- convergence to failure)

3. Root cause: fabrication_scale prior has dynamic_rmse_theta 2.0-2.5x HIGHER than weak_gaussian at all budgets:
   - Budget 8: 0.141 vs 0.057
   - Budget 16: 0.165 vs 0.074
   - Budget 32: 0.168 vs 0.076
   This is NOT a bug -- it's a structural limitation of the additive residual model z = z_static + z_dynamic where VI optimization couples static and dynamic through the shared data likelihood.

4. The static_rmse_theta IS consistently better for fabrication_scale (2-16% improvement), confirming the prior works at component level.

### Revised claims for S2.2:

**Supported claims (Path C -- regime-specific):**
- Physics-informed priors significantly improve component-level identifiability under fabrication-dominated noise
- The improvement is robust across all measured metrics (RMSE, mismatch, estimation error)
- The advantage comes from structural alignment between prior and dominant noise source

**Novel finding claims (Path B -- tradeoff):**
- Under mixed deployment noise, the fabrication-scale prior creates a static-dynamic tradeoff
- Static parameter identification improves (2-16% across budgets) but dynamic tracking degrades (2-2.5x worse RMSE)
- This tradeoff causes net-negative task-level recovery when temporal drift is a significant noise component
- The finding reveals a fundamental limitation of additive latent decomposition models with strong component-level priors

**Withdrawn claims:**
- ~~Physics-aware transition improves calibration stability~~ (near-zero effect, correlated with prior type not transition)
- ~~Combined physics structure is best at low budget~~ (reversed: baseline dominates at all budgets)
- ~~High-budget convergence~~ (convergence to failure, not success)

### Revised visualization plan:

Fig 2a: Mechanism evidence (fabrication-dominated regime) -- bar chart
Fig 2b: Static vs dynamic RMSE tradeoff -- dual panel by budget
Fig 2c: Recovery ratio budget sweep -- honest picture with error bars
Fig 2d: Tradeoff scatter (static RMSE vs dynamic RMSE, colored by prior)

### Paper framing:

The narrative should be:
1. OPEN: "We test whether physics-informed inference structure improves deployment calibration"
2. MECHANISM: "Under fabrication-dominated noise, the physics-informed prior provides clear identifiability gains" (Fig 2a)
3. TRADEOFF: "Under mixed deployment noise, a fundamental tradeoff emerges" (Fig 2b, 2c)
4. INSIGHT: "The additive residual model couples static and dynamic estimation through the data likelihood, so that a strong prior on one component constrains the other" (Fig 2d)
5. BOUNDARY: "The physics-informed prior is most effective when the noise source it models dominates; when multiple noise sources compete, the prior's benefit on its target component does not translate to overall task recovery"
6. IMPLICATION: "This motivates future work on decoupled latent models or hierarchical priors that can independently regularize static and dynamic components"
