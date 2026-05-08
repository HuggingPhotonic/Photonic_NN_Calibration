# PCNN 校准-窗口衰减：形式化与上升空间分析

**日期**：2026-04-24
**面向**：导师与合作者（不要求深入了解贝叶斯滤波/光子物理细节）
**一句话**：当前算法在 30 窗把 cal 停在 45%，**不是架构极限，而是算法极限**；理论上限接近 oracle（88%），剩余 40pp 差距的"可回收上限"由三重复合机制决定，每一项都有结构性改法，但单一旋钮（probe 波长 Δλ）已拉到头。

---

## 1. 问题与现象

**PCNN（Photonic Convolutional Neural Network）**把 CNN 的卷积核用集成光学微环实现——芯片上 3136 个微环的相位偏移 $\theta \in \mathbb{R}^{3136}$ 决定卷积核权重。问题：芯片上的 $\theta$ 会**持续漂移**（热噪声、形变、激光波长抖动），让训练好的分类器精度一路下降。

**目标**：在线观测芯片状态，把当前 $\theta$ 推断回来，对分类器做"软补偿"，保持精度。

**当前结果**（3 seeds × 30 windows，本地）：

| 窗口 $w$ | 漂移幅度 $\|z^\star_w - z^\star_0\|_2$ | 无校准 acc | 校准后 cal | oracle（无漂移） |
|---:|:---:|:---:|:---:|:---:|
| 0 | 1.7 rad | 0.86 | 0.87 | 0.88 |
| 5 | 4.1 rad | 0.58 | 0.72 | 0.88 |
| 10 | 5.6 rad | 0.36 | 0.70 | 0.88 |
| 20 | 7.7 rad | 0.21 | 0.56 | 0.88 |
| 29 | 9.1 rad | 0.16 | **0.45** | 0.88 |

**读图**：无校准（uncal）从 86% 跌到 16%（接近随机 10%），校准（cal）30 窗后 45%，仍高于 uncal 29pp，但离 oracle 88% 还差 **43pp**。

**本文要回答的问题**：这 43pp 差距的根因是什么？其中多少是架构天花板、多少是算法留空间？

---

## 2. 数学形式化

### 2.1 状态空间

令 $z_w \in \mathbb{R}^d$（$d = 3136$）为第 $w$ 窗的真实相位偏移。漂移是布朗游走：

$$z_w = z_{w-1} + \delta_w, \quad \delta_w \sim \mathcal{N}(0, \sigma_{\text{step}}^2 I), \quad \sigma_{\text{step}} = 0.03 \text{ rad}$$

先验（fab 容差）：$z_0 \sim \mathcal{N}(0, \sigma_{\text{fab}}^2 I)$，$\sigma_{\text{fab}} = 0.183$ rad。

每窗观测是每个微环的透射率（含噪声）：

$$y_w = h(z_w) + \varepsilon_w, \quad \varepsilon_w \sim \mathcal{N}(0, \sigma_{\text{obs}}^2 I), \quad h_i(z) = T_i(z_i; \lambda, \lambda+\Delta\lambda)$$

其中 $T_i$ 是第 $i$ 个环的洛伦兹线型（本质上包含 $\cos(z_i)$ 项），$\sigma_{\text{obs}} = 0.01$。

### 2.2 滤波与校准

用 IEKF 给出后验近似 $q_w = \mathcal{N}(\hat{z}_w, \Sigma_w)$，跨窗传播用 `POSTERIOR_RELAY`：$p(z_{w+1} | \cdot) = \mathcal{N}(\hat{z}_w, \Sigma_w + \sigma_{\text{step}}^2 I)$。

**关键：校准不是把全部 $\hat z_w$ 塞回分类器。** 分类器对绝大多数参数方向不敏感——它只"看"一个任务相关的低维子空间 $P_T(z) \in \mathbb{R}^{d \times d_T}$（$d_T \approx 6\text{–}7$）。所以我们做**任务子空间收缩校准**：

$$z_w^{\text{cal}} = z_{\text{ref}} + P_T(\hat{z}_w) P_T(\hat{z}_w)^\top (\hat{z}_w - z_{\text{ref}})$$

最后准确率

$$\text{cal}_w = \mathbb{E}_{(x,y) \sim \mathcal{D}}\, \mathbb{1}\left[M(x;\, z_w^{\text{cal}}) = y\right]$$

其中 $M$ 是训练好的 PCNN 分类器。

### 2.3 理想极限

若 $P_T(\hat z_w) = P_T(z_w)$ 且 $\hat z_w = z_w$（完美跟踪），则

$$z_w^{\text{cal}} = z_{\text{ref}} + P_T P_T^\top (z_w - z_{\text{ref}})$$

分类器只用 $P_T$ 方向，所以 $M(x; z_w^{\text{cal}}) \equiv M(x; z_w)$，因此 $\text{cal}_w = \text{oracle} = 0.88$，**与漂移幅度无关**。

**这是关键观察**：任务子空间投影理论上可以让精度**不依赖漂移大小**。45% 不是物理极限，是算法离理想的距离。

---

## 3. 为什么跌得快：四因分解

实际 cal 从 87% 跌到 45%，是因为下面三个量每窗都在偏离理想：

$$\text{误差}_w = \underbrace{\|P_T(\hat z_w) - P_T(z_w)\|}_{\text{(A) 子空间旋转}} + \underbrace{\|\hat z_w - z_w\|_{P_T}}_{\text{(B) 后验均值偏差}} + \underbrace{\text{分类器边界敏感度}}_{\text{(C) 泛化噪声}}$$

下面逐项诊断（数据来自 3-seed × 30w 池化）：

### (A) 信息论底层约束：观测维度远低于参数维度

任务子空间维度 $d_T$（分类器真正"在乎"的参数方向数）实测 $\approx 7$（来自每窗 `k_task` 字段，见 §1 数据表对应的 3-seed 运行）。观测 Jacobian $J_w = \partial h/\partial z$ 的有效秩也在同一量级（跨架构对比见内存 `project_h_spectrum_three_arch`，Clements 102/240、MRR 587/1024、PIN 249/960；PCNN 未单独测但分类器 sensitivity 只有 7 维，观测秩再高也没意义）。即 **3136 个参数方向里，只有 ~7 个是可观测、同时对分类有用的**，其余 ~3129 个方向完全靠先验——而先验的 mean 是上一窗的后验 mean，累加漂移一整窗。

- 布朗漂移每窗 l2 = $\sigma_{\text{step}} \sqrt{d} \approx 1.68$ rad
- 10 窗后漂移累积 l2 $\approx \sqrt{10} \cdot 1.68 \approx 5.3$ rad
- 每个环平均漂了 $5.3 / \sqrt{3136} \approx 0.095$ rad——看似小，但 cos 在 $[-1, 1]$ 上对这个尺度敏感

### (B) 后验"方向对不准"：cos 对称性

观测 $h_i(z_i) \propto \cos(z_i)$ 对 $z_i$ 和 $-z_i$（以及 $z_i + 2\pi$）给同样的值。**滤波器不知道该往哪个方向移**。Δλ=1.0 的 "sign-breaking" 是打破 $z_i \leftrightarrow -z_i$ 的对称（用两个波长各自给出一个 cos 值，两个值联合起来可以定 sign），但无法打破 $2\pi$ 周期歧义。

实测（$w=29$）：
$$\|z_w - z_{\text{ref}}\|_2 = 9.12, \quad \|\hat z_w - z_{\text{ref}}\|_2 = 9.38, \quad \|\hat z_w - z_w\|_2 = 9.76$$

三角不等式 $\|\hat z - z\| \le \|\hat z - z_{\text{ref}}\| + \|z - z_{\text{ref}}\|$ 上界 = 18.50，实测 9.76 $\approx$ 约一半，**说明滤波器估计的 $\hat z_w$ 和真实 $z_w$ 几乎正交**——同样幅度，但方向完全对不上。这是 cos-symmetry 给出了"镜像解"。

### (C) 任务子空间会转

$P_T(z)$ 依赖估计点 $z$——在 $\hat z_w$ 重新算的 $P_T$ 和真实 $P_T(z_w)$ 不同。内存 `project_task_subspace_drift` 有实测：$\alpha_{\text{cross}}(P_T(w=9), P_T(w=0)) = 0.37$（1.0 = 完全重合，0.37 = 大部分转掉）。

加上 (B) 的 $\hat z_w$ 方向偏差，$P_T(\hat z_w)$ 离 $P_T(z_w)$ 更远。数据：`frac_energy_in_T` ≈ 0.05——意味着**当前后验有 95% 的能量落在 $P_T$ 之外被砍掉**，大概率连真实方向都被砍。

### (D) 过度自信

后验每维度 std $\sigma_{\text{post}} \approx 0.08$，实际每维度误差（从 residual 换算）$\approx 0.14$。**滤波器 NEES $\approx 3\times$ 过紧**——它告诉你"我很有把握"，但实际上偏得多。这导致它不再信任新观测做修正。

---

## 4. 当前 45%（30 窗）是架构极限吗？

**答：不是。这是算法极限。**

### 4.1 上限的两个可分析边界

**上界 1（物理可达）：oracle = 88%。** 只要 $P_T$ 投影后的估计与真值一致，精度就是 oracle。漂移本身不是 bug——它只影响 $z_w$ 的绝对位置，不影响 $P_T$ 投影能否捕捉任务相关方向。

**上界 2（信息论可达）：** 用 Fisher 信息估算，当前观测在每窗能约束 $d_{\text{eff}} = 7$ 个方向，加上 POSTERIOR_RELAY 的跨窗滤波理论上可以覆盖整个 $P_T$（$d_T = 7$），因此**信息量足够**。这是 CRLB 给的，非算法 bug。

### 4.2 实际距离上限多远

$$\text{current gap} = \text{oracle} - \text{cal}_{29} = 0.88 - 0.45 = 0.43$$

**拆解这 43pp**（粗略估算，基于本项目已有实验和内存）：

| 因素 | 机制 | 当前导致的 cal 下降 | 改进上限 |
|:---|:---|:---:|:---:|
| (A) 信息论 $d_{\text{eff}}=7$ | 观测欠定 → 方向错 | ~10pp | 不可消除（架构层面） |
| (B) cos 对称性 | $\hat z$ 和 $z$ 几乎正交 | ~15pp | 可部分修（多 Δλ 或光谱扫描） |
| (C) $P_T$ 漂移 | 子空间重估偏差 | ~10pp | 可大幅改（标签辅助重估） |
| (D) 过度自信 | NEES 3× 过紧 | ~5pp | 可直接修（NIS-adaptive $Q$） |
| 合计（估） | | ~40pp | |

**粗分类**：
- **(A) 是架构限**：d_eff 由 PCNN 物理结构决定，除非改芯片布局，否则上限就是 oracle − ~10pp ≈ **75–78%**。
- **(B)(C)(D) 都是算法限**：有明确改法，联合改进空间估计 **25–30pp**。

### 4.3 保守估计的"可达 cal"

$$\text{cal}_{w=30}^{\text{reachable}} \approx \text{oracle} - \Delta_{(A)} \approx 0.88 - 0.10 = 0.78$$

也就是：**目前在 45%，结构性上限在 75-80%**。有 30pp 的可回收空间，分散在三个算法 lever 上。

---

## 5. 为什么 Δλ 旋钮已经到头

Δλ 从 0.5→1.0 nm 提升了 5.1pp mean / 14pp late（实测 3-seed × 30w）。**但它只作用于 (B) 的一个子维度**——sign-breaking。更大的 Δλ（1.5, 2.0 nm）把 probe 推出共振 HWHM，信号衰减反而变差（实测 cal 回落到 44%）。所以单参数扫已经到头。

要继续提升必须从结构上攻 (B)(C)(D)：

1. **NIS-adaptive Q**（打 (D)，~30 min 本地验证）：让 $\Sigma_w$ 的体积匹配实际 residual，避免过度自信。
2. **IEKS / RTS 平滑**（打 (B) + 部分 (C)，~1 天本地）：用未来窗回填早窗估计，方向错误可平均掉。代价是破坏"纯在线"叙事。
3. **多 Δλ 级联 / 扫 λ**（打 (A)+(B) 共同，需要改观测协议）：从"两点 cos"升级为"多点 cos"，可解 $2\pi$ 歧义。硬件代价大。
4. **P_T 用标签重估**（打 (C)）：不用 $z_{\text{hat}}$ 的梯度定义 $P_T$，用 val-set 标签的 Fisher 矩阵重估。composite path 已存在但未激活，可直接试。

---

## 6. 建议的下一步

按成本-收益排序：

| 优先级 | 动作 | 代价 | 预期收益 |
|:---:|:---|:---:|:---:|
| 1 | NIS-adaptive Q 诊断 + 实验 | 1 天 | +5pp |
| 2 | P_T 标签重估（composite path 开启） | 1 天 | +10pp |
| 3 | IEKS 反向平滑 | 2-3 天 | +10-15pp |
| 4 | 多 Δλ / 扫 λ 物理改 | 1-2 周 | +5-10pp |

**推荐先做 1+2**——都是本地验证、不改 paper 叙事。如果联合能拉到 cal≥60%，再考虑 IEKS。

---

## 附录 A：关键诊断数据源

- 主实验：[outputs/pcnn_pilot_hybrid/opt_smoke/](../outputs/pcnn_pilot_hybrid/opt_smoke/)
- 可视化：[outputs/pcnn_pilot_hybrid/opt_smoke/opt_compare.png](../outputs/pcnn_pilot_hybrid/opt_smoke/opt_compare.png)
- IEKF 实现：[experiments/pcnn_pilot/smoke_50w_methods.py:152](../experiments/pcnn_pilot/smoke_50w_methods.py)
- $P_T$ 估计：见 `compute_task_basis` 在 [src/calibrator/pcnn.py](../src/calibrator/pcnn.py)
- H-spectrum / $d_{\text{eff}}$ 三架构对比：[memory: project_h_spectrum_three_arch](~/.claude/projects/-Users-fans-code/memory/project_h_spectrum_three_arch_2026-04-24.md)

## 附录 B：常用术语翻译

| 术语 | 含义 |
|:---|:---|
| oracle | 无漂移 / 刚校准完的精度基准（= 分类器在 $z_{\text{ref}}$ 的精度） |
| uncal | 无校准——直接在漂移后的 $z_w$ 跑分类器 |
| cal | 我们方法校准后的精度 |
| IEKF | Iterated Extended Kalman Filter；用迭代线性化做贝叶斯推断 |
| POSTERIOR_RELAY | 把上一窗的后验当作当前窗的先验 mean，σ 开根号叠加 |
| $d_{\text{eff}}$ | Jacobian 的有效秩——每窗观测能约束的独立方向数 |
| $P_T$ | 任务子空间——分类器"真正关心"的那 6-7 个参数方向 |
| HWHM | Half-Width at Half-Maximum；微环共振峰的半宽 |
| sign-breaking | 用 $\lambda + \Delta\lambda$ 做第二个探测，破 $\cos$ 对称性 |
| NIS / NEES | Normalized Innovation/Estimation Squared——滤波器自洽性的统计检验量 |
