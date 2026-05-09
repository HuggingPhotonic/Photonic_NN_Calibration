# 论文逐节通俗深度剖析

> 论文：*Physics-informed Bayesian calibration of photonic neural networks under hardware deployment drift*
>
> 这份文档**不假定你有 Bayesian 推断 / 光子 / VI 的背景**。每一节都按这个套路：先讲必备知识，再讲实验设计，再讲结果，最后给一个能讲给同行听的"剖析"。
>
> 配套文档：
> - 想看比喻不看数学？读 [`calibration_intuitive_guide.md`](./calibration_intuitive_guide.md)
> - 想看完整数学推导？读 [`calibration_math_tutorial.md`](./calibration_math_tutorial.md)
> - 数学背景需要补？读 [`calibration_math_prerequisites.md`](./calibration_math_prerequisites.md)

---

## 目录

- [第 0 节 — 阅读论文前的"先觉知识"](#第-0-节--阅读论文前的先觉知识)
  - 0.1 光子神经网络是什么
  - 0.2 部署漂移
  - 0.3 校准
  - 0.4 Bayesian 推断
  - 0.5 物理先验 (FAB)
  - 0.6 英文术语 cheat sheet
  - 0.7 §2 整体结构
  - 0.8 **为什么 56 个旋钮只用 16 个 probe** (常见疑问)
- [第 1 节 — §1 Introduction：论文要解决什么问题](#第-1-节--1-introduction论文要解决什么问题)
- [第 2 节 — §2.1 漂移普遍存在](#第-2-节--21-漂移普遍存在)
- [第 3 节 — §2.2 物理先验让推断更准](#第-3-节--22-物理先验让推断更准)
- [第 4 节 — §2.3 校准让性能恢复](#第-4-节--23-校准让性能恢复)
- [第 5 节 — §2.4 鲁棒性测试](#第-5-节--24-鲁棒性测试)
- [第 6 节 — §2.5 动态漂移 50 窗口](#第-6-节--25-动态漂移-50-窗口)
- [整体故事弧 — 论文的逻辑链](#整体故事弧--论文的逻辑链)

---

## 第 0 节 — 阅读论文前的"先觉知识"

跳过这节直接读后面会很难。**估计 10-15 分钟读完这节**，然后后面读起来顺畅。

### 0.1 光子神经网络是什么

普通神经网络在 GPU 上跑——电子在晶体管里搬运数据。论文研究的是：**用"光"代替电子做计算**。

具体怎么用光算？神经网络主要的运算是**矩阵乘法**（输入向量 × 权重矩阵 = 输出向量）。光子芯片让光通过一组**干涉器件**（mirror, phase shifter, beam splitter），让光的"叠加"完成矩阵乘法——比 GPU **快几百倍、能耗低几十倍**。

**类比**：想象一个有 56 个旋钮的钢琴。每个旋钮控制一个干涉器件的"工作点"。这些旋钮设到正确的组合，钢琴弹出来就是 MNIST 分类（输入图像、输出 10 个类别）。

| 普通神经网络 | 光子神经网络 |
|---|---|
| 权重 = 浮点数（存内存） | 权重 = 光学器件的物理状态（存在芯片上） |
| 推理 = GPU 算 matmul | 推理 = 光通过芯片自然完成 matmul |
| 训练完保存 .pth 文件 | 训练完得调好旋钮，固化进芯片 |

论文研究 **4 种**主流光子架构：
- **Clements MZI mesh**：用 28 个 Mach-Zehnder 干涉仪拼成 8x8 网格
- **Reck MZI mesh**：跟 Clements 类似，但拼法不同（三角形 vs 矩形）
- **MRR weight bank**：用微环谐振器（microring resonator）做权重
- **Hybrid PIN**：MZI + 微环混合

每种"56 根弦"的具体形态不一样，但**逻辑角色一样**——都是可调旋钮组成的可编程光路。

### 0.2 部署漂移 (deployment drift) 是什么

钢琴调好后**没保持原状**。原因：
- **温度变化** → 干涉器件热胀冷缩
- **湿度变化** → 微环谐振条件偏移
- **长期使用** → phase shifter 慢慢老化
- **电压噪声** → 控制信号有 jitter

几小时后，原本设的 56 个旋钮**都偏离了一点**。这种"自然飘移"叫 deployment drift。

**类比**：钢琴音准随温度湿度自然走音，几个小时后差异显著。

### 0.3 校准 (calibration) 是什么

校准 = **测出当前旋钮飘到哪了，把它推回原位**。

**理想方法**：用大数据集重新训练 → 但部署现场没数据，重训成本太高。

**现实方法**：用**少量"测试输入"**（probe inputs）听芯片当前响应，反推参数偏移，调回去。

**核心矛盾**：
- 56 个旋钮要推
- 但只能弹 16 个测试音（probe budget = K = 16）
- 16 个数字 → 反推 56 个未知 → **欠定方程**

→ 这就是论文要解决的核心问题。

### 0.4 Bayesian 推断 — 你只需要懂 3 个概念

**(1) Prior（先验）**：观测之前对某个未知量的"信念"。比如未观测之前，你猜某个旋钮的位置是 0 ± 0.1（高斯）。

**(2) Likelihood（似然）**：给定旋钮位置，观测到某个测试音的概率。

**(3) Posterior（后验）**：观测后更新的信念。**Bayes 公式**告诉你怎么把 Prior + Likelihood 融合成 Posterior：

$$
\text{Posterior} \;\propto\; \text{Likelihood} \;\times\; \text{Prior}
$$

**直觉**：Posterior 是"先验信念 + 数据证据" 的加权平均。证据越强，越往数据走；先验越强，越往先验走。

### 0.5 物理先验 (physics-informed prior) — 论文的核心创新

论文不用"我猜旋钮在 0 ± 0.1"这种主观先验。

**他们用**：光刻工艺给出的**真实容差**（gap 容差 ±10nm, length 容差 ±500nm 等），通过电磁仿真（Lumerical varFDTD）**推前**到旋钮空间，得到**有物理依据的**先验。

**核心 phrase**：FAB prior（fabrication-scale prior）。

**关键性质**：FAB prior 是**各向异性的** (anisotropic)：
- $\sigma_\theta = 0.095$ rad（splitting angle 旋钮被光刻锁得很死）
- $\sigma_\varphi = 1.81$ rad（external phase 旋钮可以飘很远，几乎是 $[-\pi, \pi]$ 上的均匀分布）

**为什么这种 anisotropy 重要**：测试数据测得到的方向 vs 测不到的方向**正好和先验的硬/松方向互补**。这是论文反复强调的 "**information-theoretic alignment**"。

→ 不懂这一点没法读 §2.2。这是整个 paper 的 punchline。

### 0.6 一些英文术语 cheat sheet

| 英文 | 中文 | 通俗讲 |
|---|---|---|
| **deployment drift** | 部署漂移 | 部署后旋钮自然飘 |
| **calibration** | 校准 | 测出当前飘到哪 + 推回去 |
| **probe / probe input** | 探测输入 | 用来测试芯片当前响应的小数据 |
| **prior / posterior** | 先验 / 后验 | 观测前 / 观测后的"信念分布" |
| **forward map $h(z, x)$** | 正向函数 | "旋钮设成 z, 输入 x, 输出是多少" |
| **Jacobian $J = \partial h / \partial z$** | 雅可比 | "旋钮微变化对输出的影响" |
| **Variational Inference (VI)** | 变分推断 | 一种近似算法, 拟合一个高斯曲线逼近真后验 |
| **ELBO** | 证据下界 | VI 优化的目标函数 |
| **identifiability** | 可辨识性 | "数据 + 先验 能否唯一定出旋钮位置" |
| **null space** | 零空间 | 数据完全测不到的方向集合 |
| **Cohen's $d$** | 效应量 | 差异的"标准化大小", $|d| > 0.8$ 算大 |
| **paired Wilcoxon** | 配对 Wilcoxon 检验 | 适用于配对样本的非参数统计检验 |
| **Holm correction** | Holm 多重比较校正 | 防止"做多个测试 → 总体假阳性" |
| **deployment window** | 部署窗口 | 一次校准的时间间隔（如每 1 分钟） |
| **trained-state reference** | 训练态参考 | "理想状态下"的精度（无漂移的上限） |
| **uncalibrated drifted** | 未校准漂移 | "完全不校准"的精度（下限） |

### 0.7 论文 §2 整体结构 — 5 节回答 5 个问题

| 节 | 标题 | 问题 |
|---|---|---|
| §2.1 | drift creates recurring gap | "drift 是某种架构的工程 bug 还是普遍现象?" |
| §2.2 | physics priors yield identifiable posterior | "FAB prior 数学上真的更好吗?" |
| §2.3 | unified framework restores performance | "实际能恢复 task accuracy 吗?" |
| §2.4 | robust across drift / noise / probe | "改变漂移强度 / 噪声 / probe 数量, 还能用吗?" |
| §2.5 | dynamic drift 50 windows | "持续 1 小时的连续漂移下能不能稳住?" |

**回答顺序很重要**：先证现象（§2.1）→ 证 prior 数学有用（§2.2）→ 证 prior 能恢复 task 性能（§2.3）→ 证条件鲁棒（§2.4）→ 证动态稳（§2.5）。**层层 build up，每节专攻一件事**。

### 0.8 为什么 56 个旋钮只用 16 个 probe？(常见疑问)

第一反应：56 维欠定 → 加到 56 个 probe 不就 well-determined 了？

**错**。三个独立原因：

#### 原因 1（物理）：56 probe 也凑不出 56 维信息

probe Jacobian $J$ 的 **effective rank**（90% energy 占比）受 forward map 的内禀物理结构限制，**不会随 probe 数线性增长**：

| 架构 | 参数 $d$ | effective rank @ 90% |
|---|---|---|
| Clements (8-mode) | 56 | $\approx 24$ |
| Clements (16-mode) | 240 | $\approx 102$ |
| MRR | 1024 | $\approx 587$ |
| PIN | 960 | $\approx 249$ |

→ effective rank 通常**远小于** $\min(\text{probes}, \text{params})$。原因：
- cos/sin 周期性让多个 $z$ 映射到相同 $y$
- 网络对称性让某些方向永远不可分
- probes 之间存在信息重复

**论文 §2.4 实证**：probe sweep $K \in \{5, 10, 20, 46\}$，$K = 46$ 时 FAB-MM gap 接近零——effective rank 已经 saturated，再加 probe 也没收益。

#### 原因 2（工程）：probe 占用真实推理 budget

每个 probe 都是一次**消耗 chip 推理周期**的操作：

| $K$ | 推理时间占用 | 影响 |
|---|---|---|
| 16 | ~0.016% | deployment-realistic |
| 56 | ~0.056% (3.5×) | 影响实际推理性能 |
| 100 | ~0.1% | dominate 推理时间 |

实际部署里 chip 每分钟有有限的"calibration overhead budget"。**16 是工程妥协的甜蜜点**：足够多样化、不至于卡住推理。

钢琴比喻：弹 56 测试音占调音 18 秒（弹 16 音占 5 秒）。这 18 秒钢琴不能演奏正常曲目。

#### 原因 3（方法学）：加 probe 等于"绕过"物理先验，让论文 thesis 失效

这是最深的原因。论文要证明的是：

> "**当 probe budget 受限（部署现实）时**，物理先验补 data 盲区，让 16 probe 干 56 probe 的活。"

如果 $K \to 56$：
- effective rank 升到接近 56 → data 自己就能 identify 所有方向
- 物理先验"补盲"功能**不再必要**
- FAB-MM gap → 0（论文 §2.4 实证）

→ paper thesis 失效。论文专门选 $K = 16$ 是为了**精确切到 FAB 价值最大的 data-scarce 场景**。

#### 一句话总结

| 问题 | 简短答案 |
|---|---|
| 为什么不 56 probe? | (1) 56 也不够（rank 限制）；(2) 占用 3.5× 推理时间；(3) 让 paper 主张失效 |
| 16 是怎么选的? | $K \in \{5, 10, 20, 46\}$ sweep 实证选的甜蜜点（§2.4） |
| 16 + FAB 等于多少 probe 的精度? | 接近 56 probe 的 data-only 精度 — 这是 paper 卖点 |

→ **论文不是 "16 probe 是无奈"，是 "16 probe + 物理先验 = 完整信息" 的精心设计**。

---

## 第 1 节 — §1 Introduction：论文要解决什么问题

### 大背景

AI 越来越大，能耗越来越凶。**光子神经网络**是"突破电子计算能耗瓶颈"的最有希望的路径之一。**但**：

> 光子芯片**能算**，已经被多次 demo。**真正的开放问题是：能否在部署后稳定地维持训练时的性能？**

—— 这就是论文的 **research question**。

### 现状：当前方法的局限

论文 §1 总结现有方法分三类，**都不够好**：

| 类别 | 例子 | 不足 |
|---|---|---|
| **Self-configuration / 自校准电路** | 在芯片上加额外探测电路 | 跟具体芯片绑死, 换架构要重设计 |
| **Noise-aware training** | 训练时加噪声鲁棒化网络 | 只是"忍着不准"而不是"测出现状改回来" |
| **Bayesian photonic NN** | 把权重看成分布 | 只表示不确定性, 不主动恢复部署状态 |

**论文 framing**：这些都是"被动方案"——要么硬件绑死，要么忍着，要么不管。**还没有"主动推断当前状态 + 反馈控制"的统一框架**。

### 论文的"3 件事" (intro 末段说的 contribution)

1. **构造物理先验**：把光刻容差**推前**到参数空间，得到有结构的高斯先验
2. **闭环 Bayesian 校准**：每个 deployment window 用 probe 数据更新后验，再驱动控制把芯片推回 reference
3. **跨架构 / 跨基底通用**：同一套方法用在 Clements / Reck / MRR / PIN 4 种光子架构 + 1 种 memristive crossbar

### 通俗讲法

> "我们做了一个 software-only 的'调音师'，它知道光刻工艺给的物理报告（FAB prior），用 16 个测试音听芯片当前状态，每分钟自动调一次旋钮。这个调音师跟具体钢琴型号无关——给它换个芯片，它一样工作。"

---

## 第 2 节 — §2.1 漂移普遍存在

### 这一节的问题

> "Deployment drift 是某些 niche 芯片的工程 bug，还是**所有光子架构都有**的根本问题？"

如果是 niche bug，那研究价值小（修一下就行）。如果是普遍问题，那需要**通用解决框架**。

### 实验设计

**测试对象**：跨 4 种架构 × 3 种任务的多个 cell

| 架构 | 任务 | 数据集 |
|---|---|---|
| Clements MZI mesh | 分类 | MNIST |
| Clements 自编码器 | 重建 | MNIST |
| MRR weight bank | 分类 | MNIST |
| Hybrid PIN | 分类 | MNIST 4-class |
| Hybrid PIN | 动作生成 | MSR-Action3D 骨骼 |

**仿真平台**：Lumerical varFDTD 仿出每个 cell 的真实电磁响应，**不是数学玩具模型**。漂移 kernel 来自已发表的 silicon-photonic 实验测量（Bandyopadhyay 2024、Milanizadeh 2019、Cheng 2020）。

**实验流程**：
1. 训练好每个网络（在仿真器上达到 reference 精度）
2. 模拟 deployment drift：让 56 个参数每 window 随机走 σ = 0.020 rad
3. **不做任何校准**，看每个 cell 在 50 个 window 后准确率怎么衰减
4. 记录"训练态参考精度 vs 部署后精度"的差距

钢琴比喻：训练好 5 架不同型号的钢琴（每个能弹一首曲子），全都关在一个温度漂移的房间里，每隔 1 分钟测一次它们能不能正确弹原曲。

### 数据收集

- 每个 cell 跑 50 个 deployment window
- 每个 window 评估一次 task 性能
- 记录 confusion matrix、reconstruction RMSE、动作生成误差

### 结果

**Fig 2 (论文 fig:main_gap)** 给出的具体数字：

| 任务 / 架构 | 训练态参考 | 50 window 后未校准 |
|---|---|---|
| 分类 (Clements MZI, MNIST) | ~98% | **34%**（接近随机） |
| 重建 (Clements 自编码器) | RMSE 0.083 | RMSE **0.194** (2.34×) |
| 重建 (MRR weight bank) | — | 2.32× zero-drift |
| 动作生成 (Hybrid PIN, Hand Clap) | 0.0057 | 0.097–0.121 (~17×) |

**关键观察**：
- **三种任务都崩**（不是只崩分类）
- **三种架构都崩**（不是只崩 MZI 或 MRR）
- **崩的幅度不同**（MZI 严重 / MRR 中等 / 跟具体架构耦合）

→ 论文给出的结论：**"deployment drift creates a recurring performance gap across architectures"** ——是**通用现象**，不是 niche 工程 bug。

### 为什么这一节这么放

§2.1 是"motivating evidence"——告诉 reviewer：

> "我们要解决的问题是真的。任何想做 photonic deployment 的人都会撞到这堵墙。"

不证明这点，后面所有"我们的 framework 多厉害"都没说服力。

### 边界声明

§2.1 **不**做：
- 不引入任何校准（要等 §2.3）
- 不分析机制（要等 §2.4）
- 不展示 dynamic drift（要等 §2.5）

→ 它只做一件事：**让 reader 信服"这是个真问题"**。

### 通俗剖析

> "想象你买了 5 种不同品牌的钢琴，调好音弹得很准，但都放在地下室让温度湿度乱飘。1 小时后，**5 种钢琴全都走调**——MNIST 钢琴从 98% 准确率掉到 34%，重建钢琴的图像变成噪声，动作生成钢琴的舞步变成抽搐。
>
> 关键的事情：**不是某个钢琴品牌质量差，是所有都崩**。这说明问题在'部署后没人调音'本身，不在'某种钢琴'。"

---

## 第 3 节 — §2.2 物理先验让推断更准

### 这一节的问题

> "FAB 物理先验在**数学推断**这一层，真的比'平均化先验' / '几乎无先验'好吗？"

—— **不**直接问 task accuracy，只问 **posterior 的质量**。这是后续所有 task-level claim 的前置。

### 必备知识

**(a) 56-D 参数空间 vs 16-D 数据**：8-mode Clements 有 56 个旋钮，每窗 16 个 probe → 数据**严重欠定**（40 个方向数据测不到）。

- ==Clements mesh 是一种**矩形排列的干涉仪网络**，专门用来实现任意 N×N酉矩阵（任何线性变换都可以分解成它）。参数个数：$N(N−1)$==
- **Probe = 输入向量** (你**主动**送进芯片的光信号)，**Observation = 输出向量** (光通过芯片后**被动**测到的信号)

**(b) 三种 prior**（详见 [§5 of intuitive guide](./calibration_intuitive_guide.md)）：

- **FAB**：物理推前的, anisotropic, $\sigma_\theta = 0.095, \sigma_\varphi = 1.81$
- **MM (moment-matched)**：把 FAB 总方差平均分摊, isotropic, $\sigma = 1.28$ (跟 FAB 总信息量相同)
- **NO (weakly informative)**：4× MM, $\sigma = 5.1$, 几乎没信息

**(c) 三种 posterior 质量指标**：
- **收敛率**：VI 优化器是否到达 stopping criterion (≥ 90% 算 pass)
- **Posterior entropy**：后验有多窄（越窄越确信）
- **Posterior mean RMSE**：估计的中心离真值多远

### 实验设计 (highly disciplined)

**预先注册的协议（pre-registration）**：在跑 51 seeds 之前**冻结**测试方案。这是 stat 严谨性的标志。

**冻结项**：
- 6 个 paired comparison（A1-A3 + B1-B2 + C1, 见前面表格）
- α = 0.05 with **Holm correction**
- Per-comparison test = paired Wilcoxon signed-rank
- Effect size = Cohen's $d$

**实验规模**：
- 51 个 random drift seeds × 12 windows = **612 次 calibration per condition**
- 每个 seed 都用 3 种 prior 都跑一遍 → paired comparison

钢琴比喻：51 位调音师每人调 12 次琴，每次试 3 种"先验信息"——每位调音师自己跟自己比（paired），不跟别的调音师比，这样 cancel 掉个人差异。

### 结果

#### 测试 1: 收敛率

| Prior | 6 cell 中通过 | 最差 cell 收敛率 |
|---|---|---|
| **FAB** | **6/6** | 99.5% |
| MM | 6/6 | 95.3% |
| **NO** | **2/6** | **12-15%** ← 大部分根本算不出 |

→ 没有结构化先验，VI 优化器在 56 维空间**经常根本不收敛**。

#### 测试 2: Posterior entropy（多窄）

| 对比 | Cohen's $d$ | $p$ |
|---|---|---|
| FAB vs MM @ high SNR | $-10.1$ | $< 10^{-15}$ |
| FAB vs MM @ low SNR | $-16.3$ | $< 10^{-15}$ |
| FAB vs NO @ high SNR | $-10.6$ | $< 10^{-15}$ |

→ FAB posterior 比另两种**窄一个数量级以上**。

低 SNR 下优势更大（−16.3 vs −10.1）——**观测越糟，prior 越关键**。

#### 测试 3: Posterior mean RMSE（多准）

| 对比 | Cohen's $d$ | $p$ |
|---|---|---|
| FAB vs MM @ high SNR | $-5.4$ | $< 10^{-15}$ |
| FAB vs MM @ low SNR | $-5.9$ | $< 10^{-15}$ |
| FAB vs NO @ high SNR | $-5.7$ | $< 10^{-15}$ |

→ FAB 推出的 56 个旋钮值**比另两种显著更接近真值**。

### Sanity check (防 reviewer 反驳)

Reviewer：**"FAB 是不是只是因为多算了所以更准？"**

| Prior | 平均 VI 步数 |
|---|---|
| **FAB** | **1,114** ← 最少 |
| MM | 1,324 |
| NO | 2,399 |

→ FAB **不仅更准, 还更快**！物理 prior 通过"指对方向"省时间。

### 边界声明

§2.2 **不**做：
- 不证明 task accuracy 提升（→ §2.3）
- 不跨架构（→ §2.4）
- 不动态 drift（→ §2.5）
- 主分析用 diagonal VI；full-rank VI 在 supp 重跑了

→ 只 claim "**FAB 让 56 维 Bayesian 推断更好**"——为后续 task-level 实验铺基础。

### 通俗剖析

> "调音师做对照实验：51 位调音师每人调一架走音的 56 弦钢琴 12 次，每次给 16 个测试音 + 3 种'先验信息'之一。
>
> **三场全胜：FAB 调音师 (a) 100% 给得出答案，(b) 答案的不确定度比另两类窄 10 倍以上，(c) 答案中心比另两类近真值 5 倍以上**。而且 FAB 调音师**还比另两类快**——证明不是'多算赢的'。
>
> 这一节没说 task accuracy，但奠定了基础：**如果连 56 维推断都不好，task accuracy 当然不会好**。下一节才看 task。"

---

## 第 4 节 — §2.3 校准让性能恢复

### 这一节的问题

> "FAB prior 让推断更好（§2.2 已证）。但**这种'更好的推断'能转化成更好的 task accuracy 吗**？跨多个架构都行吗？"

### 必备知识

**Recovery ratio** (论文的核心指标)：
$$
r = \frac{\text{cal} - \text{drifted}}{\text{ref} - \text{drifted}}
$$

- $r = 1$ → 校准完全恢复到训练态
- $r = 0$ → 校准毫无作用
- $r$ 大 → 校准有效

钢琴比喻：调音师把走音 30%、原本 70% 准的钢琴调回 65%，那 $r = (65 - 30)/(70 - 30) = 0.875$ → 恢复了 87.5% 的损失。

### 实验设计

**矩阵铺开**（论文论文 Table cross_arch_recovery）：

```
                MNIST                 Fashion-MNIST
              ┌──────────┐         ┌──────────┐
              │ class    │         │ class    │
   Clements   │ recon    │   ×     │ recon    │   = 4 cell × 2 ds = 8
   Reck       │ class    │         │ class    │
   MRR        │ class    │         │ class    │   = 4 cell × 2 ds = 8
   PIN        │ class    │         │ class    │
              └──────────┘         └──────────┘
```

总共 **16 个 cell** = 4 architectures × 2 tasks × 2 datasets。

每个 cell 独立测 FAB / MM / NO 三个 prior。

**统计严谨性**：
- 跨 16 cell × 3 prior pairs = 48 个 comparison
- **Bonferroni** correction at family-wise α = 0.05 → 单 cell 显著阈值 $p < 1.04 \times 10^{-3}$

### 结果

#### 主结果：跨架构平均 recovery

| 架构 + 任务 | FAB recovery $r$ |
|---|---|
| Clements 分类 (Fashion) | $0.92 \pm 0.07$ |
| Reck 分类 (Fashion) | $0.97 \pm 0.05$ |
| Clements 重建 (Fashion) | $0.95 \pm 0.03$ |
| MRR/PIN 分类 | $0.44$–$0.94$（视 cell 而定）|

→ 在 9/9 个**有 non-trivial gap** 的 cell 上，FAB 在 Bonferroni 校正后**胜过 NO**。

#### 关键发现：FAB 不是所有 cell 都比 MM 好

**只有 4/8 个 cell** 的 FAB-vs-MM gap 显著大于 0。**机制**：FAB 的 anisotropy 必须**对齐**到数据的 unidentified subspace 才有用——不对齐的 cell（PIN 和 MRR），FAB 不比 MM 好。

→ 这引出 §2.4 的 **"rank-anisotropy mechanism"**。

### Mechanism 分析（§2.3 后半）

论文提出**可证伪的预测**：

> FAB 的优势 = 当**block anisotropy** ($\sigma_\theta \ll \sigma_\varphi$) 落在**unidentified subspace** ($J^\top J$ 的 null space) 上时——其余情况下 FAB ≈ MM。

测试方法：
1. 算每个 cell 的 task gradient 协方差 $G_T = \mathbb E[\nabla L \nabla L^\top]$
2. 量化 $G_T$ 主方向（rank carrying 90% energy）
3. 看 FAB 的 anisotropy 跟这些主方向是否对齐

**结果**：
- **Aligned-anisotropic cells (4 个)**：mean gap $+21.6 \pm 6.9$ pp ✓
- **Misaligned cells (4 个)**：mean gap $-0.7 \pm 1.3$ pp（基本零）
- Cohen's $d = +4.4$（**极大**效应量）

→ FAB 不是"无脑加 prior 就有用"，是"prior 形状对的时候才有用"——这个**机制级声明**比"FAB 平均更好"信息量大得多。

### 深入：什么叫 "anisotropy 对齐到 unidentified subspace"

这是 paper 最深的概念，但其实只需要看清**三组方向**的关系。

#### 三组方向

```
   ┌──── 集合 A ────┐    ┌──── 集合 B ────┐    ┌──── 集合 C ────┐
   │  Data 测得到    │    │  Prior 硬约束    │    │  Task 关心的方向 │
   │  的方向         │    │  的方向         │    │  (loss 梯度密集) │
   │  (J 强)        │    │  (Σ_prior^-1 大)│    │  (G_T 主方向)   │
   └─────────────────┘    └─────────────────┘    └─────────────────┘
```

- **集合 A** (data informed)：probe 信号能区分的方向
- **集合 B** (prior strict)：FAB 把方差锁得死的方向
- **集合 C** (task relevant)：task loss 梯度对哪些参数方向敏感

#### FAB 真正起作用的条件

$$
\text{B 必须落在 A 的盲区} \;\cap\; \text{B 必须落在 C 关心的方向}
$$

具体说：
1. **B ⊂ (A 的补集)**：prior 硬的方向必须是 data 测不到的（不然 prior 跟 data 抢同一份信息，没价值）
2. **B ∩ C ≠ ∅**：prior 硬的方向必须跟 task 关心的方向有重叠（不然 prior 锁的是 task 不在意的方向）

—— **三者要在同一组方向上**重合。

#### 钢琴比喻：两架钢琴对比

**钢琴 A — Clements MZI mesh** (aligned ✓)：

```
56 根弦分两组:
   28 根 "张力 θ"     ←─ FAB 锁得死, σ_θ = 0.095
   28 根 "音色 φ"     ←─ FAB 自由, σ_φ = 1.81

Probe 测得到: 主要在 φ 方向 (cos/sin 在小角度对 θ 不敏感)
Probe 测不到: 主要在 θ 方向 ✓ ← FAB 正好硬约束这里
Task 关心: θ 方向也是 task gradient 密集 (G_T 主方向)

→ A 盲 + B 硬 + C 关心: 都在 θ 方向, 三者重合 ✓
→ FAB 用厂家信息补 task-critical 盲区 → +21 pp 优势
```

**钢琴 B — Hybrid PIN** (misaligned ✗)：

```
全部参数分三块:
   28 根 "张力 θ"      ←─ FAB 锁得死 (anisotropy 在这里)
   28 根 "音色 φ"      ←─ FAB 自由
   32 个 "微环参数 r"   ←─ FAB 单一 block, 没 anisotropy

Task 关心的方向: 主要落在微环参数 r 上 (不是 θ)
   ← 论文 §2.4 实测: G_T 前 3 主方向都在微环 block

→ B (FAB 硬, 张力 θ) ≠ C (任务关心, 微环 r)
→ FAB 锁了一堆 task 不关心的方向, 真正关心的方向反而是 isotropic
→ FAB 跟 MM 区别消失 → +0 pp gap (基本零)
```

**钢琴 C — MRR weight bank** (misaligned, 但原因不同)：

```
所有参数 = 微环参数, 单一 block (没有 θ/φ 分块)
   FAB 在这个 single block 上是 isotropic (没 anisotropy 可言)

→ FAB 跟 MM 在结构上根本就一样
→ FAB ≈ MM ✓
```

#### 为什么这是个**可证伪**的机制

论文给出**前置可计算条件**：

> "**预测**：在任何架构 + 任务上，先算 G_T 的 rank-90% 主方向，再看 FAB 的 anisotropy 是否落在那个 block。如果是 → FAB 应该比 MM 大幅赢；如果不是 → FAB 应该 ≈ MM。"

这个预测在 §2.4 的 8 个 cell 上**全部对了**：
- 4 个 aligned cell：FAB-MM gap = $+21.6 \pm 6.9$ pp
- 4 个 misaligned cell：FAB-MM gap = $-0.7 \pm 1.3$ pp

→ **Cohen's $d = +4.4$, 两组分得极清晰**。

未来谁在新架构上测，预测可以被验证或推翻——这是 mechanistic claim 比 trivial claim "我们的 prior 总是好" 更深的地方。

#### 一个关键反直觉

很多 ML 文章用"加 prior 总比不加好"的思路。这个机制说**不一定**：

> **Prior 价值 = (硬度) × (方向对齐度)**
>
> 硬度大 + 方向不对 = 浪费（甚至有害——MM 在 PIN 上略输于 NO，因为 MM 在错的方向上比 NO 更"硬"）

→ 论文的 elegant 贡献：给出**什么时候 FAB 帮、什么时候不帮**的可预测规则。

### 通俗剖析

> "调音师做更大规模的实验：4 种钢琴 × 2 个曲子 × 2 个数据集 = 16 个 cell。每个 cell 测 FAB / MM / NO 三种调音法。
>
> **结果分两层**：
>
> **层 1（任务级别）**：在所有 9 个'有显著 gap'的 cell 上，FAB 都把性能拉回参考水平的 92-97% — task accuracy 恢复成功。
>
> **层 2（机制级别）**：但 FAB 不在所有 cell 都明显好于 MM——**只有当 FAB 的 anisotropy 跟数据盲区对齐时**才赢，否则 FAB ≈ MM。这是一个可测的、机制化的预测——4 个 aligned cell 全部赢 +22 pp，4 个 misaligned cell 全部基本零。
>
> 这是 paper 最 elegant 的部分：**FAB 不是 'prior 越多越好'，是 'prior 对地方才好'**。"

---

## 第 5 节 — §2.4 鲁棒性测试

### 这一节的问题

> "如果改变 (a) 漂移强度、(b) 观测噪声、(c) probe 数量，FAB 还能用吗？"

—— Reviewer 必问的"鲁棒性"问题，paper 主动用三个 sweep 回答。

### 必备知识

**三个调节维度**：
1. $\sigma_{\theta,\text{step}}$：每窗 drift 大小
2. $\sigma_\eta$：观测噪声大小
3. $K$：probe 数量

每个维度都是"改这个参数, 看 FAB-MM gap 怎么变"的扫描。

### 实验设计：3 个 sweep

#### Sweep 1: Drift severity (漂移强度)

**扫描** $\sigma_{\theta,\text{step}} \in \{0.005, 0.010, 0.020, 0.040, 0.080\}$ rad/window

**预期**：FAB-MM gap 应该呈 **inverted-$U$**——
- 太小漂移：什么 prior 都行，gap 接近 0
- 太大漂移：超过 prior 假设范围，FAB 失效
- 中间：FAB 优势最大

#### Sweep 2: Noise level (观测噪声)

**扫描** $\sigma_\eta \in [10^{-4}, 10^{-1}]$（5 个值）

**预期**：噪声越大, FAB 越有优势（prior 在 data 弱时主导）

#### Sweep 3: Probe budget (探测预算)

**扫描** $K \in \{5, 10, 20, 46\}$

**预期**：$K$ 小时 FAB 优势最大（因为数据 null space 最大）；$K$ 大时 data 主导，FAB 优势缩小

#### **附加 sweep**: 用真实 chip 漂移率 (anchor to literature)

**扫描** Bandyopadhyay 2024、Milanizadeh 2019、Cheng 2020 报告的真实 chip 漂移率，看 FAB 在**实际 chip 条件下**表现如何

### 结果

#### Sweep 1 结果：Inverted-U

| $\sigma_{\theta,\text{step}}$ | FAB-MM gap |
|---|---|
| 0.005 | 几乎 0（drift 太小） |
| 0.010 | 中等 |
| **0.020** | **+26.5 ± 8.4 pp** ← 峰值 |
| 0.040 | 显著缩小 |
| 0.080 | 接近 0（drift 太大）|

→ 完美的 inverted-U，跟预期一致。

#### Sweep 2 结果：FAB 优势随噪声增大

低噪 → FAB 跟 data-driven 接近；高噪 → FAB 用 prior 拉回来。

#### Sweep 3 结果：FAB 在 data-scarce regime 最强

| $K$ | FAB-MM gap |
|---|---|
| **5** | **最大**（data 严重欠定）|
| 10 | 大 |
| 20 | 中 |
| 46 | 小（data 主导，FAB 优势消失）|

→ 验证理论：**FAB 是补 data null space 的工具，data 越足越用不上**。

#### Sweep 4 (chip drift rate)：FAB 在 real chip 条件下

实际 chip 漂移率（Bandyopadhyay/Milanizadeh/Cheng）比论文标准 $\sigma=0.020$ rad **小 1.5–14 倍**。

→ 在实际 chip 漂移下：
- FAB cal accuracy ≈ 0.69–0.71（vs reference 0.71）
- FAB-MM gap 缩到 +11.4 pp（Cheng）和 NS（Milanizadeh）

→ 论文坦诚：**"我们 standard regime 是 stress test, 比真实 chip 严苛 1.5-14 倍"**。在真实 chip 上 FAB 仍然把性能拉到 reference 内 2 pp，但 FAB-MM gap 缩小（因为 data 足够、prior 不再必要）。

### Software baseline 对比

§2.4 还引入两个**软件 baseline**:
- **Output-residual ridge**：直接学一个 ridge regression 修正网络输出
- **NN-corrector**：训练个小 MLP 修正输出

→ FAB 在 data-scarce regime ($K=5$) 比这两个 baseline 高 17–86 pp。在 data-rich regime ($K=46$) 接近。

→ 验证：**FAB 的核心价值是"data 不够时通过物理先验补"**——data 足时它跟纯软件 baseline 持平，但 data 不足时它压倒性领先。

### 深入：在真实 chip 上 data 到底够不够？(常见疑问)

读到这里大概会自然问：**"既然真实 chip 漂移率比 standard regime 小 1.5-14×, FAB 是不是其实没必要？"**

老实回答：**取决于你说的"真实"是哪种**。下面分四个层级。

#### 层级 1: 当前真实 chip 漂移率下，data 基本够用

把 §2.4 sweep 投影回三个公开报告的实测漂移率：

| 漂移率来源 | FAB cal 准确率 | FAB-MM gap |
|---|---|---|
| Bandyopadhyay 2024 (最低) | $\approx 0.71$（接近 reference） | 几乎 $0$ |
| Cheng 2020 (中等) | $\approx 0.69$ | $+11.4$ pp |
| Milanizadeh 2019 (温和) | reference 内 | NS（不显著） |
| **论文 standard regime (stress)** | $0.66$ | **$+26.5$ pp** |

→ 当前 8-16 mode chip + 实验室条件：FAB cal 仍**有效**（reference 2 pp 内），但 **FAB-MM gap 缩小到接近零**——意味着 isotropic prior + 勤校准 ≈ FAB。

#### 层级 2: 但有几个场景会让 data 严重不够

##### A. 芯片变大 (chip scaling)

```
N (mode 数)    参数 d        K (probe 预算)    K/d 比例
─────────────────────────────────────────────────────
8              56            16                0.29
16             240           16-32             0.07-0.13
32             992           ~32               0.03
64             4032          ~64               0.016
```

→ **N 翻倍, d 翻 4 倍, K 一般不能同步翻 4 倍**（calibration overhead 限制）。

→ 64-mode 上 K/d = 1.6%，effective rank 远小于 d = 4032，FAB **必然 load-bearing**。

##### B. 任务更敏感

精度要求高的任务（高维生成 / 长序列推理 / 量化敏感）→ task gradient 主方向更多, unidentified subspace 占主导, prior 价值大。

##### C. 长期累积漂移

实际 chip 部署 30 天 / 6 月后, drift 累积超过单 window 校准范围。FAB 提供"累积漂移下保持物理可行性"的约束。

##### D. 极端环境 / 加速老化

```
实验室环境           ~ 0.010 rad/h
工业部署 (温/振/EMI)  ~ 0.05-0.5 rad/h
军事/航天 (高温辐射)  ~ 1-10 rad/h
```

越脱离实验室条件，越接近论文 standard regime → FAB 越关键。

#### 层级 3: 论文为什么坚持用 stress test

σ=0.020 rad/window 是**故意**比当前 chip 严苛 1.5-14×。原因：

1. **暴露 mechanism**：温和漂移下 FAB / MM / NO 都差不多看不出区别。stress test 才能展示"FAB block anisotropy 是 load-bearing"这一**机制级 claim**。

2. **future-proofing**：当前 chip 不需要 FAB 不代表未来不需要。论文 anticipate"什么时候才需要 FAB"的可预测条件。

3. **跨 substrate 概括**：FAB framework 也用在 memristive PCM crossbar (§4.6)。Memristive drift 比 photonic 严重多, 那里 data **远不够**, FAB 关键。

#### 层级 4: 诚实的总结表

| 场景 | data 够吗? | FAB 价值 |
|---|---|---|
| 当前 8-16 mode chip + 实验室 + MNIST | **基本够** | FAB ≈ MM (gap ≈ 0) |
| 当前 chip + 较高漂移 (Cheng 2020) | **临界** | FAB 优势 +11 pp |
| 论文 standard regime | **不够** | FAB 优势 +26 pp |
| 64+ mode chip 或极端环境 | **远不够** | FAB 决定性（推测）|
| 跨基底 (memristive / 神经形态) | **远不够** | FAB 关键（§4.6 已验证）|

#### 论文自己怎么说 (§2.4 末段)

> "Our headline FAB-MM gap is therefore a **stress test beyond what current silicon-photonic chips impose**; on chip-realistic drift rates the framework recovers within a few percent of the reference, with the FAB anisotropy advantage diminishing as drift becomes small enough that any prior recovers."

→ 论文**主动声明**: "当前 chip 上 FAB anisotropy 价值会缩小。我们故意压力测试，是为了暴露 mechanism 何时 firing。"

#### 如何回应"那 FAB 在当前 chip 上有什么用？"

> "(1) 我们诚实承认: 当前 silicon photonic chip 上 FAB-MM gap 缩小, MM 也基本够用——这跟我们 §2.4 chip drift rate projection 一致。
>
> (2) 但论文的 contribution 不是'你应该立刻把 FAB 用到现在的 chip 上', 是给出'**何时 FAB 会 load-bearing**'的可预测机制 (rank-anisotropy alignment)。
>
> (3) 这个机制对 chip scaling, 跨 substrate (memristive), 和加速老化场景**全部可证伪可验证**。论文已经在 memristive crossbar 上验证了 cross-domain transfer (§4.6), 这本身就是 'data-scarce regime FAB 关键' 的证据。"

→ 论文的 honest framing: **不 oversell 当前价值, 但 build out 长期价值的 mechanistic foundation**。

### 边界声明

§2.4 **明确**：
- "我们 standard sweep 比真实 chip 严苛"——这是 stress test 而非实际部署率
- 在真实 chip 漂移率下，FAB 优势缩小但仍有效（2 pp 内 reference）
- 没承诺"FAB 比所有 baseline 都好" — 在 data-rich regime 跟 software baseline 相当

### 通俗剖析

> "调音师做'极限测试'：试 5 种走音速度 × 5 种麦克风噪声 × 4 种测试音预算，看哪些条件下 FAB 优势最大。
>
> **结果完美符合理论**：
> - 走音速度太小（不需要校准）→ FAB ≈ MM
> - 走音速度太大（超过 FAB 假设）→ FAB 失效
> - 中间 → FAB 优势最大 (+26 pp)
> - **测试音少**（data 不够）→ FAB 优势最大
> - **噪声大**（data 不准）→ FAB 优势最大
> - 反过来：data 足、噪声小 → FAB 跟纯软件 baseline 一样
>
> **诚实补充**：论文 standard test 比真实 chip 严苛 1.5–14 倍。在 chip-realistic 漂移率下，FAB 仍然把性能拉回 reference 2 pp 内，但跟 MM 的 gap 缩小。
>
> 这是 paper 的 honest framing：**FAB 不是万能丹，是'data 不够时'的关键武器**。reviewer 因此挑不出'你只在 data-poor 时 work' 的毛病——因为论文自己已经说了。"

---

## 第 6 节 — §2.5 动态漂移 50 窗口

### 这一节的问题

> "前面所有测试都是单 window（拍快照）。**真实部署是连续 50 个窗口（一小时）的动态漂移**。FAB 框架在动态情况下能稳住吗？还是会累积误差崩掉？"

### 必备知识

**Sequential calibration**（详见 [§7 of intuitive guide](./calibration_intuitive_guide.md)）：

每个窗口：
1. 上一窗的 posterior 经一步漂移变这一窗的 prior
2. 这一窗 16 个 probe 测出新观测
3. VI（或 IEKS）算出这一窗 posterior
4. Posterior-shrinkage control 算出 $u_w$ 调旋钮
5. 应用 $u_w$ + 自然漂移 $\xi$ → 下一窗

整个 closed loop 自动循环 50 次。

**动态特有的失败模式**：误差**累积** —— 单窗 1% 误差，50 窗后 1.65×。或者更糟，多窗的 transient 振荡导致系统 collapse。

### 动作生成评估的 5 个指标速查

§2.5 测的是**人体骨骼动作生成**（不是分类），所以指标跟 MNIST/Fashion-MNIST 不一样。论文用 5 个指标从不同层级评估"生成的动作有多准、多自然、多有多样性"。

#### 指标 1: MPJPE — 每关节平均位置误差（最直接）

**定义**：
$$
\text{MPJPE} \;=\; \frac{1}{T \cdot J} \sum_{t,j} \;\bigl\|\, p_{t,j}^\text{pred} - p_{t,j}^\text{gt} \,\bigr\|_2
$$

- $J = 20$ 关节（头、肩、肘、手、髋、膝、脚...）
- $T = 120$ 评估帧
- $\|\cdot\|_2$ = 欧氏距离, **单位米**
- 越小越好

**直觉**：
| MPJPE | 含义 |
|---|---|
| 0.01 m | 几乎完美（cm 级精度）|
| 0.05 m | 准确（5 cm 偏差，肉眼看得出但不影响识别）|
| 0.15 m | 差（15 cm，动作明显变形）|
| 0.30 m | 很差（关节满处飘）|

**论文里**：cal slope $+1.7\times 10^{-3}$/window vs uncal slope $+4.2\times 10^{-3}$/window。

#### 指标 2: Evaluation-frame error — 评估帧的 L1 误差（Fig 2c）

**定义**：跟 MPJPE 类似，但用 **L1 距离**（绝对值之和）而非 L2。

**论文 §2.1 里**：
- Reference: $5.7\times 10^{-3}$ m
- 部署后: $0.097$–$0.121$ m（**17 倍恶化**）

**MPJPE 跟 eval-frame error 的区别**：

| 指标 | 距离类型 | 物理意义 |
|---|---|---|
| MPJPE | L2（欧氏）| 关节在 3D 空间的绝对偏差（对大偏差更敏感）|
| eval-frame error | L1（曼哈顿）| 每个坐标分量的绝对偏差和 |

→ 论文同时报两个，互相对照。

#### 指标 3: Recovery fraction $r$ — 校准恢复百分比

**定义**：
$$
r \;=\; \frac{\text{cal} - \text{drifted}}{\text{ref} - \text{drifted}}
$$

- $r = 1$：完全恢复到 reference
- $r = 0$：校准毫无作用
- $r > 0$：校准有改善
- $r < 0$：校准让事情更糟

**两种 $r$**（针对不同评估对象）：

| 名字 | 评估什么 |
|---|---|
| **pred recovery (pred_rec)** | 模型对动作的**最后一帧 prediction** 准不准 |
| **motion recovery (motion_rec)** | 整段**动作序列**质量（用累积 MPJPE 算）|

**论文里**：
```
Pre-registered threshold: PASS_T1 = 0.30 (recovery 必须 > 30% 才算 pass)

Pooled prediction recovery: +0.383 ± 0.08    ✓ 过门槛
Pooled motion recovery @ w=49: +0.548 ± 0.15  ✓ 过门槛
```

#### 指标 4: FID — Fréchet Inception Distance（生成质量分布距离）

**来源**：图像生成评估常用指标（GAN 等）。论文借用并改造给骨骼动作。

**核心思路**：把"一组生成动作"和"一组 ground-truth 动作"分别送过一个**预训练分类器**（论文用 Yan motion classifier），提取倒数第二层激活，算两组激活分布的 Fréchet 距离。

**直觉**：FID = 两组动作在"语义特征空间"的距离。

| FID | 直觉 |
|---|---|
| 0 | 完美（两组动作分布一致）|
| 5 | 很好（轻微偏差）|
| 10 | 中等（动作风格偏离）|
| 20+ | 差（动作明显错位）|

**论文里**：
```
reference FID ~ 4.5
uncal FID ~ 14-19
cal FID ~ 9                ← 校准把 14-19 拉回 ~9, 接近但没完全恢复
```

#### 指标 5: Diversity — 生成的多样性（检测 mode collapse）

**定义**：
$$
\text{Diversity} \;=\; \frac{1}{N(N-1)} \sum_{i \neq j} \;\bigl\|\, \text{seq}_i - \text{seq}_j \,\bigr\|_2
$$

—— batch 内 $N$ 个生成序列两两距离的平均。

**功能**：检测 **mode collapse**（生成模型常见失败：所有生成都收敛到同一种模式，多样性消失）。

| Diversity | 含义 |
|---|---|
| 接近 reference | 生成多样化, 不同输入产生不同动作 |
| 明显低于 reference | 部分 mode contraction（部分坍缩） |
| 0 | 完全 mode collapse, 所有生成一样 |

**论文里**：
```
reference: ~2.5  (常量)
uncal: 不详
cal: ~1   ← 50% reference, 部分 mode contraction 但不是 catastrophic collapse
```

→ 论文坦诚承认"有部分 mode contraction"——不掩饰。

#### 5 个指标的整体配合

每个指标只看动作质量的**一个层级**：

```
        关节位置精度 (低层级)
        ┌─────────────────┐
        │   MPJPE          │  ← L2 距离
        │   eval-frame     │  ← L1 距离
        └─────────────────┘
                                              
        任务级恢复 (中层级)
        ┌─────────────────┐
        │   pred recovery │  ← 最后一帧准确度
        │   motion recovery│  ← 整段动作准确度
        └─────────────────┘
                                              
        生成质量 (高层级)
        ┌─────────────────┐
        │   FID            │  ← 风格分布相似度
        │   Diversity      │  ← 是否 mode collapse
        └─────────────────┘
```

→ 同时用 5 个指标避免了"在某一指标上 cherry-pick"的 framing。论文要求**5 个全部可接受**才算 pass。

#### 论文 §2.5 在 5 个指标上的具体表现

| 指标 | reference | uncal | cal (FAB) | recovery |
|---|---|---|---|---|
| MPJPE 增长率/window | 0 | $+4.2\times 10^{-3}$ | $+1.7\times 10^{-3}$ | 60% slower |
| eval-frame error | $5.7\times 10^{-3}$ | $0.097$–$0.121$ | (~0.04) | ~50% recovery |
| pred recovery $r$ | 1.0 (定义) | 0 (定义) | $+0.383$ | 38% |
| motion recovery $r$ | 1.0 (定义) | 0 (定义) | $+0.548$ | 55% |
| FID | 4.5 | 14-19 | ~9 | ~50-60% |
| Diversity | 2.5 | 不详 | ~1 | partial mode contraction |

→ **5 个指标全部展示有意义的 recovery**，全部过 PASS_T1 = 0.30 阈值。

#### 一句话总结每个指标

| 指标 | 一句话 |
|---|---|
| **MPJPE** | "每关节平均偏离真值多少米"（L2，越小越好）|
| **eval-frame error** | "每关节每分量平均偏离多少"（L1，越小越好）|
| **Pred recovery $r$** | "校准恢复了 prediction 误差的多少 %" |
| **Motion recovery $r$** | "校准恢复了 motion 误差的多少 %" |
| **FID** | "生成动作的风格分布跟真实动作差多远" |
| **Diversity** | "生成动作互相有多不一样, 检测 mode collapse" |

### 实验设计

**Test bed**：MSR-Action3D 骨骼动作生成（**最难的任务**——每窗输出整段动作序列，错误时空累积）

**Action 选择**：3 种 archetype
- *high arm wave* (a01) — 周期连续大幅度
- *forward punch* (a05) — 离散 strike
- *side kick* (a15) — 冲击式 extension

**协议**：3 actions × 5 seeds = 15 runs per condition

**Pre-registered hypotheses (Holm-corrected)**：
- **H1**：deepest window ($w = 49$) 时 calibrated 误差严格小于 uncalibrated
- **H2**：pooled prediction recovery $r$ 的 95% bootstrap CI 下界 > 0.30
- **H3**：pooled motion recovery $r$ 同上

**额外 stress test**：drift severity sweep $\varepsilon \in \{5, 10, 20, 30\}$（标准是 20）

### 结果

#### 主结果：50 个窗口稳如泰山

| 指标 | 结果 |
|---|---|
| Pooled prediction recovery | $+0.383 \pm 0.08$ |
| Pooled motion recovery $@ w=49$ | $+0.548 \pm 0.15$ |
| H1, H2, H3 全过 Holm 校正 | ✓ |

**关键稳定性**：pooled motion recovery 在 $w \in [5, 49]$ 区间稳定在 $+0.53 \pm 0.03$ —— **没有 late-window collapse**。

#### Slope 测试：误差累积速率

- **Calibrated 的 MPJPE 增长率**：$+1.7 \times 10^{-3}$/window
- **Uncalibrated 的 MPJPE 增长率**：$+4.2 \times 10^{-3}$/window（**2.5× 更快**）

→ 校准把误差累积速率**减半以上**——线性外推 50 windows 后差距巨大。

#### 多 action 一致性

3 种 archetypes 全部展示稳定 recovery：
- *side kick* 在 $w \geq 30$ 后 recovery $\geq 0.65$
- *high arm wave* 中等
- *forward punch* 较低但稳定

#### Drift severity 鲁棒性

$\varepsilon \in \{5, 10, 20, 30\}$ 全部保持 $r \geq 0.30$ 阈值 —— 漂移强度变化 6× 范围内 framework 仍工作。

### 实现 detail（这是论文 §2.5 的"recipe"）

经过预先 ablation 选定的最优配方：
- **Inference engine**：IEKS（不是 VI，因为动作生成进入 cos/sin folding regime）
- **GN iterations**: $K_\text{GN} = 5$
- **CG inner iterations**: $C_\text{CG} = 15$
- **Levenberg-Marquardt damping**: $\mu_{\text{LM},0} = 10^{-3}$
- **Posterior shrinkage**: $\sigma_q = 0.005$

—— 这些数字**全部预先 commit before 50-window 跑**，不是事后调出来的。

### 边界声明

§2.5 **明确**：
- 只测 3 种 actions（MSR-Action3D 总 20 种）—— 不能 generalize 全 benchmark
- $N = 5$ seeds 限制 Wilcoxon 信息底（用 paired-$t$ 一起报告）
- IEKS 在 $\varepsilon = 5$ 也 $r \geq 0.30$ 但单 action ($a05$) 略低 —— 论文据实报告

### 通俗剖析

> "前面都是拍快照，§2.5 第一次让框架**连续工作 1 小时**（50 windows × ~1 min）。
>
> Test bed 是骨骼动作生成——**最难的任务**：每分钟输出整段舞蹈，错的话误差时空累积。
>
> **结果**：
> - 校准跟 reference 的 MPJPE 差距按每窗 $1.7 \times 10^{-3}$ rad 缓慢增长
> - 不校准则按 $4.2 \times 10^{-3}$ rad **2.5× 速率**增长
> - 50 windows 后，校准的 motion recovery 还在 $+0.53$ 稳定 plateau
> - 没有'late-window collapse'——常见的动态 calibration 失败模式没出现
>
> **方法学严谨**：
> - 3 个 action archetypes、3 个 H1/H2/H3 假设全部 pre-register
> - 全过 Holm 校正
> - $\varepsilon$ sweep 验证不依赖具体漂移强度
>
> 这一节回答了 reviewer 的'你能不能稳定工作 1 小时'问题——能。"

---

## 整体故事弧 — 论文的逻辑链

5 节 §2.x 不是 5 个独立的实验，是一个**层层 build up 的论证链**：

```
§2.1 漂移普遍存在
  ↓ "ok 这是真问题"
§2.2 物理先验让推断更准
  ↓ "ok prior 在数学上有效"
§2.3 校准让 task 性能恢复 + 揭示 rank-anisotropy 机制
  ↓ "ok 不仅推断更准, task 也回来了; 而且我知道为什么"
§2.4 跨参数 / 跨噪声 / 跨预算稳健 + 跟软件 baseline 对比
  ↓ "ok 在多种条件下都成立, 而且诚实声明边界"
§2.5 50 windows 动态漂移
  ↓ "ok 在最难的连续部署场景也工作"
————————————————————————————————
结论 (§3 Discussion):
  "FAB physics-informed Bayesian calibration framework
   是 photonic NN deployment 的通用解决方案"
```

### 5 节回答 reviewer 5 个递进的疑问

| Reviewer 疑问 | 回答节 |
|---|---|
| "drift 是真问题还是 niche?" | §2.1 |
| "FAB prior 推断质量真的好吗?" | §2.2 |
| "实际 task 能恢复吗? 跨架构都行吗?" | §2.3 |
| "改变实验条件还能 work?" | §2.4 |
| "持续动态部署呢?" | §2.5 |

每节都**专攻一件事**，**不 oversell**，**主动声明边界**——典型 Nature 级 paper 的递进论证结构。

### 5 节合起来的总声明

> "FAB physics-informed Bayesian framework：
> 
> 1. 解决一个**普遍且未解**的问题（§2.1）
> 2. **数学推断**层面更准（§2.2）
> 3. 在**4 种主流光子架构**上把 task accuracy 恢复到 reference 92-97%（§2.3）
> 4. 通过 **rank-anisotropy 机制**预测什么时候 prior 帮、什么时候不帮（§2.3 后半）
> 5. **跨多种部署条件**稳健，跟 software baseline 在 data-rich regime 持平、data-scarce regime 大幅领先（§2.4）
> 6. 在**真实 chip 漂移率下** 把性能拉回 reference 2 pp 内（§2.4）
> 7. **连续 1 小时动态漂移**下稳定工作（§2.5）"

---

## 一句话给非专业人士的论文 take-away

> "光子神经网络很快很省电，但部署后会自然走音。论文做了一个 software-only 的'调音师'：用工厂光刻报告做物理先验 + 16 个测试音的数据 + Bayesian 推断融合，**每分钟自动调一次**，能把性能从崩到 30% 拉回 92-97%。**整套方法跟具体光子架构无关**——同样的代码用在 4 种光子芯片 + 1 种 memristive 芯片都 work。"

---

## 附录：哪一节解决了什么 reviewer 反驳

| Reviewer 可能反驳 | 论文哪节防御 |
|---|---|
| "drift 不就是工程 bug 吗?" | §2.1 (4 architectures × 3 tasks 都崩) |
| "FAB 是不是 hyperparameter tuning?" | §2.2 (FAB 来自工厂光刻报告, 不可调) |
| "FAB 是不是因为多算所以更准?" | §2.2 sanity check (FAB 用步数最少) |
| "你只测了 Clements?" | §2.3 (4 architectures, 16 cells) |
| "你只测了 MNIST?" | §2.3 (Fashion-MNIST + MNIST 双数据集) |
| "你只测了 classification?" | §2.3 (classification + reconstruction); §2.5 (motion generation) |
| "FAB 是不是所有 cell 都赢?" | §2.3 (诚实: 4/8 cells 赢 + 给出 mechanism 解释) |
| "改个漂移强度 / 噪声 / probe 数, 还能用?" | §2.4 (3 sweeps + chip drift rate projection) |
| "FAB 是不是 stress test 才有用, 真实 chip 上没用?" | §2.4 (主动声明: chip-realistic regime FAB-MM gap 缩小, 但仍 within 2 pp of reference) |
| "你能跟 software baseline 比吗?" | §2.4 (output-residual ridge + NN-corrector 对比) |
| "你只测单 window, 50 window 累积怎么办?" | §2.5 (50 window dynamic, 没 collapse) |
| "你只测 1 种 action?" | §2.5 (3 archetypes 都过 Holm) |
| "memristive 也行吗?" | §2.6 (cross-domain demo, 论文最后一节, 这里没展开) |

—— 几乎每一节都对应着某个**典型 reviewer 反驳**的预防。这是 Nature 级 paper "**预先回答所有质疑**" 的 framing 哲学。

---

## 如何用这份文档

### 读法 1：从头到尾
- 读 0 节 (10-15 min) 建立 vocabulary 和直觉
- 顺着 §2.1 → §2.5 读, 每节 5-10 分钟
- 总时长约 1 小时

### 读法 2：按 reviewer 角色读
- 看 "附录" 里 reviewer 反驳列表
- 挑你最关心的反驳, 跳到对应节细读

### 读法 3：当 cheat sheet
- 跟同行讨论时, 翻到对应节看通俗剖析
- 直接背"一句话剖析"段落

### 配套读
- 直觉 + 钢琴比喻贯穿: [`calibration_intuitive_guide.md`](./calibration_intuitive_guide.md)
- 数学推导 + 矩阵形式: [`calibration_math_tutorial.md`](./calibration_math_tutorial.md)
- 数学前置补课: [`calibration_math_prerequisites.md`](./calibration_math_prerequisites.md)
