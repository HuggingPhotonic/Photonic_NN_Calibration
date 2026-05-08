# Nature Style Revision Memo

## 1. 对本文工作的核心理解与本轮精修判断

### 1. 这篇文章研究的“big problem”到底是什么

不是一般性的 calibration，也不是某一类 photonic device 的调参问题。  
这篇文章研究的核心 big problem 是：

**训练好的 PNN，如何在真实部署后仍然保持与目标计算一致的物理状态，从而避免 pre-deployment 与 post-deployment 之间持续存在的性能鸿沟。**

这一定义比“drift correction”更高一层，因为它把问题从局部误差修补提升为：

- 训练目标如何在真实硬件中被实现；
- 一旦硬件状态偏离，如何从 noisy / partial observations 中重新识别它；
- 如何让这个识别和校准机制跨架构成立。

### 2. 为什么现有工作没有真正解决这个问题

专家判断下，现有工作大多只解决了 big problem 的局部切片，而没有解决它的核心结构：

- 很多方法是 **device-specific** 或 **control-specific** 的，只在某一类 MZI / MRR / programmable circuit 上有效。
- 很多方法本质上是在做 **retuning / compensation**，而不是在回答“芯片当前到底处在什么物理状态”。
- 即便使用 Bayesian 语言，如果 prior 不带物理结构，deployment inverse problem 仍然会是**欠约束**的，容易落入数学上可行但物理上不可信的状态。

所以现有问题没有彻底解决，不是因为大家不知道 drift 存在，而是因为**还缺一个统一、物理约束充分、并且面向 deployment state inference 的框架**。

### 3. 为什么解决这个问题重要

这件事的重要性是系统级的，而不是局部精度提升：

- 如果 deployment reliability 不能保证，PNN 的吞吐、能效和并行优势都无法转化为真正可部署的 AI 硬件价值。
- 光子 AI 的瓶颈就会停留在“实验室演示很好看，但部署后不可控”。
- 因此，这个问题决定的不是某一组实验是否漂亮，而是 **photonic AI 能否从 proof-of-concept 走向 practical hardware**。

### 4. 我们的方法为什么对这个问题有重大意义

方法的价值不只是“效果更好”，而是它抓住了 big problem 的结构本质：

- 它把 deployment drift 写成 **latent physical state inference**，而不是经验性重调。
- 它把物理先验直接引入 posterior 更新，使校准不再是抽象统计拟合，而是**物理可行域中的推断**。
- 它通过 state interface + architecture-specific embedding，把统一框架迁移到不同 photonic architectures。

因此，这项工作的意义在于：它为 photonic AI 提供的不是一个新的补丁，而是一种更接近“部署操作系统层”的统一校准逻辑。

### 5. `physics-informed` 这个层级是否在 abstract 和 introduction 中都应该出现

专家判断：**应该出现，而且必须出现，但不能写得像 slogan。**

理由是：

- 如果 abstract 里只说 Bayesian calibration，而不说 physics-informed，评审很容易把工作理解成“普通 Bayesian UQ + photonics application”。
- 如果 introduction 里不明确说明“用物理先验”和“不用物理先验”的差别，`physics-informed` 会沦为装饰词，而不是 conceptual advance。

因此，本轮精修中我采用的处理是：

- 在 **abstract** 中明确写出：generic Bayesian uncertainty models 仍然 weakly constrained，而 physics-informed prior 才能稳定 deployment inference。
- 在 **introduction** 中明确写出：without physical structure, the latent-state space remains too large；physics-informed prior 的作用是提高 identifiability 和 calibration stability。
- 在 **contribution paragraph** 中明确把它写成结果导向判断：它不是 cosmetic regularizer，而是解决 deployment inverse problem 的关键层。

### 本文的核心创新

1. 把部署后性能退化重写成**部署时贝叶斯状态估计问题**，而不是经验性 retuning。
2. 用**器件物理和制造统计**来构造 prior，而不是使用脱离硬件的抽象高斯先验。
3. 通过统一的 latent calibration state 接口，把同一套 inference-and-control pipeline 迁移到 **MZI mesh、MRR bank、hybrid PIN** 等不同架构。
4. 用分类、重建、动态动作生成三类任务说明：**deployment drift 不是某个架构的局部缺陷，而是跨架构、跨任务的系统级性能缺口**。

### 代码与结果如何支撑上述论断

- `docs/method_v8_unified_main_appendix.tex` 明确把方法写成 sequential Bayesian state estimation + control。
- `fabricated_prior/` 与 `online_calibration/prior_scale_utils.py` 说明 physical prior 不是口号，而是实际进入实验管线的变量。
- `online_calibration/render_deployment_gap_paper_series.py` 与 `online_calibration/render_nature_deployment_gap_main_figure.py` 证明整篇文章的主叙事不是零散实验，而是统一比较“未校准 / 校准后 / 零漂移参考”的系统性证据。

## 2. 原 abstract / introduction 的主要问题

### Abstract 原有问题

- 技术信息密度过高，像“方法摘要”，不像 Nature 风格的“问题-概念推进-广义意义”。
- 虽然写到了 fabrication variability / drift / noise，但“**deployment reliability 才是瓶颈**”这个大问题没有被压到最前面。
- “Bayesian photonic models”“physical constraints directly into posterior inference”等表述偏内部方法语言，不够像面向广泛读者的概念推进。

### Introduction 原有问题

- 第一段已说明 PNN 有潜力，但“现在真正卡住产业化的是部署可靠性，而不是算力展示”这一转折还可以更锋利。
- 第三段 prior art 较完整，但读感偏 catalogue，缺少一句把现有方法统一归因为“**大多仍是 device-specific compensation，而不是统一的 deployment-time inference**”。
- 第四段方法动机是对的，但有些句子更像方法章节，而不是 Introduction 中用于建立 inevitability 的论证。
- 贡献段已经较好，但还可以进一步压缩为：**统一框架是什么，为什么它比现有方法更一般，以及它为什么对 practical photonic AI 重要。**

## 3. 我实际做出的修改

### Abstract 修改方向

- 把开头改为：**photonic AI 的 promise 已成立，但部署后性能缺口才是关键瓶颈**。
- 把方法概括压缩为：**physics-constrained Bayesian inference**。
- 把“统一性”写成：**统一的是 inference-and-control loop，不是单一 universal physical parameterization**。
- 结尾不再只是说方法有效，而是明确提升到：**deployment reliability is a central bottleneck for photonic AI**。

### Introduction 修改方向

- 第一段加入 `bogaerts2020programmable`，把 PNN 放到“programmable photonic circuits 已经成熟”的大背景里。
- 第二段强化“trained weights in software vs. realized physical state in hardware”的张力。
- 第三段加入 `perezlopez2020multipurpose`，把现有 calibration/control 工作写得更完整，但收束到它们共同的局限。
- 第四段保留 Bayesian 逻辑，但把焦点集中在：**为什么 structured physical prior 对 deployment-time inverse problem 是必要的**。
- 第五段加入 `marchisio2025comprehensive`，把 digital twin 和 physical prior 的联系写清楚。

### Results 首节新增逻辑

新增的 `\subsection{Deployment drift creates a universal performance gap}` 做了三件事：

1. 先从概念层说明：deployment 会把系统从目标状态 `z^\star` 推开，见 `overview.pdf`。
2. 再用分类、重建、动态生成三种任务证明：这不是单一 benchmark 的偶发现象。
3. 最后把现象归结到本文方法动机：**既然问题本质上是 latent physical state mismatch，就应该用 probabilistic inference 来校准，而不是 ad hoc retuning。**

## 4. 叙事是否已经聚焦核心痛点和大问题

现在的主线是聚焦的，且比原稿更接近 Nature 风格：

1. **为什么这个问题重要**  
   因为 PNN 的优势来自物理实现，但同样的物理实现又让部署后状态不稳定。若 deployment 不可靠，再高的吞吐和能效也无法转化为可用 AI 硬件。

2. **解决这个问题对 PNN 的重大意义**  
   它把论文从“某个器件上的校准技巧”抬升为“让 photonic AI 真正可部署、可维护、可扩展”的系统级方案。

3. **研究动机是否清楚**  
   现在是清楚的：现有方法大多局限于 specific device / specific control rule；而 deployment drift 的本质是 uncertain physical state inference，因此需要一个 physics-informed Bayesian framework。

## 5. 现在的写法是否更符合 Nature 风格

整体上更接近以下几个 Nature 常见特征：

- 开头先讲**领域级 bottleneck**，而不是直接进入方法细节。
- 贡献写成**conceptual advance**，而不是 implementation checklist。
- 用更少的形容词，更多“为什么必然需要这项方法”的因果链。
- Results 首节先建立**普适现象**，再让后续小节去解释为什么本文方法能解决这个现象。

仍需注意的措辞边界：

- `unified` 应理解为统一 pipeline，不是统一物理参数化。
- `universal performance gap` 在科学上更稳妥的理解是“across the architectures and tasks examined here”。
- `general route to practical photonic AI` 适合作为结尾判断，不应被写成已对所有未来系统完全证明。

## 6. 关键文献核验与可直接支撑正文的文献

以下是对 abstract / introduction / results 叙事最有支撑力的参考文献。这里优先列出真正服务于论文主线的文献；benchmark、dataset、KAN 系列条目不作为正文主叙事核心证据。

### 场景重要性与光子 AI 背景

- [Woods and Naughton, *Photonic neural networks* (Nature Physics, 2012)](https://doi.org/10.1038/nphys2283)
- [Wetzstein et al., *Inference in artificial intelligence with deep optics and photonics* (Nature, 2020)](https://doi.org/10.1038/s41586-020-2973-6)
- [Shastri et al., *Photonics for artificial intelligence and neuromorphic computing* (Nature Photonics, 2021)](https://doi.org/10.1038/s41566-020-00754-y)
- [Bogaerts et al., *Programmable photonic circuits* (Nature, 2020)](https://doi.org/10.1038/s41586-020-2764-0)
- [Xu et al., *11 TOPS photonic convolutional accelerator for optical neural networks* (Nature, 2021)](https://doi.org/10.1038/s41586-020-03063-0)
- [Feldmann et al., *Parallel convolutional processing using an integrated photonic tensor core* (Nature, 2021)](https://doi.org/10.1038/s41586-020-03070-1)
- [Ashtiani et al., *An on-chip photonic deep neural network for image classification* (Nature, 2022)](https://doi.org/10.1038/s41586-022-04714-0)

### Deployment drift、noise 与 calibration prior art

- [Banerjee et al., *On the impact of uncertainties in silicon-photonic neural networks*](https://ieeexplore.ieee.org/document/9892655)
- [Milanizadeh et al., *Canceling thermal cross-talk effects in photonic integrated circuits*](https://doi.org/10.1109/JLT.2019.2923624)
- [Teofilovic et al., *Thermal crosstalk modelling and compensation methods for programmable photonic integrated circuits*](https://doi.org/10.1117/1.APN.3.5.056003)
- [Miller, *Self-configuring universal linear optical component*](https://doi.org/10.1038/nphoton.2013.267)
- [P\'erez-L\'opez et al., *Multipurpose self-configuration of programmable photonic circuits*](https://doi.org/10.1038/s41467-020-19608-w)
- [Xu et al., *Self-calibrating programmable photonic integrated circuits*](https://doi.org/10.1038/s41467-022-32062-w)
- [Liu et al., *Calibration-free and precise programming of large-scale ring resonator circuits*](https://doi.org/10.1038/s41586-025-08745-1)
- [Xiao et al., *Residual calibration for high-precision optical neural networks*](https://opg.optica.org/abstract.cfm?URI=oe-33-15-32190)
- [Hamerly et al., *Asymptotically fault-tolerant programmable photonics*](https://doi.org/10.1038/s41586-022-04703-3)
- [Mourgias-Alexandris et al., *Noise-resilient and high-speed deep learning with coherent silicon photonics*](https://doi.org/10.1038/s41467-022-33259-z)

### Bayesian / physics-informed 方法论支撑

- [Fortuin, *Priors in Bayesian deep learning: a review*](https://doi.org/10.1111/insr.12502)
- [Viana and Subramaniyan, *A survey of Bayesian calibration and physics-informed neural networks in scientific modeling*](https://doi.org/10.1007/s11831-021-09539-0)
- [Yang et al., *B-PINNs: Bayesian physics-informed neural networks for forward and inverse PDE problems with noisy data*](https://doi.org/10.1016/j.jcp.2020.109913)
- [Spitieris and Steinsland, *Bayesian calibration of imperfect computer models using physics-informed priors*](https://www.jmlr.org/papers/v24/22-0676.html)
- [Linka et al., *Bayesian physics-informed neural networks for real-world nonlinear dynamical systems*](https://doi.org/10.1016/j.cma.2022.115346)
- [Meng et al., *Learning Functional Priors and Posteriors from Data and Physics*](https://doi.org/10.1016/j.jcp.2022.111073)
- [Pensoneault and Zhu, *Efficient Bayesian physics-informed neural networks for inverse problems via ensemble Kalman inversion*](https://doi.org/10.1016/j.jcp.2024.113006)

### 文献核验说明

- 已完成对**直接支撑本文叙事的核心 photonics / calibration / Bayesian 文献**的重点核验。
- benchmark、dataset、KAN 系列与部分边缘背景条目已做题录筛查，但它们不应主导 abstract / introduction 的叙事。
- 若后续需要，我可以继续把 73 条参考文献整理成逐条 annotated bibliography。

## 7. 图像与结果首节写法说明

- 我已经把结果区的排版从“多个独立大图”重构为更接近 Nature 主文习惯的**复合图版**：一个主图用于“概念 + 分类部署缺口”，一个主图用于“重建 + 动态生成部署缺口”。
- 其中 `Fig. 1` 现在采用“上方概念总览 + 中间 b/c 双窄图 + 下方 d 宽图”的主图结构：`b` 为 `mrr_banks_degradation.pdf`，`c` 为 `mzi_degradation.pdf`，原 `pin_degradation.pdf` 顺延为 `d`；`Fig. 2` 仍采用上下两块任务结果图。panel label 采用统一的外置字母标注，避免原始 PDF 自带留白导致的 panel 漂移。
- 正文引用现在采用 `Fig. 1a`, `Fig. 1b`, `Fig. 1c`, `Fig. 1d`, `Fig. 2a`, `Fig. 2b` 这种 panel 级写法。
- 我重新核对了 `figures/` 目录，当前分类结果文件名是 `mrr_banks_degradation.pdf`。`mzi_degradation.pdf` 与 `mrr_banks_degradation.pdf` 是**像素级一致的重复导出版本**。按你最新要求，我已将 `mzi_degradation.pdf` 并入 `Fig. 1` 作为 `Fig. 1c`，不再单独立图。
- 新写的结果首节不是直接进入方法细节，而是先建立一个强结论：**deployment drift creates a recurring performance gap across architectures and tasks**。这样后续小节自然可以承接“为什么 physics-informed prior 有用”“为什么统一贝叶斯校准能恢复性能”。

## 8. 已写回的文件

- 主文稿：`z_paper_writing/sn-article.tex`
- 说明备忘：`z_paper_writing/nature_style_revision_memo.md`
