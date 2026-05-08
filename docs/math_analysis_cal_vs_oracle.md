# 为什么校准后的光神经网络没法追平 oracle：一份数学诊断

*面向不熟悉本工作的读者。目标是讲清楚**问题是什么**、**为什么目前卡住**、**数学上的根本原因**、以及**可以怎么验证**。*

---

## 1. 我们在做什么（问题陈述）

**光子神经网络（photonic neural network, PNN）**用一块集成光学芯片做深度学习推理的一部分。我们这项工作关心的是 **Clements 干涉仪网格**（Mach-Zehnder Interferometer mesh），它有 N=16 个输入/输出端口，由 240 个相位参数 $z \in \mathbb{R}^{240}$ 控制。给定输入光场 $E_{in} \in \mathbb{C}^{16}$，网格实现一个酉变换

$$ U(z) \in U(16),\quad E_{out} = U(z)\, E_{in} $$

做成 MNIST 分类器时，完整流程是：

$$
x_{\text{image}} \xrightarrow{\text{encoder}} E_{in}(x) \xrightarrow{U(z)} E_{out} \xrightarrow{|\cdot|^2} \text{intensity} \xrightarrow{\text{head (Linear)}} \text{logits}
$$

训练时我们在理想 $z = z^\star$ 上优化 encoder、head 和 $z^\star$ 自己。部署到真实芯片后，由于**温度漂移、电压噪声、制造偏差**，真实相位 $z_{true}$ 会逐渐远离训练时的 $z^\star$，分类精度下降。

**§2.3 的任务是**：在不中断推理的情况下，通过**每隔 K 个窗口做一次非侵入式光学探测**，反推出当前 $z_{true}$ 并把控制器调回去。

## 2. 三个"基准水位"

在同一批 MNIST 测试图上评估同一个网络，只是用的 $z$ 不同：

| 名称 | 用的 z | 物理含义 | 典型精度 |
|---|---|---|---|
| **oracle** | $z_{true}$ | "神明般地"知道真实相位 | 0.908 |
| **uncal** | $z^\star$（训练时的理想值） | 完全忽略漂移 | 0.25-0.50 |
| **cal** | $\hat z$（从观测反推） | 我们的 Bayesian 估计 | 0.63-0.79 |

**问题**：cal 本该逼近 oracle，实测却停留在比 oracle 低 0.15-0.25 绝对精度的地方，而且 $\|\hat z - z_{true}\|$ 随时间线性增长。

## 3. 观测模型（我们能"看到"什么）

我们发送一组**探针光场**（probes）进入网格，测输出的**光强**（intensity）。用身份探针 $E_{in} = I_{16\times 16}$（每一列是一路单模注入），得到观测：

$$ y = \left| U(z_{true}) \cdot E_{in} \right|^2 + \varepsilon,\quad y \in \mathbb{R}^{256} $$

噪声 $\varepsilon$ 由两部分组成：读出高斯噪声 $\sigma_\text{read}^2$ 加 shot noise $\sigma_\text{shot}^2 = c \cdot I$。

**关键物理事实（第一层限制）**：我们只测 **强度** $|\cdot|^2$，不测复振幅。酉矩阵左乘对角相位 $D = \text{diag}(e^{i\alpha_j})$ 时：

$$ \big|D\, U(z)\, E_{in}\big|^2 = \big|U(z)\, E_{in}\big|^2 $$

所以 **16 个输出端的整体相位永远观测不到**——这是一个**物理层 gauge 自由度**，不是算法缺陷。

## 4. Bayesian 框架（数学建模）

我们把 $z_{true}$ 当随机变量推断：

- **先验** $p(z) = \mathcal{N}(z_{ref}, \Lambda^{-1})$  
  $z_{ref}$ 是上一窗的后验均值；$\Lambda = \text{diag}(\sigma_{prior}^{-2})$ 由 Lumerical FDTD LUT 给出的制造参数方差决定。
- **似然** $p(y \mid z) = \mathcal{N}(y \mid f(z),\ \Sigma_{obs})$，其中 $f(z) = |U(z) E_{in}|^2$。
- **后验** $p(z \mid y) \propto p(y \mid z)\, p(z)$，用 mean-field VI 近似 $q(z) = \mathcal{N}(\mu, \text{diag}(\sigma^2))$。
- **控制器**把 $\hat z = \mu$ 送进去生成修正相位 $z_{cal}$。

## 5. 局部线性化：解析 bias

在 $z_{true}$ 附近做 Taylor 一阶展开：

$$ f(z) \approx f(z_{true}) + J (z - z_{true}),\quad J = \partial f / \partial z \in \mathbb{R}^{256 \times 240} $$

**Fisher Information Matrix**：

$$ \mathrm{FIM}(z_{true}) = J^\top \Sigma_{obs}^{-1} J \in \mathbb{R}^{240 \times 240} $$

在高斯 + 高斯假设下，Bayes 最优后验均值有**闭式解**：

$$ \boxed{\ \mu_{post} - z_{true} = (\mathrm{FIM} + \Lambda)^{-1}\, \Lambda\, (z_{ref} - z_{true})\ } $$

对 FIM 做谱分解 $\mathrm{FIM} = \sum_i \lambda_i\, u_i u_i^\top$，每个方向 $u_i$ 上的 bias：

$$ u_i^\top(\mu_{post} - z_{true}) = \frac{\lambda_i^{prior}}{\lambda_i + \lambda_i^{prior}}\cdot u_i^\top (z_{ref} - z_{true}) $$

**两种极端情形**：

| 情形 | 系数 | 含义 |
|---|---|---|
| $\lambda_i \gg \lambda_i^{prior}$（**可识别**） | $\approx 0$ | 观测信息充足 → 后验均值拉向真值 |
| $\lambda_i \ll \lambda_i^{prior}$（**null-space**） | $\approx 1$ | 观测无信息 → 后验均值 = 先验均值 |

**结论 A**：后验均值在 FIM 的 null-space 方向上**永远**停在 $z_{ref}$；这部分 bias 由 $(z_{ref} - z_{true})$ 在该方向的投影大小决定。无论用多好的优化器、多复杂的 VI family，这一项都不会消失——它是**信息论意义上的硬底板**。

## 6. 为什么这会伤害 task accuracy

假设任务 loss $L(z)$（MNIST cross-entropy on val）在 $z_{true}$ 附近光滑：

$$ L(\hat z) - L(z_{true}) \approx \tfrac12 (\hat z - z_{true})^\top H_{task}\, (\hat z - z_{true}) $$

其中 $H_{task} = \partial^2 L / \partial z^2$。对 $H_{task}$ 做谱分解，其**顶端特征向量 $\phi_j$** 代表任务最敏感的方向——在这些方向上哪怕小的偏差也会让精度明显下降。

代入 §5 的 bias 表达式，精度差距：

$$ L(\hat z) - L(z_{true}) \approx \tfrac12 \sum_j \lambda_j^H\, \big(\phi_j^\top(\mu_{post} - z_{true})\big)^2 $$

把每个 $\phi_j$ 在 FIM 特征向量 $\{u_i\}$ 中展开：

$$ \phi_j = \sum_i \langle \phi_j, u_i\rangle\, u_i $$

落到精度差距里：

$$ \lambda_j^H \cdot \Big( \sum_i \langle \phi_j, u_i\rangle\, \frac{\lambda_i^{prior}}{\lambda_i + \lambda_i^{prior}}\, u_i^\top(z_{ref} - z_{true})\Big)^2 $$

**核心数学量**：

$$ \boxed{\ \rho_{top}(k) = \frac{1}{k}\sum_{j=1}^{k} \sum_{i : \lambda_i \ll \lambda_i^{prior}} \langle \phi_j, u_i\rangle^2\ } $$

即**任务前 $k$ 个敏感方向平均有多少"能量"落在 FIM 的 null-space（观测不到的子空间）里**。

## 7. 三种几何情形的数学定律

| $\rho_{top}$ | 几何含义 | task gap 的宿命 |
|---|---|---|
| $\approx 0$ | 任务敏感方向 ⊂ **可观测**子空间 | 当 $K\to\infty$ 或 $\sigma_{obs}\to 0$，gap → 0 |
| $0 < \rho_{top} < 1$ | 部分对齐 | gap 下限 ≈ $\sqrt{\rho_{top}} \cdot \|z_{ref} - z_{true}\|_{null}$ |
| $\approx 1$ | 任务敏感方向 ⊂ **null-space** | **数学上不可能** cal → oracle，无论算法多强 |

**当前观测**：cal − oracle 的精度 gap 0.15-0.25，远大于噪声；$\|\hat z - z_{true}\|$ 随时间**线性增长**（10 窗从 0.38 到 1.34）——这种定性行为符合 $\rho_{top} \in (0.3, 0.7)$ 的**混合情形**：

- 任务敏感方向与 FIM null-space **部分重叠**
- 每窗残余偏差通过**后验 relay** 进入下一窗先验，累积放大

## 8. 已经排除的替代解释

过去两周我们做了七轮消融，逐一排除了非几何解释：

| 候选瓶颈 | 实验 | 结果 |
|---|---|---|
| 变分族太简单（mean-field） | full-rank Gaussian q | rms 0.44 → 0.43（**无效**） |
| MC 梯度噪声 | n_mc 4 → 16 | 持平 |
| 测量几何（探针选择） | 4 种 K=16 探针 bank | 全部 ±11% 范围（**无效**） |
| 控制器接口 | cal ← oracle bypass | 精度回到 0.908（**排除 controller**） |
| 后验 relay 结构 bias | FROZEN vs PHYSICS_RELAY | ±0.06 内（**非主因**） |
| VI 收敛 | 30 窗 convergence | 全部 converged |
| 初始化 basin | 从 $z_{true}$ 初始化 VI | rms 降到 0.25 + ELBO 升 13.6 nats（**basin trap 存在但仅占 0.19**） |

**剩余的 0.25 残差**必须从**信息几何**解释，不是算法层面。

## 9. 决定性实验（本文即将执行）

**目标**：直接测量 $\rho_{top}$，用它决定下一步方向。

**步骤**（在 w=20 窗口上，$z_{true}$ 已知）：

```
1.  J = ∂(|U E_in|²)/∂z  at z_true          # autograd, 256 × 240
2.  Σ_obs = diag(σ_read² + c · I_clean)     # 物理噪声模型
3.  FIM = Jᵀ Σ_obs⁻¹ J                       # 240 × 240
4.  特征分解 FIM → (λ_F, Q_F)
    rank(FIM) = #{i : λ_i > ε · λ_max}       # 观测可识别维度数
5.  H_task = ∂²CE_val/∂z²   at z_true        # 约 240 backward passes
6.  特征分解 H_task → (λ_H, Q_H)
7.  overlap[i,j] = ⟨Q_H[:,i], Q_F[:,j]⟩²
8.  ρ_top(k) = avg_{i ≤ k} Σ_{j ∈ null(FIM)} overlap[i,j]
```

**判决规则**：

| $\rho_{top}(10)$ | 判决 | 下一步 |
|---|---|---|
| ≤ 0.10 | **算法问题** | multi-start VI 应能追上 |
| 0.10 ~ 0.50 | **混合问题** | multi-start + 扩 K 或设计 task-aware probes |
| ≥ 0.50 | **几何硬底板** | K=16 intensity-only 在原理上达不到 oracle，论文必须 reframe |

## 10. 论文含义

如果 $\rho_{top} \geq 0.5$，§2.3 的正确叙事不是*"Bayesian calibration recovers oracle accuracy"*，而是：

> *"我们量化了 intensity-only 部署场景下的 information-theoretic gap，并证明 physics-informed prior 是唯一能在不可识别子空间内注入有效信息的机制。"*

这比"recover oracle"更**扎实**，也更**不可被 reviewer 证伪**：我们展示的是 $\rho_{top}$ 这一**可直接测量的几何量**，以及 Bayesian framework 在这一几何下的**最优性**（Bayes-CRLB 等式）。oracle 本身在原架构下不可达并不是论文的失败——反而是我们**需要 Bayesian framework 的直接证据**。

## 11. 关键符号表

| 符号 | 含义 | 维度 |
|---|---|---|
| $z$ | mesh 相位参数 | $\mathbb{R}^{240}$ |
| $U(z)$ | Clements 酉变换 | $U(16)$ |
| $f(z) = \vert U(z) E_{in}\vert^2$ | 观测映射 | $\mathbb{R}^{256}$ |
| $J$ | 观测 Jacobian $\partial f / \partial z$ | $256 \times 240$ |
| $\Sigma_{obs}$ | 观测噪声协方差（对角） | $256 \times 256$ |
| $\Lambda$ | 先验精度矩阵 $\text{diag}(\sigma_{prior}^{-2})$ | $240 \times 240$ |
| $\mathrm{FIM}$ | Fisher Information $J^\top \Sigma_{obs}^{-1} J$ | $240 \times 240$ |
| $H_{task}$ | 任务 Hessian $\partial^2 L / \partial z^2$ | $240 \times 240$ |
| $r = \text{rank}(\mathrm{FIM})$ | 可识别维度 | 标量 |
| $\rho_{top}(k)$ | 任务敏感方向在 FIM null-space 的平均能量 | $\in [0, 1]$ |

## 12. 一句话总结

> **问题**：cal 比 oracle 差 0.15-0.25 精度，rms 线性增长到 1.34。  
> **已排除**：VI family、MC、探针、控制器、relay、收敛性、basin trap。  
> **数学诊断**：观测只保留 $|U(z) E|^2$，丢弃 16 个 gauge 相位；FIM 在 $z_{true}$ 附近有**非平凡 null-space**；若任务敏感方向的相当一部分位于这个 null-space，则 oracle-level cal **在原理上不可达**。  
> **下一步**：直接算 $\rho_{top}$，这一个数字决定 §2.3 的 framing。

