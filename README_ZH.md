# `porttrack` — 面向漂移模拟神经网络的物理信息稀疏端口跟踪框架

<p align="center">
  <a href="README.md">English</a> | <b>中文文档</b> | <a href="REPRODUCE.md">复现指南 (REPRODUCE.md)</a> | <a href="CITATION.cff">引用信息</a>
</p>

本仓库为论文 *Physics-informed sparse tracking of drifting analog neural networks*（Fan Feng\*, Jaroslaw E. Prilepsky, Pedro Freire, Sergei K. Turitsyn，英国阿斯顿大学 Aston Institute of Photonic Technologies）的官方 Python 软件包与复现代码库。

---

## 一、研究动机与科学意义

集成光子神经网络（Clements / Reck Mach–Zehnder 干涉仪网格、微环谐振器权重库、Kerr 非线性光子集成网络 PIN）与电子存内计算阵列（相变存储器 PCM 交叉阵列）通过将权重直接编码在光相位或器件电导中，大幅降低 AI 推理能耗。然而在实际部署中，热光漂移、热串扰、工艺制造误差与非晶硫系材料电导弛豫会持续改变器件内部物理状态，迅速破坏多层模拟计算。

面对真实硬件部署，传统校准思路存在三个根本性瓶颈：

1. **片内监测器难以扩展**：在大规模模拟阵列内部逐节点布置探测器会带来严重面积、插损和布线开销；实用系统只能依赖**外部输入/输出端口**，单步观测会遗漏 **73%–99.4%** 的内部物理漂移方差。
2. **输出端缩放无法逆转内部非线性混叠**：当内部相位或前层电导在平方律探测、ReLU 或 Kerr 非线性之前发生混叠时，纯输出端标量缩放（如只读全局漂移补偿 GDC）或固定探针读出回归无法恢复原始映射。
3. **物理先验决定了端口跟踪的能力边界**：`porttrack` 将少量无标签外部探针与**物理信息高斯状态空间先验**以 $O(1)$ 内存融合，在光子与电子两大硬件平台上揭示了三项核心科学发现：
   - **计算功能恢复可以与完整内部状态恢复分离**：在 11,088 参数非线性光子网络（Dynamic PIN）上，半增益持续写回（$\gamma^\ast = 0.5$）在全部 15 条独立验证轨迹上内部总状态误差反而增加 **5%–23%**（`0/15` 低于未校准），却使三维人体动作生成误差（MPJPE）下降近一半（**−48.9%**，14/15 稳定达标）。
   - **不同物理平台依赖不同类型的先验矩**：在各向异性热漂移光子网格上，**二阶协方差分块**（区分慢变分束角 $\theta$ 与快变外相位 $\varphi$）屏蔽耦合端口噪声，相对同等调参预算标量 EKF 提升 **+3.8 至 +8.6 个百分点**；在 4 个月 IBM PCM 交叉阵列上，**一阶均值衰减预测**主导收益（**+9.0 至 +10.5 个百分点**，且单个在线标量衰减因子 $\hat{a}_w$ 即可捕获 88%–100% 收益）。
   - **物理校准存在可预先计算的工程边界**：离线探针几何筛选（$1 - \eta_{\perp,\mathrm{SNR}}$，Spearman $\rho = +0.90$）、校准输入分布（设计探针 vs. 无标签任务图像）、长周期慢模态预算（320–1,000 窗口）以及 PCM 写后弛豫时钟动力学（保留老化时钟的增量微调 vs. 熔融淬火重置时钟），共同刻画了物理写回与电子补偿的适用边界。

<p align="center">
  <img src="assets/fig1_overview.png" width="96%" alt="框架总览、双矩物理先验与跨平台结果">
</p>
<p align="center">
  <em><b>图 1.</b> 无标签外部端口闭环贝叶斯跟踪流程 (A)、硅光工艺蒙特卡洛先验推导 (B)、均值偏移与协方差阻尼的后验几何 (C)、光学 MZI 与 4 个月 IBM PCM 核心恢复曲线 (D) 及 5 类模拟硬件（129–11,088 参数）评估范围 (E)。</em>
</p>

---

## 二、核心实验结果一览

### 1. 五类模拟神经网络跨架构基准汇总（对应论文 Table 1）

| 硬件架构 | 内部参数 $d$（模拟占比） | 探针数 $K$（端口读数 $D$） | 不可观测占比 $\eta_{\perp,\mathrm{SNR}}$（状态 / 任务） | 在线求解器（每窗标签） | CPU 中位耗时 | $t / \tau$（$\tau \approx 1.8\text{ s}$） | 跟踪后表现 | 对照基线 |
|---|---:|---:|:---:|---|---:|---:|---:|---:|
| **Clements-16 MZI**（19.04×，半窗延迟） | 240 (58.5%) | 46 (736) | 0.792 / **0.487** | 双块 EKF（直写，0） | **150 ms**（M4 62.6 ms） | **0.08** | **73.73%** | 59.52% 电子重拟合（任务图像） |
| **Clements-16 MZI**（5× 基准漂移） | 240 (58.5%) | 46 (736) | 0.804 / **0.763** | 校验 EKF (2.5k) / BD-VI | 288 ms / 111–114 s | **0.16** / 62–63 | 62.9% / 67.4% / 58.1% | 36.9% 未校准 / 73.86% 2.5k 标签逻辑回归 |
| **Reck-16 MZI** | 240 (58.5%) | 46 (736) | 0.791 / **0.794** | MF-VI（校验，2.5k） | 162 s | 90.2 | **69.8%** | 63.0% 矩匹配 MM |
| **MRR-1024 微环库** | 1,024 (60.6%) | 16 (512) | 0.729 / 0.218 | 单步 IEKF（纯光 / +任务） | **0.98 s** / 3.53 s | **0.54** / 1.96 | **81.5%** / 80.8% | 74.8% / 76.2% WEAK（24h 实测回放：78.8% vs 15.9%） |
| **Compact PIN**（Kerr） | 129 (100%) | 64 (256) | 0.437 / 0.000 | MF-VI（纯光 / +任务） | 20.2 s / 68.0 s | 11.2 / 37.8 | **87.0%** / 87.1% | 86.8% MM |
| **Dynamic PIN**（15 层 Kerr） | **11,088** (100%) | 16 (960) | 0.977 / **0.054** | GN-IEKF（$\gamma^\ast = 0.5$，0） | 151–171 s | 83.6–94.7 | **0.1016 m** MPJPE（**−48.9%**，14/15） | 0.1986 m 未校准（总状态误差 1.05–1.23×） |
| **IBM PCM 交叉阵列**（理想写回） | 416 (100%) | 12 (120) | 0.994 / **0.925** | EKF（直写，0） | **3.6 ms** | — | **75.0%** | 61.4% 只读 GDC |
| **IBM PCM 交叉阵列**（IBM 写噪声，4 个月） | 416 (100%) | 12 (120) | 0.994 / **0.925** | 选择性 EKF（$1.5\sigma_\mathrm{prog}$，保时钟 / 重置） | **3.6 ms** | — | **70.59%** / 56.37% | 56.44% GDC |

### 2. 同等无标签输入与半窗执行延迟下：物理写回 vs. 电子读出重拟合（$n = 24$，图 5C）

| 校准方案与输入分布 | 4.45× 漂移比 | 19.04× 漂移比 | 核心结论 |
|---|---:|---:|---|
| 未校准漂移网络 | 38.21% | 44.26% | 内部相位漂移严重破坏分类 |
| 电子仿射重拟合 — 固定光学探针 | 38.25% | 44.34% | 相位探针无法覆盖下游特征分布 |
| 电子仿射重拟合 — 固定无标签任务图像 | 58.03% | 59.52% | 强无标签电子补偿基线 |
| 电子仿射重拟合 — 每窗更新任务图像 | 59.46% | 61.16% | 更新任务图像略有提升 |
| 标量 EKF 物理写回 — 设计光学探针 | 59.99% | 68.72% | 19.04× 下标量写回亦优于电子重拟合 |
| **双块 EKF 物理写回 — 设计光学探针** | **68.07%** | **73.73%** | **+10.04 / +14.21 pp** 显著优于任务图像电子基线（$p_\mathrm{H}=4.8\times 10^{-7}$） |
| 双块 EKF 物理写回 — 无标签任务图像 | 32.49% | 35.98% | 排序反转：自然图像对光学雅可比激励不足 |

<p align="center">
  <img src="assets/fig5_efficiency_electronic.png" width="94%" alt="探针效率、CPU 延迟与物理写回 vs 电子重拟合">
</p>

### 3. 高维任务-状态解耦、长周期失锁保护与 4 个月 PCM 选择性刷新（图 6–8）

| IBM PCM 写回策略（$n = 24$，20 s – $10^7$ s） | 物理时间加权准确率 | 相对 GDC 增益 | 活跃器件写入率 |
|---|---:|---:|---:|
| 理想无噪全阵列写回 | 74.69% | +18.25 pp | 100.0% |
| **保留老化时钟・选择性写入（$1.5\sigma_\mathrm{prog}$）** | **70.59%** | **+14.15 pp**（$p_\mathrm{H}=4.8\times 10^{-7}$） | **7.29%** |
| 保留老化时钟・全阵列写入 | 64.37% | +7.93 pp | 100.0% |
| 只读 GDC 标量缩放 | 56.44% | — | 0.0% |
| 重置老化时钟・选择性写入 | 56.37% | −0.07 pp（$p_\mathrm{H}=0.95$） | 40.84% |
| 重置老化时钟・全阵列写入 | 55.71% | −0.73 pp | 100.0% |

<p align="center">
  <img src="assets/fig7_highdim_decoupling.png" width="94%" alt="11,088 参数动态 PIN 任务恢复与状态误差分离">
</p>

<p align="center">
  <img src="assets/fig8_cross_substrate_pcm.png" width="94%" alt="光学各向异性、探针筛选与 4 个月 IBM PCM 刷新边界">
</p>

---

## 三、安装与 5 秒 CPU 快速体验

```bash
git clone https://github.com/HuggingPhotonic/Photonic_NN_Calibration.git
cd Photonic_NN_Calibration
pip install -e ".[viz,dev]"

# 一键运行 <5 秒纯 CPU 跨平台演示（无需 GPU、无需外部数据下载）
porttrack-demo

# 运行完整单元测试与端到端回归测试
pytest
```

## 四、Python 模块调用示例

```python
import torch
from porttrack import (
    ClementsMesh, PortTracker, build_photonic_fab_prior,
    compute_observability, phase_invariant_fidelity, random_optical_probes,
)

torch.manual_seed(0)
mesh = ClementsMesh(n_modes=8, sigma_read=0.02, shot_coeff=0.004)
z_ref = 0.4 * torch.randn(mesh.state_dim, dtype=torch.float64)
probes = random_optical_probes(n_probes=16, n_modes=8, seed=0)
prior = build_photonic_fab_prior(mesh.n_mzi, z_ref=z_ref, mode="FAB")

# 1. 部署前无阈值可观测性诊断（Eq. 12）
obs = compute_observability(mesh.jacobian(z_ref, probes), 0.02, prior.process_std.square(), block_slices=mesh.block_slices)
print(f"有效维数 d_eff={obs.d_eff:.1f}/{obs.state_dim}, 未观测占比 eta_perp={obs.eta_perp_snr:.3f}")

# 2. 25 窗口 O(1) 内存闭环跟踪（64 位白化 SVD EKF）
drift = mesh.sample_drift_trajectory(n_windows=25, sigma_theta_step=0.02, sigma_phi_step=0.10, seed=1)
tracker = PortTracker(mesh, prior, z_ref=z_ref)
res = tracker.rollout(probes, drift, metric_fn=lambda z, _: {"fidelity": phase_invariant_fidelity(mesh.unitary(z), mesh.unitary(z_ref))})
print(f"末 10 窗保真度: {res.summary['late10_fidelity']:.3f}, 单窗耗时: {res.summary['median_cpu_ms']:.2f} ms")
```

更多完整脚本位于 `examples/` 与 `scripts/`（均为可在笔记本 CPU 数秒内运行的小规模机理演示脚本；论文完整的 MF-VI/BD-VI、15 层 11,088 参数动态 PIN 动作生成驱动、预训练权重、Lumerical 查找表及全套逐次实验源数据均已归档至 Zenodo，**DOI：[10.5281/zenodo.25213238](https://doi.org/10.5281/zenodo.25213238)**，审稿期间受限访问并提供审稿人私密链接，录用后按 CC BY 4.0 公开，详见 [`REPRODUCE.md`](REPRODUCE.md)）：
- `examples/quickstart_cpu_demo.py`：5 秒纯 CPU 光学 MZI + IBM PCM 机理演示
- `examples/optical_two_block_vs_electronic.py`：8 模合成基准下，统一 5 节点布朗桥延迟计分协议的双块 EKF vs 标量 EKF vs 电子重拟合 + 探针筛选
- `examples/pcm_four_month_refresh.py`：20 区间合成 IBM PCM 机理演示（理想写回 vs 保留时钟选择性写入 vs 重置时钟退化 vs GDC）
- `scripts/reproduce_paper_benchmarks.py`：统一核心机理验证（含 Proposition 1 风险分解与触发式 Schmidt–Kalman NIS 冻结检查）与 JSON 导出脚本
- 完整逐图逐表与 **Algorithms S1–S5** 精确复现映射请参阅 [`REPRODUCE.md`](REPRODUCE.md)。
