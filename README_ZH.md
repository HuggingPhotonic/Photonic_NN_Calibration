# `porttrack` — 基于稀疏外部测量的光子神经网络校准框架

<p align="center">
  <a href="README.md">English</a> | <b>中文文档</b> | <a href="REPRODUCE.md">复现指南 (REPRODUCE.md)</a> | <a href="CITATION.cff">引用信息</a>
</p>

本仓库为论文 *Photonic Neural Network Calibration from Sparse Measurements*（Fan Feng\*, Jaroslaw E. Prilepsky, Pedro Freire, Sergei K. Turitsyn，英国阿斯顿大学 Aston Institute of Photonic Technologies）的官方参考 Python 软件包与复现索引。

---

## 简介与核心发现

封装后的光子神经网络往往在数十个外部光学端口之后包含数千个热漂移相移器与微环谐振器。`porttrack` 实现了递归式外部端口状态跟踪：在每个校准窗口内保持加热器固定，注入一组微秒级无标签已知光探针，将外部输出光强与可微电路前向模型对比，并结合跨窗口传递的不确定度给出单次加热器修正（常数内存占用）。

在基于 1,520 条硅光晶圆实测光谱（`SiEPIC/openEBL-2024-10`）、70 条光纤耦合八模光子处理器自由运行光电探测器漂移轨迹（35 次双通道采集）与 24 小时氮化硅微环实测轨迹校准的四类光子电路（129 至 11,088 参数，覆盖图像分类、图像重建与三维人体运动迭代优化）仿真中，论文得出四项核心结果：

1. **稀疏探针借助跨窗口不确定度记忆保留主要增益（Figure 1）**：在 240 至 11,088 参数电路中，单次探针突发仅能移除 2.7%–27.1% 的单步漂移方差。在 16 模 Mach–Zehnder 干涉仪（MZI）网格上（$r_Q = 4.45$，$n = 24$ 独立种子），将探针数量从 46 降至 20 仍保留 **80.6%** 的校准增益（**62.9% vs. 68.6%**，未校准基线 39.3%）；即使在读数少于参数数的欠定条件（$K = 10$，160 读数 / 240 参数），准确率仍提升 **+15.7 pp**。跨窗口保留逐参数后验协方差贡献了从重置标量滤波（36.8%）到晶圆两块先验（67.4%）总增益的 **83%**。
2. **校准输入决定光学回调与电子读出重拟合的优劣反转（Figure 2）**：在 16 模 MZI 网格半窗光学延迟条件下（$n = 24$），均匀激发全部 16 个模式的 46 个多模光学探针将酉传输矩阵保真度从 **0.441 提升至 0.974**，光学两块 EKF 达到 **73.7%**（$r_Q = 19.04$ 下高于 44.3% 未校准基线、44.3% 探针电子重拟合及 59.5% 固定任务图像电子重拟合）；改用附带预存参考输出的 46 张无标签任务图像时，99% 能量集中在 7 个模式内，光学保真度跌至 **0.253**，次序完全反转（**光学 36.0% vs. 电子 59.5%**，刷新图像达 **61.2%**）。该反转在六种各向异性、各向同性与空间相关漂移条件下全部成立（$p_\mathrm{H} < 1.2 \times 10^{-4}$）。部署前离线全状态可见度（$1 - \eta_{\perp,\mathrm{SNR}}$）可有效排序候选探针布局（Spearman $\rho = +0.90$）。
3. **计算精度恢复与物理参数误差在 11,088 参数尺度发生解耦（Figure 3）**：在 15 层、11,088 参数非线性光子集成网络（PIN）上，每窗仅用 16 个与评估序列严格隔离的无标签探针，半增益持续反馈（$\gamma^\ast = 0.5$，闭环仿真未计入求解延迟）在 **15 个独立漂移实现**（45 条轨迹）上将末十窗三维关节平均位置误差（MPJPE，采用 Yan et al. 归一化 $[0, 1]$ 三维姿态坐标）降低 **39.6%**（**0.1835 降至 0.1109**，$p = 0.00018$，无漂移基线 0.021）。同期，历史反馈指令在 45/45 条轨迹上累积推高全维参数距离（**未校准 15.94 → 写入前 18.77 → 写入后 18.98**，均值 **1.19×**，几乎全部集中在 10,080 维 MZI 相位 **1.22×**，1,008 维 Kerr 增益保持 **1.01×**）。参考工作点处探针仅解析 **2.7%** 全状态方差，却解析了 **92.6%** 按关节敏感度加权的漂移方差。
4. **模型失配、光学非线性、长周期漂移与求解延迟界定部署边界（Figure 4、Table 1）**：无源定向耦合器误差超过 **37–39 mrad** 时破坏跟踪，3.2 s 启动端口标定（62.1 降至 30 mrad RMS）可将增益从 −17.8 恢复至 +22.5 pp。重复平均 $M = 100$ 次探针将散粒噪声降低十倍，却使非线性网格中位保锁寿命从 **88.5 缩短至 30.0 窗**（精确切线性对照 12/12 保锁至 320 窗）。均值回归 AR(1) 漂移下可用残差指标 NIS 冻结 $\theta$ 恢复跟踪（**58.3%–60.4%**，高于 51.2% 未校准基线），无界布朗漂移下需削弱 $\theta$ 步长而非冻结（$r_Q = 5$ 下 320 窗保锁 **11/12**，$r_Q = 19.04$ 下 1,000 窗保锁 **12/12**）。单窗 CPU 求解耗时对比光纤耦合处理器实测中位相位相关时间 $\tau = 1.77\text{ s}$，240 参数网格仅需 **62.6–150 ms**，而 11,088 参数动态 PIN 中位数达 **171 s**。

<p align="center">
  <img src="assets/fig1_overview.png" width="96%" alt="外部端口状态跟踪流程、晶圆先验与探针预算曲线">
</p>

---

## 快速安装与 CPU 验证（<5 秒）

```bash
git clone https://github.com/HuggingPhotonic/Photonic_NN_Calibration.git
cd Photonic_NN_Calibration
pip install -e ".[viz,dev]"

# 运行 5 秒 CPU 演示与全部单元测试
porttrack-demo --mode optical
pytest -v
```

无需 GPU、外部数据集或商业光学仿真许可证即可运行上述演示与测试。

---

## 复现与数据归档

本 GitHub 仓库托管轻量级参考软件包（`porttrack` v1.0.2）、晶圆先验摘要与小型 CPU 机理演示；论文全部多随机种子驱动脚本（含 MF-VI、BD-VI、15 簇 11,088 参数动态 PIN 复验、768 轨迹探针预算与空间相关漂移套件、无模型优化器对照等）、预训练权重、Ansys Lumerical 查找表及逐实现原始结果在审稿期可经由期刊编辑部合理索取，并将在论文录用后归档至带永久 DOI 的公开数据仓库（CC BY 4.0）。

正文 **Figures 1–4**、**Table 1** 及支撑材料 **Figures S1–S7**、**Tables S1–S2**、**Algorithm S1** 的逐项映射请见 **[`REPRODUCE.md`](REPRODUCE.md)**。

---

## 引用

```bibtex
@article{feng2026photonic,
  title   = {Photonic Neural Network Calibration from Sparse Measurements},
  author  = {Feng, Fan and Prilepsky, Jaroslaw E. and Freire, Pedro and Turitsyn, Sergei K.},
  journal = {Advanced Science},
  year    = {2026},
  note    = {Submitted; code at https://github.com/HuggingPhotonic/Photonic\_NN\_Calibration}
}
```
