# `porttrack` — 基于稀疏外部测量的光子神经网络校准框架

<p align="center">
  <a href="README.md">English</a> | <b>中文文档</b> | <a href="REPRODUCE.md">复现指南 (REPRODUCE.md)</a> | <a href="CITATION.cff">引用信息</a>
</p>

本仓库为论文 *Photonic Neural Network Calibration from Sparse Measurements*（Fan Feng\*, Jaroslaw E. Prilepsky, Pedro Freire, Sergei K. Turitsyn，英国阿斯顿大学 Aston Institute of Photonic Technologies）的官方参考 Python 软件包与复现索引。

---

## 简介与核心发现

封装后的光子神经网络往往在数十个外部光学端口之后包含数千个热漂移相移器与微环谐振器。`porttrack` 实现了递归式外部端口状态跟踪：在每个校准窗口内保持加热器固定，注入一组微秒级无标签已知光探针，将外部输出光强与可微电路前向模型对比，并结合跨窗口传递的不确定度给出单次加热器修正（常数内存占用）。

在基于 1,520 条硅光晶圆实测光谱（`SiEPIC/openEBL-2024-10`）、70 条自由运行光纤干涉仪漂移曲线与 24 小时氮化硅微环实测轨迹校准的四类光子电路（129 至 11,088 参数）仿真中，论文得到三项核心结论：

1. **无需重建全部内部状态即可恢复计算精度**：在 15 层、11,088 参数非线性光子运动生成网络上，每窗仅用 16 个与评估序列严格隔离的无标签探针，半增益持续反馈（$\gamma^\ast = 0.5$）使末十窗三维关节平均位置误差（MPJPE）下降 **52.8%**（**19.86 降至 9.38 cm**，14/15 条评估轨迹通过稳定性判据），而每条轨迹的整体物理参数误差反而比未校准高 **8%–25%**。在参考工作点，探针仅解析 **2.1%–3.1%** 的全状态单步漂移方差，却解析了 **91.2%–94.3%**（均值 **92.6%**）按关节位置敏感度加权的漂移方差。
2. **跨窗口记忆与器件物理先验分工明确**：在 16 模 Mach–Zehnder 干涉仪（MZI）网格上，跨窗口保留后验协方差贡献了从重置均匀先验（36.8%）到工艺两块先验（67.4%）总增益（+30.6 pp）中的 **83%**；当单窗相位漂移较大且加热臂（$\varphi$）漂移显著快于分束角（$\theta$）时，两块先验相对同等调参预算标量 EKF 再提升 **+3.8 至 +8.6 pp**（$r_Q = 2.75\text{–}19$，$p_\mathrm{H} \le 0.038$）。
3. **校准输入决定可观测性与光学/电子优势反转**：在 16 模 MZI 网格半窗光学延迟条件下（$n = 24$），使用均匀激发全部 16 个光学模式的 46 个专用探针时，光学两块 EKF 显著优于电子读出层重拟合（**73.7% vs. 44.3%**）；改用 46 张固定无标签任务图像时优势反转（**光学 36.0% vs. 电子 59.5%**，每窗刷新图像时电子达 **61.2%**）。离线全状态可见度可在部署前筛出劣质探针布局（Spearman $\rho = +0.90$）。长周期运行中，通过平均 $M = 100$ 次探针将散粒噪声降低十倍反而使非线性网格中位保锁寿命从 **88.5 缩短至 30.0 窗**（精确切线性网格 12/12 保锁至 320 窗）；启动耦合器标定（62.1 降至 30 mrad RMS）、基于残差指标 NIS 的 $\theta$ 冻结以及相位主导投影控制分别应对静态失配与长周期失锁。

<p align="center">
  <img src="assets/fig1_overview.png" width="96%" alt="外部端口跟踪流程与物理先验示意">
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

本 GitHub 仓库托管轻量级参考软件包（`porttrack` v1.0.2）与小型 CPU 机理演示；论文全部多随机种子驱动脚本（含 MF-VI、BD-VI、11,088 参数动态 PIN、无模型优化器对照等）、预训练权重、Ansys Lumerical 查找表及逐实现原始结果均归档于 Zenodo（**DOI: [10.5281/zenodo.25213238](https://doi.org/10.5281/zenodo.25213238)**，审稿期通过投稿系统提供私密审稿链接，录用后以 CC BY 4.0 公开）。

正文 **图 1–5**、**表 1–2** 及支撑材料 **图 S1–S6**、**表 S1–S2**、**算法 S1** 的逐项映射请见 **[`REPRODUCE.md`](REPRODUCE.md)**。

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
