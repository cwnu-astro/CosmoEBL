# CosmoEBL

**在任意宇宙学下自洽计算河外背景光（EBL）与 γγ 光深。**

[English](README.md) | **简体中文**

**官网与文档：<https://cwnu-astro.github.io/CosmoEBL/zh-cn/>**

[安装教程](https://cwnu-astro.github.io/CosmoEBL/zh-cn/install/) ·
[快速入门](https://cwnu-astro.github.io/CosmoEBL/zh-cn/tutorials/) ·
[数据与说明书](https://cwnu-astro.github.io/CosmoEBL/zh-cn/data/) ·
[在线计算器](https://cwnu-astro.github.io/CosmoEBL/zh-cn/demo/) ·
[视频介绍](https://github.com/cwnu-astro/CosmoEBL/releases/tag/intro-video) ·
[API 参考](https://cwnu-astro.github.io/CosmoEBL/zh-cn/api/cosmoebl/)

[![arXiv](https://img.shields.io/badge/arXiv-2612.42633-b31b1b.svg)](https://arxiv.org/abs/2612.42633)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
![Status](https://img.shields.io/badge/status-pre--release-orange.svg)
[![CWNU Astronomy](https://img.shields.io/badge/CWNU-Astronomy-2C6C7C.svg)](https://github.com/cwnu-astro)

由**西华师范大学物理与天文学院**开发。

> ⚠️ **预发布版本。** 各层都已移植完成，并与原始代码核对过；但在第一个正式版本
> 发布之前，公开接口仍可能变动。

## 这个包解决什么问题

高能 γ 光子在星系际空间传播时会与河外背景光（EBL）碰撞、通过 `γγ → e⁺e⁻` 湮灭，
衰减服从 `exp(−τ_γγ(E, z))`。`agnpy`、`gammapy` 以及 Franceschini / Finke /
Domínguez 等模型的发布表提供的，是**在该模型假定的固定 ΛCDM 宇宙学下预先算好的 τ 查表**。
`ebltable` 还能用给定的 ΛCDM 参数重算视线积分，但被积分的 EBL 仍是模型在它自己的
宇宙学下算出来的。

问题在于：τ 本身依赖宇宙学。星系共动光度密度 `j_ν(λ,z)` 是从观测流量经 `L = 4πD_L²F`
推出来的，红移壳层的共动体积 `ΔV_C` 也依赖背景膨胀史，而光子的传播路径元 `dl/dz`
同样如此。**一旦你把宇宙学换掉，这些查表就悄悄地不再自洽——而且不会报任何错。**

这个问题不是学术洁癖。目前已经有一批工作在用 γ 射线衰减去**反过来测量 H₀**，
却使用着假定了某个 H₀ 的 τ 表，存在真实的循环依赖风险。

`cosmoebl` 不查表。它从光度密度表出发，在**你给定的平直膨胀史下**重新走完整条链：

```
j_ν(λ,z)  ──宇宙学重标定──▶  j_ν^new  ──视线积分──▶  λI_λ(λ,z)
                                                        │
                                                        ▼
    τ_γγ(E, z_s)  ◀──三重积分──  n_EBL(ε, z)  ◀──单位换算──┘
```

## 设计原则

1. **宇宙学是参数，不是常量。** 所有物理模块只依赖一个 `Cosmology` 协议
   （`H(z)`、`D_C`、`D_L`、`dt/dz`、`ΔV_C`）。PAge、ΛCDM、wCDM 等任何实现该协议的
   空间平直模型都可以插进来，不需要改动 EBL 代码一行。
2. **核心不依赖重型库。** 光度密度 → EBL → τ 这条链只需要 `numpy` + `scipy`。
   `agnpy`、`emcee`、`matplotlib` 全是 optional extras。这样引擎本身可以被独立
   安装、独立验证、独立引用。
3. **不确定度是一等公民。** 光度密度的观测误差按红移 bin 线性传播到 τ，
   而不是事后拍一个百分比。
4. **精确解与快速解都要有，并且误差可测。** 完整积分与 emulator 并存，
   emulator 必须报告自己相对精确解的误差上界。
5. **可复现。** 每次计算光深表、建立模拟器或做拟合，都会在输出旁写一份记录：git commit、
   所用设置、输入数据校验和与依赖版本。

## 安装

需要 Python 3.11–3.13。软件尚未发布到 PyPI，请从源码安装：

```bash
git clone https://github.com/cwnu-astro/CosmoEBL
cd CosmoEBL
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[all]"  # SED 建模、似然、采样器、绘图
```

只装 `python -m pip install -e .` 就是 EBL 与光深引擎本身，仅依赖 `numpy` 和
`scipy`；`".[sed]"` 再加上 SED 建模（agnpy）。Conda、Windows、macOS 的做法和安装后的
检查见[安装教程](https://cwnu-astro.github.io/CosmoEBL/zh-cn/install/)。

参与开发：

```bash
python -m pip install -e ".[dev]"
pytest
ruff check src tests tools
```

`requirements-dev.lock` 记录了一组**实测能跑通全部测试**的精确版本；
`pyproject.toml` 里是支持的版本区间。要精确复现某个结果就用 lock 文件：

```bash
pip install -r requirements-dev.lock
```

## 快速上手

```bash
# 某个 PAge 背景下的 γγ 光深，含 S21 观测不确定度传播
cosmoebl tau --t0 13.72 --h0 69.1 --q0 -0.471 \
             --z-max 3.5 --source-redshift 1.6772 \
             --with-uncertainty --out results/

# 单源拟合，配置决定固定/释放宇宙学
cosmoebl fit --config configs/scheme_a.yaml \
             --source "FL16Y J0159.5+1046" --redshift 1.6772 \
             --sed "examples/FL16Y_J0159/FL16Y J0159.5+1046_fit_data.csv" \
             --profile smoke --out results/

# 建一个 (t0,H0,q0) → τ 的插值器，并实测它的误差（约 10 分钟）
cosmoebl emulator --n-nodes 4 --z-max 3.5 --validate 8 --progress --out emulator.npz
```

在 Windows PowerShell 里请把每条命令写成一行，那里的 `\` 不能续行。`--profile smoke` 只检查
拟合能否跑通，一两分钟结束，按设计最后会提示 `NO parameter table`；正式拟合用
`--profile science`，单核约 10 小时。

```python
import numpy as np
from cosmoebl.cosmology import PageCosmology
from cosmoebl.ebl import rescale_to_cosmology, optical_depth_with_uncertainty

cosmo = PageCosmology(t0_gyr=13.72, h0=69.1, q0=-0.471)
energy_tev = np.geomspace(0.03, 30.0, 40)            # observed energies
result = optical_depth_with_uncertainty(
    rescale_to_cosmology(cosmo), energy_tev, z_max=3.5, source_redshifts=[1.6772]
)
tau, sigma_tau = result.at_source_redshift(1.6772)   # each [source, energy]; row 0 is this source
```

完整的单源联合拟合步骤见官网的[快速入门](https://cwnu-astro.github.io/CosmoEBL/zh-cn/tutorials/)。

## 单对象 SED 数据处理

`prepare-sed` 将一个原始 SED CSV 整理为拟合表，并生成处理前、后的两张图。
安装当前源码的处理依赖后运行：

```bash
pip install -e ".[prepare]"
cosmoebl prepare-sed "path/to/FL16Y J0000.0+3145/_5352768007_Sed.csv" \
    --out results/sed_prepared
```

源名默认取 CSV 所在文件夹名，也可用 `--source-name` 指定。
默认输出 `{源名}_fit_data.csv`、`{源名}_SED.png` 和
`{源名}_fit_data_SED_plot.png`，图片文件名中的空格改为下划线。
省略 `--out` 时保存到输入文件所在目录；已有结果需加 `--overwrite` 才替换。
`--no-plots` 只导出表格。此命令只处理单个对象，不启动拟合。

```python
from cosmoebl.pipeline import prepare_sed

result = prepare_sed(
    "path/to/FL16Y J0000.0+3145/_5352768007_Sed.csv",
    output_directory="results/sed_prepared",
)
print(result.fit_csv, result.detections, result.upper_limits)
```

输入频率单位为 Hz，流量及误差为 νFν，单位 erg cm⁻² s⁻¹。
保留原脚本的筛选规则：100 MeV 及以上，同频率先保留最新参考年份；
低能段使用所有年份。同频率的测量点反方差加权合并，计入组内散布和
5% 误差下限；上限单独保留其中最大的值。完整规则和字段说明见
[SED 处理接口说明](docs/sed-preparation.md)。

## 现状

分层与移植决策见
[`docs/architecture.md`](docs/architecture.md)。

| 层 | 状态 |
|---|---|
| `io` 参考表 + 溯源 | ✅ |
| `cosmology` PAge / ΛCDM | ✅ |
| `ebl` 重标定 → EBL → 光深 → 不确定度 → emulator | ✅ |
| `sed` 单区 Syn+SSC（依赖 agnpy） | ✅ |
| `likelihood` H(z) / SNe / 类星体 / SED，可组合 | ✅ |
| `inference` 先验 / 采样 / **收敛门禁** | ✅ |
| `pipeline` 单源拟合 · `cosmoebl fit` | ✅ |
| `pipeline` 批处理整个星表 | ✅ |

**验证情况**：在 S21 自己的宇宙学下重算他们的 EBL，还原发表曲线至 1–4%；
与 legacy 引擎在同一设置下 τ 和 σ_τ 均吻合到 1e-8，SED 前向模型吻合到 3.5e-7
（且残差完全由有意修正的 `Gyr_per_H0` 常数经 `F ∝ D_L⁻²` 解释），四个似然的
χ² 吻合到 1e-7 或更好；Breit–Wheeler 截面峰值 0.256 σ_T @ ε≈2ε_th，与文献一致。

**收敛门禁**：`parameter_table()` 在诊断不通过时**拒绝出表**。用真实数据实测——
研究代码的快速测试档（38 walker、2+4 步）下 8 个参数的"后验半宽"全部落在初始撒点
宽度的 0.63–1.23 倍；跑到 800+4000 步后，H₀ 的后验半宽是 **2.7**（与 Wang et al. 的
参考值 2.8 一致）。

**性能**（每次似然调用，legacy 默认设置下）：

| | 实测 |
|---|---|
| legacy 光深引擎（τ + σ_τ） | 53.66 s |
| 本包精确链 | 1.36 s |
| emulator 查表 | **112 µs** |
| agnpy Syn+SSC 正向模型（74 个能量点） | 197 ms |

光深不再是瓶颈之后，一次完整的 SED 似然约 200 ms，其中 99% 在 agnpy（其中又有
79% 是 astropy 单位系统的开销，不是算术）。一条 science 链（179,200 次调用）约
**10 小时/源/核**；`cosmoebl batch --workers N` 按源并行，接近线性加速。
数字由 `tools/bench.py` 生成（中位数），改了代码就重跑它，别手改。

原始研究代码保存在 [`legacy/`](legacy/) 下作为参考实现，未作任何修改；每个移植的层
都以它为回归基准。

## 复现参考拟合

仓库自带校验过的 H(z)、Pantheon+ 和类星体原始星表、18 个参数的先验、移植过来的
三轮 Nelder–Mead 预拟合与游走者初始化，以及一条可与 `FL16Y J0159.5+1046` 参考输出逐项
对照的命令：

```bash
pip install -e ".[all]"
cosmoebl legacy-fit --profile quick --processes 1 --out results/FL16Y_J0159_quick
```

时间主要花在三轮预拟合上。加 `--nm-runs 1` 后单核实测 9 分 20 秒；`--processes 8` 可以缩短
采样时间。

一次运行的全部设置（18 个先验、Nelder–Mead 预拟合、交互初值窗口、emcee 采样规模、积分
网格、输出开关）都写在一个文件里：

```bash
cosmoebl legacy-fit --config configs/legacy_fit.yaml
cosmoebl legacy-fit --print-config          # 打印每一项设置最终的取值
```

文件里没写的项使用默认值；写错的键名会直接报错，不会被悄悄忽略。

- **后台运行**：在 YAML 顶层设 `background: true`，效果类似 `nohup`。命令会返回进程编号和
  日志路径，关闭终端后拟合继续。后台模式一律不打开手动调参窗口，即使设了
  `visualization.enabled: true` 或加了 `--visualize`。输出写入 `legacy_fit_console.log`，
  进程编号存在 `legacy_fit.pid`，都在 `output.directory` 下。默认 `background: false`，即
  前台运行。
- **输入与输出路径**：SED 数据用 `data.sed` 指定，与其他星表写在一起。相对路径以
  `data.root` 为起点，也可以写绝对路径。`root: null` 时，星表使用软件包自带的离线数据，
  SED 的相对路径以当前工作目录为起点。`output.directory` 指定结果目录，相对于工作目录。
  `--sed` 和 `--out` 可临时覆盖。旧文件里的 `source.sed` 仍然可用，但不要与 `data.sed`
  同时写。
- **调参窗口**：`--visualize` 会在 MCMC 之前打开 SED 初值窗口；也可以在文件里设
  `visualization.enabled: true`，默认打开。YAML 里列出的参数既显示为滑块，也是窗口中
  Nelder–Mead 按钮优化的对象，未列出的参数保持 YAML 中的初值。窗口可以重置、保存，或保存并
  开始运行；保存的初值会在运行目录里生成一份完整、可再次使用的 YAML。窗口需要桌面环境，
  程序会一直等它关闭。交互示例配置默认打开窗口；无人值守时请设
  `visualization.enabled: false` 或加 `--no-visualize`。

精确的 S21 计算链默认走 `cosmoebl.ebl`，它把中心光子场和 15 个 S21 误差响应放在同一次积分里
完成，不再逐个计算：quick 网格每次调用从 50.0 s 降到 1.00 s，science 网格从 226 s 降到
8.33 s，τ 和 σ_τ 与参考引擎吻合到 8×10⁻⁹。设 `opacity.engine: legacy` 可换回原始路径作对照。

`legacy-fit` 把采样链写进 `*_chain.csv`，是否收敛由使用者判断。使用 science 结果之前请先检查；
链文件按“保存的步、再按游走者”的顺序排列：

```python
import pandas as pd
from cosmoebl.inference import diagnose

walkers = 64  # legacy_fit_config.yaml 里的 sampler.walkers
table = pd.read_csv("results/my_run/Source_Name_joint_mcmc_chain.csv")
table = table.drop(columns="log_probability")
chain = table.to_numpy().reshape(-1, walkers, table.shape[1])
print(diagnose(chain, list(table.columns)).summary())
```

完整的输出清单、配置说明，以及原生的 18 维拟合配置 `configs/legacy_joint.yaml`，见
[`PHASE1_LEGACY_COMPAT.md`](PHASE1_LEGACY_COMPAT.md)。安装、第一次运行、每项设置和
18 个参数的含义，见中文教程 [`docs/manual.zh.md`](docs/manual.zh.md)；
`docs/CosmoEBL 使用说明书.docx` 是同一份内容的 Word 版。

## 科学背景

本引擎为一项联合分析而开发，涉及三部分：以 PAge 参数化的背景宇宙学、高红移 *Fermi*
BL Lac 天体的单区同步辐射 + SSC 辐射，以及 Saldana-Lopez et al. (2021) 的 EBL 模型。

主要参考文献：

| | |
|---|---|
| EBL 模型 | Saldana-Lopez et al. 2021, MNRAS 507, 5144 |
| SSC 辐射过程 | Nigro et al. 2022, A&A 660, A18（`agnpy`） |
| PAge 参数化 | Huang 2020, ApJL 892, L28 |
| 宇宙学参考 | Wang et al. 2024（PAge Type-I 类星体关系） |
| 采样器 | Foreman-Mackey et al. 2013, PASP 125, 306（`emcee`） |

## 署名

本包由**西华师范大学物理与天文学院**天文课题组开发与维护。

项目和仓库名为 **CosmoEBL**；PyPI 上的包名、导入名和命令行工具按 Python 惯例用小写
`cosmoebl`，指的是同一个软件。

**联系方式**：问题反馈和功能建议请提交到
[Issues](https://github.com/cwnu-astro/CosmoEBL/issues)；其他事宜请写信至
<xiangyunchuan@cwnu.edu.cn>。

## 许可证

BSD 3-Clause，见 [LICENSE](LICENSE)。

## 引用

使用 CosmoEBL 时，请引用介绍它的论文：

> Xiang, Y., Li, H., Chen, H., Zhang, N. 2026, *CosmoEBL: Self-Consistent Joint
> Modeling of Cosmological Distances, BL Lac SEDs, and EBL Absorption*,
> [arXiv:2612.42633](https://arxiv.org/abs/2612.42633)

BibTeX 条目见[官网](https://cwnu-astro.github.io/CosmoEBL/zh-cn/#citation)；GitHub 页面上的
*Cite this repository* 给出的也是这篇论文（来自 `CITATION.cff`）。

**使用 cosmoebl 时，也请引用它所依据的工作。** 这不是客套：每一条都是原作者公开提出的引用
要求，他们的工作就在本软件算出的每个数字里。完整条目见 `CITATION.cff` 和 `NOTICE`。

| 用到了 | 请引用 |
|---|---|
| 任何功能 | Saldana-Lopez et al. 2021, MNRAS 507, 5144（软件包自带其 EBL 模型的数据表） |
| PAge 背景宇宙学 | Huang 2020, ApJL 892, L28 |
| `cosmoebl.sed` | Nigro et al. 2022, A&A 660, A18（agnpy） |
| `cosmoebl.inference` | Foreman-Mackey et al. 2013, PASP 125, 306（emcee） |
| `sn` 似然 | Brout et al. 2022, ApJ 938, 110；Scolnic et al. 2022, ApJ 938, 113 |
| `hz` 似然 | Moresco et al. 2020, ApJ 898, 82 |
| `qso` 似然 | Lusso et al. 2020, A&A 642, A150 |
| 自带的先验 | Wang et al. 2024, ApJ 962, 103 |
