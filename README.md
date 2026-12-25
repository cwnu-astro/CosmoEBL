# CosmoEBL

**Cosmology-consistent extragalactic background light and γγ opacity.**

The project is **CosmoEBL**; the package, the import and the command are
lowercase, as Python convention has it: `pip install cosmoebl`,
`import cosmoebl`, `cosmoebl fit ...`.

Developed at the **School of Physics and Astronomy, China West Normal
University (CWNU)** · 西华师范大学物理与天文学院

[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
![Status](https://img.shields.io/badge/status-pre--release-orange.svg)
[![CWNU Astronomy](https://img.shields.io/badge/CWNU-Astronomy-2C6C7C.svg)](https://github.com/cwnu-astro)

> ⚠️ **Pre-release.** Every layer is ported and validated against the original
> code, but the public API may still change before the first tagged release.

---

## 中文说明

### 这个包解决什么问题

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

### 设计原则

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
5. **可复现。** 每个输出文件记录 git commit、配置哈希、输入数据校验和与依赖版本。

### 安装

```bash
# 以下三条 pip install 要等发布到 PyPI 后才能用；现在请用下面的源码安装
# 核心引擎（仅 numpy + scipy）
pip install cosmoebl

# 加上 SED 建模（agnpy）
pip install "cosmoebl[sed]"

# 完整功能：似然、采样器、绘图
pip install "cosmoebl[all]"

# 开发
git clone https://github.com/cwnu-astro/CosmoEBL
cd CosmoEBL
python -m venv .venv && .venv/Scripts/activate     # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check src tests tools
```

`requirements-dev.lock` 记录了一组**实测能跑通全部测试**的精确版本；
`pyproject.toml` 里是支持的版本区间。要精确复现某个结果就用 lock 文件：

```bash
pip install -r requirements-dev.lock
```

### 快速上手

```bash
# 单源拟合，配置决定固定/释放宇宙学
cosmoebl fit --config configs/scheme_a.yaml \
             --source "FL16Y J0159.5+1046" --redshift 1.6772 \
             --sed path/to/source_fit_data.csv \
             --profile science --out results/

# 某个 PAge 背景下的 γγ 光深，含 S21 观测不确定度传播
cosmoebl tau --t0 13.72 --h0 69.1 --q0 -0.471 \
             --z-max 3.5 --source-redshift 1.6772 \
             --with-uncertainty --out results/

# 建一个 (t0,H0,q0) → τ 的插值器，并实测它的误差
cosmoebl emulator --n-nodes 4 --z-max 3.5 --validate 8 --out emulator.npz
```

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

### 单对象 SED 数据处理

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

### 现状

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

---

## English

### What this package is for

High-energy γ-rays are attenuated on their way to us by pair production against
the extragalactic background light (EBL), with a survival probability of
`exp(−τ_γγ(E, z))`. `agnpy`, `gammapy` and the released tables of the
Franceschini, Finke and Domínguez models distribute τ as a **static table
precomputed under the fixed ΛCDM cosmology its model assumed**. `ebltable` can
also redo the line-of-sight integral for other ΛCDM parameters, but the EBL it
integrates was still built under the model's own cosmology.

That is a problem, because τ *depends* on cosmology. The comoving luminosity
density `j_ν(λ,z)` is inferred from observed fluxes through `L = 4πD_L²F`, the
comoving shell volume `ΔV_C` depends on the expansion history, and so does the
line-of-sight path element `dl/dz`. **Swap the cosmology and those tables
silently stop being self-consistent — with no error raised.**

This matters in practice: γ-ray attenuation is increasingly used to *measure*
H₀, while relying on opacity tables that already assumed one.

`cosmoebl` does not interpolate a table. It re-derives the whole chain under
the spatially flat expansion history you hand it:

```
j_ν(λ,z)  ──rescale──▶  j_ν^new  ──line-of-sight integral──▶  λI_λ(λ,z)
                                                                  │
                                                                  ▼
      τ_γγ(E, z_s)  ◀──triple integral──  n_EBL(ε, z)  ◀──convert──┘
```

### Design principles

1. **Cosmology is an argument, not a constant.** Physics modules depend only on
   a `Cosmology` protocol (`H(z)`, `D_C`, `D_L`, `dt/dz`, `ΔV_C`). PAge, ΛCDM,
   wCDM or any other spatially flat model implementing it plugs in without
   touching the EBL code.
2. **A lightweight core.** The luminosity-density → EBL → τ chain needs only
   `numpy` and `scipy`. `agnpy`, `emcee` and `matplotlib` are optional extras,
   so the engine can be installed, validated and cited on its own.
3. **Uncertainties are first class.** Luminosity-density errors propagate
   linearly into τ per redshift bin, rather than being applied as an
   after-the-fact fractional scaling.
4. **Exact and fast, with a measured gap.** Full integration and an emulator
   coexist; the emulator must report its own error bound against the exact
   calculation.
5. **Reproducible.** Every output records the git commit, config hash, input
   checksums and dependency versions that produced it.

### Single-source SED preparation

Install the current source with `pip install -e ".[prepare]"`, then run:

```bash
cosmoebl prepare-sed "path/to/Source_Name/raw_Sed.csv" --out results/sed_prepared
```

This writes `Source_Name_fit_data.csv`, `Source_Name_SED.png` and
`Source_Name_fit_data_SED_plot.png`. The source name defaults to the input folder;
override it with `--source-name`. Without `--out`, files go beside the input.
Existing outputs require `--overwrite`; `--no-plots` writes only the CSV.
The Python API is `cosmoebl.pipeline.prepare_sed(input_csv, output_directory=...)`.
No model fitting or redshift/EBL correction is performed.

The input frequency is in Hz and flux/error in νFν (erg cm⁻² s⁻¹).
At energies ≥100 MeV, retain the latest reference year at each exact frequency;
below that threshold use all years. Average detections with inverse-variance
weights, scatter and a 5% error floor. Keep the largest upper limit separately.
See [SED preparation](docs/sed-preparation.md) for field and plotting conventions.

### Status

Every layer is ported and validated: reference tables, cosmology, the EBL and
opacity chain with its uncertainty propagation and emulator, the one-zone
Syn+SSC forward model, four composable dataset likelihoods, priors, the
sampler with its convergence gate, and single-source and batch pipelines.
See [`docs/architecture.md`](docs/architecture.md).

**Validation.** Recomputing S21's EBL from their luminosity density, under the
cosmology they assumed, reproduces their published curve to 1-4%. Against the
legacy engine at identical settings τ and σ_τ agree to 1e-8, the SED forward
model to 3.5e-7 -- a residual entirely accounted for by the intentional
`Gyr_per_H0` correction propagating as `F ∝ D_L⁻²` -- and every likelihood's
χ² to 1e-7 or better. The Breit-Wheeler cross-section peaks at 0.256 σ_T at
ε ≈ 2 ε_th, matching the textbook value without reference to any
implementation.

**The convergence gate.** `parameter_table()` refuses a chain that has not
converged. Measured on the real data: under the research code's quick-test
settings (38 walkers, 2 burn-in + 4 production steps) all eight cosmological
parameters have posterior half-widths between 0.63 and 1.23 times the walker
initialisation scatter. Run to 800 + 4000 steps, the posterior half-width on H₀
is **2.7**, matching the Wang et al. reference value of 2.8.

**Performance**, per likelihood call at the settings the legacy code used by
default:

| | measured |
|---|---|
| legacy opacity engine (τ + σ_τ) | 53.66 s |
| ported exact chain | 1.36 s |
| emulator lookup | **112 µs** |
| agnpy Syn+SSC forward model (74 energies) | 197 ms |

With the opacity out of the way, a full SED likelihood call is about 200 ms
and 99% of it is agnpy -- of which 79% is astropy unit bookkeeping rather than
arithmetic. A `science` chain (179,200 calls) is therefore about **10 hours per
source per core**; `cosmoebl batch --workers N` fits sources in parallel
processes and scales close to linearly. The numbers are medians printed by
`tools/bench.py`; re-run it rather than editing them.

The original research code is preserved unmodified under [`legacy/`](legacy/)
as the reference implementation, and every ported layer is checked against it
as the regression baseline.

---

## Scientific context

The engine was developed for a joint analysis of PAge-parameterised background
cosmology, one-zone synchrotron + SSC emission of high-redshift *Fermi* BL Lac
objects, and the EBL model of Saldana-Lopez et al. (2021).

Key references:

| | |
|---|---|
| EBL model | Saldana-Lopez et al. 2021, MNRAS 507, 5144 |
| SSC radiative processes | Nigro et al. 2022, A&A 660, A18 (`agnpy`) |
| PAge parameterisation | Huang 2020, ApJL 892, L28 |
| Cosmological reference | Wang et al. 2024 (PAge Type-I quasar relation) |
| Sampler | Foreman-Mackey et al. 2013, PASP 125, 306 (`emcee`) |

## Attribution / 署名

`cosmoebl` is developed and maintained by the astronomy group at the **School
of Physics and Astronomy, China West Normal University (CWNU)**, Nanchong,
Sichuan, China.

本包由**西华师范大学物理与天文学院**天文课题组开发与维护。

Following the convention of the field — `agnpy`, `jetset`, `gammapy`,
`lenstronomy`, `sherpa` and `ebltable` are all named for what they do, not for
where they were written — the institution is carried by the GitHub
organisation ([`cwnu-astro`](https://github.com/cwnu-astro)), the package
metadata, `CITATION.cff` and the accompanying software paper, rather than by
the import name. Only survey and collaboration brands (`desi*`, `sdss*`,
`ctapipe`, `pyccl`) prefix the package itself.

The project and its repository are **CosmoEBL**; the distribution on PyPI,
the import and the command-line tool are `cosmoebl`, lowercase, as PEP 8 and
the whole scientific-Python ecosystem expect. Both refer to the same thing.

**Contact** — bug reports and feature requests belong in
[Issues](https://github.com/cwnu-astro/CosmoEBL/issues); for anything else,
<xiangyunchuan@cwnu.edu.cn>.

## License

BSD 3-Clause. See [LICENSE](LICENSE).

## Citing

The paper that introduces CosmoEBL is in preparation; the reference to use is in
the [documentation](https://cwnu-astro.github.io/CosmoEBL/#citation).
`CITATION.cff` describes the software itself (*Cite this repository* on GitHub).
Once the paper is published, cite it rather than this repository.

**Whatever you cite for cosmoebl, also cite what it stands on.** These are
not courtesies; each is a published request by the people whose work is inside
every number this package produces. Full entries are in `CITATION.cff` and
`NOTICE`.

| you used | cite |
|---|---|
| anything at all | Saldana-Lopez et al. 2021, MNRAS 507, 5144 — the EBL model whose tables ship in the package |
| the PAge background | Huang 2020, ApJL 892, L28 |
| `cosmoebl.sed` | Nigro et al. 2022, A&A 660, A18 (agnpy) |
| `cosmoebl.inference` | Foreman-Mackey et al. 2013, PASP 125, 306 (emcee) |
| the `sn` likelihood | Brout et al. 2022, ApJ 938, 110; Scolnic et al. 2022, ApJ 938, 113 |
| the `hz` likelihood | Moresco et al. 2020, ApJ 898, 82 |
| the `qso` likelihood | Lusso et al. 2020, A&A 642, A150 |
| the shipped priors | Wang et al. 2024, ApJ 962, 103 |

## Phase-1 legacy-compatible FL16Y fit

The repository now includes the verified raw H(z)/Pantheon+/quasar catalogues,
the exact 18-parameter legacy priors, the ported three-pass Nelder–Mead prefit
and walker initialisation, plus a golden-output compatibility command for
`FL16Y J0159.5+1046`:

```bash
pip install -e ".[all]"
cosmoebl legacy-fit --profile quick --processes 1 --out results/FL16Y_J0159_quick
```

Everything that run can be told — the 18 priors, the Nelder–Mead prefit, the
interactive initial-parameter window, the emcee shape, the integration grid,
and the output switches — lives in one file:

```bash
cosmoebl legacy-fit --config configs/legacy_fit.yaml
cosmoebl legacy-fit --print-config          # what every setting resolves to
```

Keys the file omits keep their defaults, and a misspelled key is an error
rather than a silent no-op.

Set `background: true` at the top level of the YAML to run detached, like
`nohup`. The command returns a PID and log path; the fit continues after the
terminal closes. Background mode always disables the manual parameter window,
even with `visualization.enabled: true` or `--visualize`. Output goes to
`legacy_fit_console.log` and the PID is saved in `legacy_fit.pid`, both under
`output.directory`. The default `background: false` keeps foreground execution.

Set the SED observations in `data.sed` alongside the other catalogues. Relative
input paths use `data.root`; an absolute path is also accepted. With `root: null`,
catalogues use the verified offline data bundled with the package, and a relative SED path uses the
working directory. `output.directory` selects the results directory, relative
to the working directory. `--sed` and `--out` remain optional overrides.
Older files with `source.sed` still work, but should not also define `data.sed`.

`--visualize` opens the SED initialisation window before MCMC, or set
`visualization.enabled: true` to make it the default for a file. Its YAML lists
select the parameters both displayed as sliders and optimized by the window's
Nelder–Mead button. Hidden parameters keep their YAML initial values. The window can reset, save, or save and start; saved values form
a complete reusable YAML inside the run directory. The window needs a display
and the run waits for it. The interactive example config enables it; set
`visualization.enabled: false` or use `--no-visualize` for an unattended run.

The exact S21 chain runs through `cosmoebl.ebl` by default, which pushes the
central photon field and the 15 S21 error responses through the integral
together instead of one at a time: 50.0 s to 1.00 s per call on the quick
grid, 226 s to 8.33 s on science, agreeing with the reference engine to
8×10⁻⁹ on both τ and σ_τ. `opacity.engine: legacy` restores the original
path for comparison.

See [`PHASE1_LEGACY_COMPAT.md`](PHASE1_LEGACY_COMPAT.md) for the complete
output manifest, the configuration reference and the native
`configs/legacy_joint.yaml` 18-dimensional fit path.

[`docs/manual.zh.md`](docs/manual.zh.md) is the tutorial version of the same
ground, in Chinese: install, first run, what every setting and every one of the
eighteen parameters means, and how to spend the time where it counts.
`docs/CosmoEBL 使用说明书.docx` is the same document in Word.
