# Phase 1 — FL16Y legacy-compatible joint fit

本阶段把 `PAge_SED_EBL_visualization_on.py` 的第一批关键运行能力接入 CosmoEBL：

- 六个 H(z) / Pantheon+ / QSO 原始数据文件随软件包发布（`src/cosmoebl/data/catalogues.zip`），并与 `data/raw.sha256` 全部校验一致；
- `src/cosmoebl/data/defaults/priors_legacy.yaml` 保存 18 个参数的 prior 与初值，与原脚本一致，只有三个上限在 2026-12-26 放宽：`s` 4→5、`delta_D` 70→80、`log10_R` 19→20；
- `cosmoebl.legacy_compat.parameters` 原生实现 legacy gamma 顺序约束、`repair_joint_theta` 和 walker 初始化；
- `cosmoebl.legacy_compat.prefit` 原生实现三轮、单位立方参数化的 SED-only Nelder–Mead prefit；
- `configs/legacy_joint.yaml` 把 8 个 PAge/SN/QSO 参数 + 9 个 SSC 参数 + `delta_comp` 固定为原脚本的 18 维顺序；
- `legacy_quick` / `legacy_science` sampling profile 增加 legacy 的 thinning (`2` / `5`)；
- `cosmoebl fit --config configs/legacy_joint.yaml ...` 会在原生 CosmoEBL likelihood 上使用已移植的 prefit + walker 初始化；
- `cosmoebl legacy-fit` 使用 reference driver 生成与 `PAge_SED_EBL_visualization_on.py` 相同命名、相同列结构、相同绘图流程的 CSV/PNG/PDF/TXT 输出。这一条是 Phase 1 的 golden-output regression 路径。
- `cosmoebl legacy-fit --config` 把 18 个参数、初始化优化次数、emcee 参数和积分设置统一到一个 YAML 文件（见第 3 节）；exact S21 引擎默认换成包内实现，结果不变、快 27–50 倍（见第 4 节）。

## 1. 推荐安装

代码要求 Python >= 3.11。Ubuntu 20.04 不需要为了本项目升级系统，使用 Conda 即可：

```bash
cd CosmoEBL
conda create -n cosmoebl python=3.11 -y
conda activate cosmoebl
pip install -e ".[all]"
```

检查：

```bash
cosmoebl info
```

## 2. 运行 FL16Y quick regression

最直接的 Phase-1 验证命令：

```bash
cosmoebl legacy-fit \
  --profile quick \
  --processes 1 \
  --out results/FL16Y_J0159_quick
```

默认使用：

```text
examples/FL16Y_J0159/FL16Y J0159.5+1046_fit_data.csv
z = 1.6772
seed = 42
38 walkers
2 burn-in steps
4 production steps
thin = 2
3 Nelder-Mead prefit passes
exact S21 quick integration: dz=0.08, n_mu=12, n_integration=140
```

也可指定自己的同一源 SED 文件：

```bash
cosmoebl legacy-fit \
  --sed "/path/to/FL16Y J0159.5+1046_fit_data.csv" \
  --profile quick \
  --out results/FL16Y_J0159_quick
```

运行日志会保存为：

```text
results/FL16Y_J0159_quick/legacy_fit_console.log
```

## 3. 参数配置文件（`--config`）

要拟合的 18 个参数及其范围、参数初始化的优化次数、emcee 的运行参数，以及
积分精度、误差传播方式、输出开关，全部集中在一个 YAML 文件里，由
`cosmoebl legacy-fit --config` 加载：

```bash
cosmoebl legacy-fit --config configs/legacy_fit.yaml --out results/my_run
```

`configs/legacy_fit.yaml` 是交互示例，列出了各项设置，其中几项与默认值不同：打开调参窗口、
跳过自动预拟合（`prefit.runs: 0`）、不写附加文件。完整的默认值用
`cosmoebl legacy-fit --print-config` 查看，不带 `--config` 运行就采用这组默认值。
**没有写的键一律采用默认值**，所以真正要改什么就只留什么。例如只想放宽 H0
的先验、把 Nelder–Mead 只跑一轮：

```yaml
sampler:
  processes: 32          # 初始化和 MCMC 共用这些进程

prefit:
  runs: 1

parameters:
  H0: {prior: [55.0, 85.0]}
```

其余 17 个参数、其余所有设置都保持默认，不必写进来。

**看到底生效了什么**——把每一项（包括没写的那些）的最终取值打出来：

```bash
cosmoebl legacy-fit --config configs/legacy_fit.yaml --print-config
```

它的输出本身就是一份合法的 YAML，可以直接存下来当作下一次的起点。真正开跑时，
这份完整配置也会写进输出目录的 `legacy_fit_config.yaml`，和结果放在一起。

配置文件里能改的东西：

| 段 | 内容 |
|---|---|
| `source` | 源名、红移、源类别 |
| `data` | 观测数据根目录 `root`、SED CSV 路径 `sed`、五个观测星表文件名 |
| `sampler` | walkers、burn_in、steps、thin、随机种子、进程数 |
| `prefit` | 是否做 Nelder–Mead 预拟合、轮数、maxiter/maxfev、adaptive、xatol/fatol、初值不可用时随机重抽的次数 |
| `visualization` | 是否打开交互式初始参数窗口、显示并参加窗口内 Nelder–Mead 的参数，以及初始参数保存文件名 |
| `opacity` | 积分精度档及其三个网格参数、tau 截断能量、tau 缩放、缓存大小、S21 误差传播的开关与方式 |
| `sed` | 是否启用同步自吸收 |
| `parameters` | 18 个参数各自的 `init` / `prior` / `scatter`，三者都可单独给 |
| `output` | 输出目录 `directory`、corner 图、SED 图、后验带、各类采样点数 |

当前交互示例可直接运行：

```bash
.venv/bin/cosmoebl legacy-fit --config configs/legacy_fit.yaml
```

`visualization.enabled: true` 打开交互窗口；`output.directory` 设置输出目录，
相对路径以启动命令所在目录为起点。`data.sed` 和其他数据文件的相对路径以
`data.root` 为起点，也支持绝对路径；`data.sed: null` 使用自带示例。
省略 `data.root` 或设为 `null` 时，星表使用安装包内置版本，自动校验并准备到用户缓存目录；SED 相对路径以启动目录为起点。
日常只需填写 `data.sed`；注释中的星表选项可用绝对路径覆盖单份数据，也可用 `root` 替换整套数据。
命令行 `--visualize` / `--no-visualize`、`--out`、`--sed` 可临时覆盖 YAML。
旧的 `source.sed` 仍兼容，但不能与 `data.sed` 同时填写；保存的配置统一使用 `data.sed`。

### 3.1 可视化调节初始参数

可视化窗口位于自动 prefit 之后、MCMC 之前。下面的配置会只显示三个滑块，
这三个参数都会被窗口内的 Nelder–Mead 按钮优化：

```yaml
visualization:
  enabled: true
  parameters: [log10_k, s, delta_comp]
  save_file: visual_initial_parameters.yaml
```

`visualization.parameters` 还可加入 `t0、H0、q0、MB、delta、beta、gamma、alpha`。
只要选中其中一个，窗口内优化就使用 H(z)、SNe、QSO 与 SED 的联合似然；
曲线随当前宇宙学参数更新，四行统计量对应联合 ln L、残差 χ²、约化 χ² 和 BIC，
自由参数数目为当前显示的参数数目。只选择 SSC 与 `delta_comp` 时仍使用 SED 似然。
未列出的参数在窗口内保持 YAML 初值，保存并启动后沿用原有联合 MCMC 采样规则。

窗口提供四个操作按钮：

- **Do Nelder-Mead fit**：优化当前显示的参数；

- **Reset initial values**：把滑块恢复到窗口打开时的值；
- **Save initial parameters**：保存当前值但不关闭窗口；
- **Save and start run**：保存当前值、关闭窗口并开始 MCMC。

保存文件位于 `--out` 指定的目录中，是一份完整 YAML，可以直接在下一次运行中使用：

```bash
cosmoebl legacy-fit \
  --config results/my_run/visual_initial_parameters.yaml \
  --out results/my_rerun
```

只有 `parameters` 一个列表：显示哪些参数，就优化哪些参数；未显示的参数保持 YAML 初值。
旧文件中的 `nelder_mead_parameters` 会被忽略，重新保存后不再包含该字段。此选择不改变后续联合 MCMC 的自由参数。

不改配置文件也能开窗口——`--visualize` 只对这一次运行生效，`--no-visualize`
反过来关掉它：

```bash
cosmoebl legacy-fit --config configs/legacy_fit.yaml --visualize --out results/my_run
```

仓库里的 `configs/legacy_fit.yaml` 是 `enabled: true`，**运行会停下来等窗口关闭**，
批处理和无桌面环境请加 `--no-visualize`。窗口需要显示器：控制台日志里的
`Matplotlib backend:` 一行会写出实际选中的后端，如果那里是 `Agg`，说明窗口没能
显示，运行会带着 prefit 的原值继续下去。

几条约定：

- **命令行参数优先于配置文件**：`--profile`、`--sed`、`--nm-runs`、`--seed`、
  `--processes`、`--visualize` 写了就以命令行为准。`--profile science` 会换上该档的采样规模和
  积分网格，但**只覆盖配置文件没有写死的那些键**。
- **拼错的键会直接报错**，不会被静默忽略——否则改了半天不生效却看不出来。
- **布尔值必须是真的布尔值**：`enabled: false` 是关，`enabled: "false"` 会报错。带引号的是
  字符串，而非空字符串一律为真——照字面读会变成"打开"，正好和写的相反。数字倒是可以带引号
  （`"64"` 只能是 64），因为它要么解析成功要么失败，不会静默给出相反的值。
- **整数不接受小数**：`walkers: 64.7` 报错，不静默截断成 64。
- **`--print-config` 的输出能原样读回去**：浮点用能精确往返的写法输出（所以会看到
  `1.0e-10` 而不是 `1e-10`——后者按 YAML 1.1 是字符串），`profile` 也在里面，
  存下来重跑得到的是同一次运行。`tests/test_legacy_config_reaches_driver.py` 对两个档位
  各断言一遍 `environment()` 与 `overrides()` 完全相等。
- **SSC 那 9 个参数的 `scatter` 在模板里是缺省的**，因为它跟着 prior 宽度走
  （`1e-4 × 范围`，与原脚本同一条规则）。写死它就固定了，改宽 prior 时 walker 仍挤在
  旧的小球里。要固定就显式写一个。
- **`parameters` 里三个字段可以只给一个**。只给 `prior` 时，SSC 那 9 个参数的
  `scatter` 会按新范围重新推导（沿用原脚本 `1e-4 × 范围` 的规则），不会出现范围
  放宽了而 walker 仍挤在旧的小球里的情况。
- **不加 `--config` 时不写任何覆盖文件**，driver 用它自己的常量。要与原脚本或下文
  2026-12-26 之前的数字逐项对照，请在配置里把上面三个先验上限写回原值。

`priors_legacy.yaml` 里的 18 个先验值与 driver 源码中的常量由
`tests/test_legacy_config.py` 逐值比对，改了一处而没改另一处会让测试失败。

## 4. 速度：exact S21 引擎（默认已换，结果不变）

原脚本把 S21 的 15 条误差响应**逐条**当作独立的视线积分重算一遍，所以带误差传播的
一次 τ 计算约等于中心曲线的 16 倍——而误差传播正在 likelihood 的热路径上，一次
拟合几乎全部时间花在这里。CosmoEBL 包里的实现把中心场和 15 条响应**堆成一个数组
一次积完**，只有中心曲线的 1.35 倍。

同一组 PAge 参数、同一套积分网格、同样 40 个能量点，实测（本机单核）：

| 网格 | | 原脚本 | 包内实现 | 倍数 |
|---|---|---|---|---|
| quick | 中心 τ | 3.16 s | 0.74 s | 4.3× |
| quick | **τ + 精确误差传播** | **50.0 s** | **1.00 s** | **50×** |
| science | 中心 τ | 13.2 s | 5.14 s | 2.6× |
| science | **τ + 精确误差传播** | **226 s** | **8.33 s** | **27×** |

**两者数值一致**：τ 和 σ_τ 的最大相对偏差都是 **8×10⁻⁹**，是双精度积分换个累加顺序
的量级，不是模型差异。`tests/test_legacy_opacity_engine.py` 直接拿两条实现对跑做断言。
所以这不是"用近似换速度"，是同一套方程算得更省。

**整条拟合链也对过了**：同一份配置（38 walkers、1 burn + 1 production、seed 42、
不做 prefit、粗网格）只把 `engine` 换掉各跑一遍——

| | packaged | legacy |
|---|---|---|
| 38 个 walker 初始化 | 20 s | 687 s |
| burn-in 1 步 | 20 s | 720 s |
| production 1 步 | 20 s | 675 s |
| 全程墙钟（含出图） | **97 s** | **2151 s** |

产出逐个文件比对：

| 输出 | 最大相对偏差 |
|---|---|
| 初始联合 log posterior | 1.9×10⁻¹¹ |
| `chain.csv`（38×19） | 2.4×10⁻¹¹ |
| `parameter_summary.csv` / `corner_parameters.csv` | 完全相同 |
| χ² 贡献、各类拟合统计量 | ~2×10⁻¹¹ |
| MAP 的 τ / 透过率曲线 | 7.2×10⁻⁸ |

**那条 quick 命令现在多久**——原封不动的

```bash
cosmoebl legacy-fit --profile quick --nm-runs 1 --processes 1 --out results/FL16Y_J0159_quick
```

在本机单核跑完是 **9 分 20 秒**（默认 quick 网格、默认 packaged 引擎、19 个产出文件齐全）：

| 阶段 | 本次 | 原脚本（另一台机器，仅供对照） |
|---|---|---|
| Nelder–Mead prefit ×1 | 约 3 min | — |
| 38 个 walker 初始化 | 45.5 s | — |
| burn-in 2 步 | 1 min 31 s | 42 min 41 s |
| production 4 步 | 2 min 56 s | 41 min 41 s |
| 全程 | **9 min 20 s** | 3–4 h |

⚠️ 右列是另一台机器上的数字，不能当成干净的加速比——**干净的同机对照是上面
那张表：97 s 对 2151 s**。放在这里只是说明「一个源要跑三四个小时」这件事本身已经不成立了。

默认已经是包内实现。要用原脚本那条路核对：

```yaml
opacity:
  engine: legacy      # packaged（默认）| legacy
```

上表两列都是 `--processes 1` 跑的。walker 初始化
和 MCMC 共用一个进程池，emcee 的 stretch move 每步把 walkers 分两半更新，所以并行度
上限是 walkers 的一半——38 walkers 最多用 19 个进程，64 walkers 最多 32 个。机器核多
的话，把 `sampler.walkers` 提上去才能再吃满（配置文件里现在可以改）。

## 5. Phase-1 golden outputs

成功的 quick run 会检查以下全部输出是否存在：

```text
FL16Y J0159.5+1046_joint_quick_results.txt
FL16Y J0159.5+1046_joint_quick_chain.csv
FL16Y J0159.5+1046_joint_quick_fit_parameter_summary.csv
FL16Y J0159.5+1046_joint_quick_chi2_contributions.csv
FL16Y J0159.5+1046_joint_quick_joint_fit_statistics.csv
FL16Y J0159.5+1046_joint_quick_sed_fit_statistics.csv
FL16Y J0159.5+1046_joint_quick_fit_statistics_all.csv
FL16Y J0159.5+1046_joint_map_tau_transmission_quick.csv
FL16Y J0159.5+1046_joint_sed_ebl_plot_quick.png
FL16Y J0159.5+1046_joint_sed_ebl_plot_quick.pdf
FL16Y J0159.5+1046_joint_quick_corner.png
FL16Y J0159.5+1046_joint_quick_corner.pdf
FL16Y J0159.5+1046_joint_quick_corner_parameters.csv
FL16Y J0159.5+1046_joint_quick_sed_corner.png
FL16Y J0159.5+1046_joint_quick_sed_corner.pdf
FL16Y J0159.5+1046_joint_quick_01_Hz_fit.png
FL16Y J0159.5+1046_joint_quick_02_SN_mu_fit.png
FL16Y J0159.5+1046_joint_quick_03_quasar_logFX_pred_vs_obs.png
FL16Y J0159.5+1046_joint_quick_04_quasar_luminosity_relation_3d_1sigma_2sigma.png
```

`quick` 只用于验证完整流程，4 个 production steps 没有统计学收敛意义。

要做**逐位**的回归对比（例如核对某次移植有没有改变数字），两边都要用
`opacity: {engine: legacy}`：两个引擎的 τ 差 8×10⁻⁹，MCMC 是混沌的，这点差别几步之后
就会把 chain 岔开——不是谁算错了，是链本身对初值敏感。`results.txt` 里现在会写
`EXACT_EBL_ENGINE = ...`，所以事后能查出某份结果是哪条路跑的。

## 6. 原生 CosmoEBL 18 参数路径

如果要验证“移植后的 prefit / walker”而不是冻结的输出 reference driver：

```bash
cosmoebl fit \
  --config configs/legacy_joint.yaml \
  --source "FL16Y J0159.5+1046" \
  --redshift 1.6772 \
  --sed "examples/FL16Y_J0159/FL16Y J0159.5+1046_fit_data.csv" \
  --profile legacy_quick \
  --seed 42 \
  --out results/native_legacy_quick
```

这条路径已经使用：

```text
legacy 18-dimensional prior order
→ repair_joint_theta
→ 3-pass SED-only Nelder-Mead
→ finite-posterior legacy walker initialization
→ native JointLikelihood
→ native exact S21 opacity
→ emcee
```

目前它仍使用 CosmoEBL 的现代 `.npz/.json` 输出；Phase 1 中要求与老脚本逐项一致的文件表面由 `legacy-fit` 提供。后续阶段可逐个把 plotting/reporting writer 替换成原生模块，同时以 `legacy-fit` 为 golden reference。

## 7. Science run

在 quick 完整通过后才建议：

```bash
cosmoebl legacy-fit \
  --profile science \
  --processes 32 \
  --out results/FL16Y_J0159_science
```

这会使用 64 walkers、800 burn-in、2000 production、thin=5，以及 science exact-S21 integration，
计算量远高于 quick。64 walkers 的并行度上限就是 32 个进程（见第 4 节），要再往上就得在配置
文件里提高 `sampler.walkers`。

**大概要跑多久**：FL16Y 真正参与光深计算的是 17 个能量点（≥ 1 GeV）。单次调用的成本是
本机单核实测的（packaged 走完整拟合链量出来：38 walkers 的初始化 229 s、burn-in 一步
251 s、production 一步 231 s，三者一致；legacy 直接量 `compute_tau_with_s21_uncertainty_
for_page` 一次），再乘调用次数——**总时长是推算不是跑完全程测的**，也没算 Nelder–Mead
prefit（τ 缓存全命中，约几十分钟）和最后 25,600 个后验样本的派生量与出图：

| 引擎 | 单次调用 | 64×(800+2000)=179,200 次，单核 | 32 进程 |
|---|---|---|---|
| packaged | 6.3 s | **13.1 天** | **约 9.8 h** |
| legacy | 196 s | 406 天 | 305 h（12.7 天） |

也就是 science 档以前基本跑不完，现在是一个通宵的事。

**再往下往哪使劲，两档不一样**（都是本机单核实测的完整似然调用，对照同口径的
τ+σ_τ 成本）：

| 档 | 一次完整似然 | 其中 τ+σ_τ | 光深占比 |
|---|---|---|---|
| quick 网格 | 1.16–1.20 s | 0.91 s | **约 77%** |
| science 网格 | 6.08–6.61 s | 6.54 s | **约 100%**（agnpy 已淹没在测量噪声里）|

所以 agnpy 的正向模型（约 200 ms/次，其中 79% 花在 astropy 的单位分发上）**只在 quick
档还值得动**——那是验证流程用的档，省下来意义不大。真正在跑的 science 档里，时间几乎
全在光深积分本身，下一步要提速只能从那里想办法。

## 8. 关于 reference driver

`src/cosmoebl/legacy_compat/reference/` 保存可运行的 reference driver。数值代码来自
`PAge_SED_EBL_visualization_on.py` 和 `s21_page_tau_exact_core.py`。**未改动任何物理或数值公式**，
改的只有这几处：

- 移除未使用的 `sherpa.data.Data1D` import，使 `pip install -e ".[all]"` 即可满足运行依赖；
- `AUTO_NM_N_RUNS` 允许取 0（跳过 prefit）；
- walker 初始化支持进程池并汇报进度，且把已算好的初始 log posterior 直接交给 emcee，不再重算一遍；
  候选点仍在父进程按序生成、按序消费，所以给定 seed 的候选序列（含被拒绝的）与串行版逐个相同；
- 两处 `_apply_cosmoebl_overrides()` 调用，把 YAML 配置写进模块常量；不设
  `COSMOEBL_LEGACY_OVERRIDES` 时不改动任何值；
- `EXACT_EBL_ENGINE` 分派（第 4 节），`legacy` 分支就是原来的调用；
- 交互窗口的滑块与拟合坐标改由配置决定（第 3.1 节），并加了 reset / save /
  save-and-start 三个按钮，并移除单独的 **Close window** 按钮。
  **Do Nelder-Mead fit** 在选中宇宙学/QSO 参数时调用原有联合似然，否则沿用 SED 目标；
  **窗口外那次自动 prefit 与这里的选择解耦，始终拟合全部十个
  SSC/completeness 坐标**，与原脚本一致。

`s21_page_tau_exact_core.py` 逐字节未改。原始未修改文件仍保存在 `legacy/`，
因此 reference 和后续原生移植可以持续做回归比较。

交互窗口那 190 行改动加进来时做过一次对照：同一台机器、同一条命令
（`--config configs/legacy_fit.yaml --nm-runs 1`，quick 档、seed 42），分别用改动前后的
driver 各跑一遍，chain、两份 parameter summary、chi² 分解、三份 fit statistics、
map τ transmission —— **10 个数值产物逐字节相同**；`results.txt` 只差里面写的输出目录路径。

**以后再收到新版脚本怎么办**：上面这些改动全部写在 `tools/patch_reference_driver.py` 里，
不只存在于 git 历史。把新脚本放进 `reference/`，然后

```bash
.venv/Scripts/python.exe tools/patch_reference_driver.py   src/cosmoebl/legacy_compat/reference/PAge_SED_EBL_visualization_on.py
```

每个锚点必须精确匹配预期次数，新脚本挪动了哪一处会立刻报错并指出是哪一处，而不是打歪。
重复运行是空操作。`--check` 只检查不改。`tests/test_legacy_reference_patches.py` 断言
仓库里那份就是这个脚本产出的（把每处改动反向剥掉再重新应用，必须逐字节还原），
以及 `s21_page_tau_exact_core.py` 与 `legacy/` 完全一致。
