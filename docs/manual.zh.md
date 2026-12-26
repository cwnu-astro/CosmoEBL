# CosmoEBL 使用说明书

本手册面向使用者，按"装好 → 跑通 → 会改参数 → 跑出可用结果"的顺序组织。
第四章解释 18 个参数各自的含义，第七章是省时间的实用技巧。

文中所有数字、文件名、参数区间都取自代码本身，不是另抄一份。用
`tools/build_manual.py` 重新生成本文档时会重新读一遍。

---

## 一、这个软件做什么

河外背景光（EBL）会吸收 TeV 伽马光子，吸收强度用光深 τ 描述。现有的公开工具
（agnpy、gammapy、ebltable）提供的都是**在某个固定 ΛCDM 宇宙学下预先算好的 τ 查表**：
一旦你要检验的正是宇宙学本身，那张表就和你的模型不自洽了，而且这种不自洽不会报错。

CosmoEBL 在**给定的膨胀历史下重新积分**得到 EBL 与 γγ 光深，因此宇宙学参数可以和
其他参数一起被拟合。

`cosmoebl legacy-fit` 是本手册的主角：它把五类观测放进**一个 18 参数的联合 MCMC**——

| 数据 | 约束的是 |
|---|---|
| 宇宙学钟（H(z) 32 点） | 膨胀历史 |
| Pantheon+ 超新星 | 膨胀历史 + 光度标定 |
| Lusso 2020 类星体 | 膨胀历史（延伸到高红移） |
| blazar 的 SSC 能谱 | 发射区物理 |
| 高能段的 EBL 吸收 | EBL 完备性 |

一条命令产出 19 个文件：链、参数表、各类统计量、corner 图、能谱图。

---

## 二、跑通第一次

### 2.1 安装

```bash
git clone https://github.com/cwnu-astro/CosmoEBL.git
cd CosmoEBL
python -m venv .venv
.venv/bin/pip install -e ".[all]"      # Windows: .venv\Scripts\pip
```

需要 Python ≥ 3.11。`[all]` 装上 agnpy、emcee、astropy、pandas、matplotlib——
`legacy-fit` 这五个都要。

### 2.2 准备观测星表

软件安装包已包含默认 H(z)、超新星、协方差及类星体数据；首次使用时自动校验并解压到用户缓存目录，无需下载或手动配置 `root`。

日常只需在 `data.sed` 中指定目标的 SED 文件。配置中保留了注释形式的
`root、hz、systematics、sn、sn_covariance、quasar` 及功能说明。
单独更新某份数据时，取消对应行的注释并填入新文件的绝对路径；其余数据仍用内置版本。
若整套替换，可设置 `root` 和各个文件名。超新星数据与协方差矩阵须配套。

默认缓存位于 `~/.cache/cosmoebl/catalogues/` 下的版本目录；可通过 `XDG_CACHE_HOME`
改变缓存位置。软件不向安装目录写数据。保存的运行配置会记录实际使用的路径。

### 2.3 第一次运行

```bash
cosmoebl legacy-fit --profile quick --nm-runs 1 --out results/first
```

本机单核实测 **9 分 20 秒**跑完，19 个产出文件齐全。

> **quick 只用来验证管线，没有统计意义**——它只跑 4 个 production step。
> 真正的结果要用 `--profile science`（第六章）。

### 2.4 输出目录里有什么

| 类别 | 文件 | 用途 |
|---|---|---|
| 总览 | `*_results.txt` | 这次运行的完整记录：配置、初值、后验摘要、每个产物的路径 |
| 链 | `*_chain.csv` | 展平后的后验样本，18 列参数 + log posterior |
| 参数 | `*_fit_parameter_summary.csv` | 每个参数的中位数与置信区间 |
| 统计量 | `*_chi2_contributions.csv`、`*_joint_fit_statistics.csv`、`*_sed_fit_statistics.csv`、`*_fit_statistics_all.csv` | 各数据集的 χ² 分解与拟合优度 |
| 光深 | `*_joint_map_tau_transmission_*.csv` | MAP 参数下的 τ(E) 与透过率 |
| 图 | `*_corner.png/pdf`、`*_sed_corner.png/pdf`、`*_sed_ebl_plot_*.png/pdf`、`*_01_Hz_fit.png`、`*_02_SN_mu_fit.png`、`*_03_quasar_*.png`、`*_04_quasar_*.png` | 后验相关性、能谱、各数据集拟合 |
| 本次配置 | `legacy_fit_config.yaml`、`legacy_fit_overrides.json` | 用 `--config` 跑时才写；前者可直接再当 `--config` 用 |
| 日志 | `legacy_fit_console.log` | 完整控制台输出 |

`configs/legacy_fit.yaml` 已设置 `output.supplementary_files: false`，关闭以下八类附加文件：
光深/透过率 CSV、χ² 分解 CSV、角图参数清单 CSV、SED 与联合独立统计 CSV，以及联合角图、
SED 角图和 SED 拟合图的 PNG。对应 PDF、四张关系图 PNG、采样链、参数摘要、
综合统计表和结果文本仍保留，联合与 SED 统计量可在 `*_fit_statistics_all.csv` 中查看。
关闭的只是文件写出，相关计算和汇总表内容不变。
设为 `true` 可恢复完整输出；旧配置省略此项时也保持完整输出。
已经存在的文件不会自动删除。

**先看 `*_results.txt` 的开头**：这次到底用了什么 profile、什么引擎、什么初值，
都写在那里。事后想确认某份结果是怎么来的，看它。

---

## 三、参数设置：一个 YAML 说清一次运行

### 3.1 三条规则

1. **没写的键取默认值。** 配置文件可以只写你要改的那几行，其余全部走默认。
2. **拼错的键直接报错**，不会被静默忽略——否则改了半天不生效却看不出来。
3. **命令行优先于配置文件。** `--profile`、`--sed`、`--nm-runs`、`--seed`、
   `--processes`、`--visualize`、`--out` 写了就以命令行为准。例外：`background: true` 始终关闭交互窗口。

用法：

```bash
cosmoebl legacy-fit --config configs/legacy_fit.yaml
```

`configs/legacy_fit.yaml` 是当前交互示例配置：`visualization.enabled` 控制窗口，
`output.directory` 设置输出目录（相对启动目录），`data.sed` 设置 SED CSV。
SED 与其他星表的相对路径均以 `data.root` 为起点，也可以填写绝对路径。
`data.sed: null` 使用自带示例。若 `data.root: null`，星表使用随包数据，
SED 相对路径以启动目录为起点。旧的 `source.sed` 仍兼容，但不能与 `data.sed` 同时填写。

配置开头的 `model: PAge` 可改为 `model: LCDM`（也接受 `ΛCDM`）。
示例的 `cosmology.PAge` 保存 `t0`、`H0`、`q0`，`cosmology.LCDM` 保存
`H0`、`Om0`，分别设置初值 `init`、均匀先验 `prior` 和初始化散布 `scatter`。
平直 ΛCDM 不含辐射，暗能量密度占比为 `1 - Om0`。其默认值来自提供的
`S2-ΛCDM+SED+EBL.py`：`H0=70`、`Om0=0.3`，先验分别为 `[50,90]`、`[0.1,0.9]`。

示例窗口列表中的 `cosmology` 会自动展开为选中模型的宇宙学参数，
因此切换示例只需修改 `model` 一行。PAge 联合采样为 18 维，ΛCDM 为 17 维；
输出链和角图只含当前模型的参数。两个模型均支持 `packaged` / `legacy`
光深引擎，以及两种 S21 误差传播模式。

`--print-config` 和窗口保存会输出当前模型的完整配置，将有效参数展开到
`parameters`，不会保存另一模型的参数。旧配置省略 `model` 时仍使用 PAge；
也可直接在 `parameters` 配置当前模型的宇宙学参数，但不能与 `cosmology`
重复定义同一个参数。

### 3.2 配置段落

| 段 | 管什么 |
|---|---|
| `model` | `PAge`（默认）或 `LCDM` / `ΛCDM` |
| `cosmology` | 可选的 `PAge` 和 `LCDM` 参数块，只使用选中模型 |
| `profile` | `quick` 还是 `science`。它决定采样规模和积分网格，也决定输出文件名 |
| `background` | 后台运行开关，默认 false；true 强制关闭交互窗口，启动后返回 PID 与日志位置 |
| `source` | 源名、红移、类型 |
| `data` | 数据根目录、SED CSV 路径 `sed`、五个星表文件名 |
| `sampler` | walkers、burn_in、steps、thin、随机种子、进程数 |
| `prefit` | 自动 Nelder–Mead 预拟合：开关、轮数、迭代上限、收敛容差 |
| `visualization` | 交互窗口：开关、显示并参加窗口内拟合的参数、存盘文件名 |
| `opacity` | 光深积分精度与三个网格参数、引擎、τ 截断能量、误差传播方式 |
| `sed` | 是否启用同步自吸收 |
| `parameters` | 共用参数或当前模型参数的 `init` / `prior` / `scatter` |
| `output` | 输出目录 `directory`、出哪些图、后验带样本数、各类采样点数 |

### 3.3 从默认配置改起

最省事的做法是先把**解析后的完整配置**存下来当模板：

```bash
cosmoebl legacy-fit --print-config > my.yaml
```

它打印每一个设置的实际取值——**包括你的文件从没提过的那些**，所以能一眼看出
"我以为改了但其实没生效"。改完之后再 `--config my.yaml` 跑。

三条容易踩的写法：

- **布尔值必须是真布尔值。** `enabled: false` 是关，`enabled: "false"` 会报错——
  带引号的是字符串，而非空字符串一律为真，照字面读会变成"打开"，正好相反。
  数字倒是可以带引号（`"64"` 只能是 64）。
- **整数不接受小数。** `walkers: 64.7` 报错，不会静默截断成 64。
- **Windows 路径用单引号或正斜杠。** `'D:\runs\data'` 或 `D:/runs/data`；
  双引号里的反斜杠是 YAML 转义符。

---

## 四、18 个参数的含义

三组，加一个 EBL 参数。

### 4.1 宇宙学：PAge 参数化（3 个）

PAge（Parameterisation based on cosmic Age，Huang 2020）用三个数刻画整段膨胀历史，
不预设暗能量模型：

- **t0** —— 宇宙年龄，单位 Gyr。
- **H0** —— 哈勃常数，km s⁻¹ Mpc⁻¹。
- **q0** —— 当前减速参数，负值代表加速膨胀。

由它们导出 `p_age = H0·t0`、`η = 1 − (3/2)·p_age²·(1+q0)`，进而给出 a(x) 与 H(x)。
γγ 光深的视线积分正是在这条 H(z) 上做的——**这就是"宇宙学自洽"的含义**。

### 4.2 数据集讨厌参数（5 个）

它们本身不是研究目标，但必须一起拟合，否则约束会被低估：

- **MB** —— Ia 型超新星的绝对星等，Pantheon+ 的光度标定。它与 H0 强简并。
- **delta** —— 类星体 L_X–L_UV 关系的内禀弥散。
- **beta** —— 该关系的截距。
- **gamma** —— 该关系的斜率。
- **alpha** —— 类星体的红移演化系数。

### 4.3 blazar 的 SSC 发射区（9 个）

电子能谱取**折断处以下是幂律、以上是对数抛物线**的形式：

```text
n(γ) = k (γ/γ_0)^(−s)                        γ ≤ γ_0
n(γ) = k (γ/γ_0)^(−[s + r·log10(γ/γ_0)])     γ > γ_0
```

在 γ_min 与 γ_max 之间非零。对应的九个参数：

- **log10_k** —— 电子能谱归一化（取以 10 为底的对数）。
- **s** —— 低能段谱指数。
- **r** —— 高能段曲率；`r > 0` 表示谱在高能端逐渐变陡。
- **log10_gamma_0** —— 折断洛伦兹因子。
- **log10_gamma_min** / **log10_gamma_max** —— 电子分布的上下界。
- **delta_D** —— 多普勒因子，喷流指向带来的整体增亮与蓝移。
- **log10_B** —— 磁场强度，单位 G。
- **log10_R** —— 发射区半径，单位 cm。

九个里有七个取对数，因为它们的合理范围跨好几个量级。

### 4.4 EBL 完备性（1 个）

- **delta_comp** —— S21 星系计数完备性的残差幅度。

实际作用的是 `A_comp = 1 + delta_comp`：由于 j_ν → EBL → τ 整条链是线性的，
它就是 τ 的一个**乘性因子**。先验取 [−0.9, 0.9]，对应 A_comp ∈ [0.1, 1.9]；
下界卡在 −1 以上是为了保证 A_comp > 0。

### 4.5 参数总表

顺序就是链和 corner 图里的顺序：1–3 宇宙学，4–8 讨厌参数，9–17 SSC，18 EBL。

<!-- 参数表:开始 -->
| # | 参数 | 含义 | 单位 | 先验区间 | 默认初值 |
|---|---|---|---|---|---|
| 1 | `t0` | 宇宙年龄 | Gyr | [11.5, 15.5] | 13.72 |
| 2 | `H0` | 哈勃常数 | km s^-1 Mpc^-1 | [50, 90] | 69.1 |
| 3 | `q0` | 当前减速参数 | — | [-1.2, 0.5] | -0.471 |
| 4 | `MB` | 超新星绝对星等 | — | [-20.2, -18.6] | -19.377 |
| 5 | `delta` | 类星体关系内禀弥散 | — | [0.01, 0.5] | 0.2248 |
| 6 | `beta` | 类星体关系截距 | — | [4, 15] | 7.68 |
| 7 | `gamma` | 类星体关系斜率 | — | [0.4, 0.8] | 0.579 |
| 8 | `alpha` | 类星体红移演化系数 | — | [-1, 3] | 0.672 |
| 9 | `log10_k` | 电子能谱归一化 | — | [-14, 4] | -5.885 |
| 10 | `s` | 低能段谱指数 | — | [1, 4] | 2.558 |
| 11 | `r` | 高能段曲率 | — | [0.01, 2] | 0.645 |
| 12 | `log10_gamma_0` | 折断洛伦兹因子 | — | [2, 7] | 4.253 |
| 13 | `log10_gamma_min` | 电子分布下界 | — | [0, 4] | 1.631 |
| 14 | `log10_gamma_max` | 电子分布上界 | — | [4, 8.5] | 7.295 |
| 15 | `delta_D` | 多普勒因子 | — | [5, 70] | 29.005 |
| 16 | `log10_B` | 磁场强度 | G | [-4, 1] | -0.584 |
| 17 | `log10_R` | 发射区半径 | cm | [14, 19] | 16.7 |
| 18 | `delta_comp` | EBL 完备性残差幅度 | — | [-0.9, 0.9] | 0 |
<!-- 参数表:结束 -->

### 4.6 每个参数的三个字段

```yaml
parameters:
  H0: {init: 69.1, prior: [50.0, 90.0], scatter: 0.08}
```

- **`init`** —— 初值，MCMC 的出发点，也是 Nelder–Mead 预拟合的起点。
- **`prior`** —— 均匀先验的上下界，落在界外的点直接被拒绝。
- **`scatter`** —— walker 初始撒开的宽度。

**`scatter` 不是先验宽度，绝不能当成后验误差报出去。** 九个 SSC 参数如果不写
`scatter`，会按 `max(1e-4 × 先验宽度, 1e-5)` 自动推出来——所以**先验改宽时
scatter 会跟着变宽**。反之，一旦你手写了 scatter 就把它钉死了，那时把先验改宽，
walker 仍然挤在原来那个小球里。除非确有理由，否则 SSC 的 scatter 留空。

三个字段都可以单独给，不给的走默认。

---

## 五、初值怎么定

18 维空间里初值离谱的话，MCMC 会浪费大量步数才走到高似然区，甚至根本走不到。
所以有两道准备工序。

### 5.1 自动 Nelder–Mead 预拟合

只拟合 SSC 的 9 个参数加 `delta_comp`（宇宙学那 8 个固定不动），把 SED 先对上，
再以此为中心撒 walker。

```yaml
prefit:
  enabled: true
  runs: 3        # 轮数；0 表示完全跳过
  maxiter: 800
  maxfev: 2500
  adaptive: true
  xatol: 0.001
  fatol: 0.01
  walker_trials: 50   # 初值不可用时，从先验框里随机重抽多少次
```

命令行 `--nm-runs N` 覆盖 `runs`，`--nm-runs 0` 直接跳过预拟合。
**轮数多不一定更好**：三轮是参考设置，赶时间时一轮通常就够把 SED 对上。

### 5.2 交互窗口：手动调初值

预拟合之后、MCMC 之前，可以打开一个窗口用滑块手调：

```bash
cosmoebl legacy-fit --config configs/legacy_fit.yaml
```

`visualization.parameters` 还可加入 `t0、H0、q0、MB、delta、beta、gamma、alpha`。
只要选中其中一个，窗口内优化就使用 H(z)、SNe、QSO 与 SED 的联合似然；
曲线随当前宇宙学参数更新，四行统计量对应联合 ln L、残差 χ²、约化 χ² 和 BIC，
自由参数数目为当前显示的参数数目。只选择 SSC 与 `delta_comp` 时仍使用 SED 似然。
未列出的参数在窗口内保持 YAML 初值，保存并启动后沿用原有联合 MCMC 采样规则。

窗口里有四个按钮：

| 按钮 | 作用 |
|---|---|
| **Do Nelder-Mead fit** | 对选中的参数再做一次窗口内拟合 |
| **Reset initial values** | 滑块恢复到窗口打开时的值 |
| **Save initial parameters** | 保存当前值，窗口不关 |
| **Save and start run** | 保存当前值、关窗口、开始 MCMC |

显示并参加窗口内拟合的参数，由配置决定：

```yaml
visualization:
  enabled: true
  parameters: [log10_k, s, delta_comp]          # 显示哪三个滑块
  save_file: visual_initial_parameters.yaml
```

窗口支持当前模型的全部联合参数（PAge 18 个、ΛCDM 17 个）；只有 `visualization.parameters` 列出的参数可调并参与窗口内优化。
**显示哪些参数，就优化哪些参数；没有显示的参数保持 YAML 初值不变**。
旧文件中的 `nelder_mead_parameters` 会被忽略，新保存的配置只保留 `parameters`。
此选择仅控制交互窗口，不改变后续联合 MCMC 的自由参数。

`--visualize` / `--no-visualize` 在两个方向上都压过配置文件里的 `enabled`。
当前示例已启用窗口；**运行会停下来等窗口关闭**，批处理或无桌面环境应设 `enabled: false`。

> **窗口没弹出来怎么判断**：看控制台日志的 `Matplotlib backend:` 一行。
> 如果那里是 `Agg`，说明当前环境没有可用显示，窗口无法显示，运行会带着预拟合的
> 原值继续下去——不会卡住，但也不会等你。

### 5.3 存下来的 YAML 可以直接复用

Save 存出来的不是一个片段，而是**这次运行的完整配置**（数据路径、先验、采样规模
全都在里面），只是把你调过的初值换了进去：

```bash
cosmoebl legacy-fit --config results/my_run/visual_initial_parameters.yaml \
  --no-visualize --out results/my_rerun
```

加 `--no-visualize` 是因为存出来的文件里 `enabled` 是 `true`，重跑时通常不想再开窗口。

---

## 六、快与准

### 6.1 两档 profile

| | walkers | burn_in | steps | thin | 用途 |
|---|---|---|---|---|---|
| `quick` | 38 | 2 | 4 | 2 | 只验证管线跑得通 |
| `science` | 64 | 800 | 2000 | 5 | 真正出结果 |

`--profile science` 会换上该档的采样规模和积分网格，但**只覆盖配置文件没有写死的
那些键**——所以文件里钉了 `walkers: 40` 时，`--profile science` 给你 science 的
burn-in 加你要的 40 个 walker。

### 6.2 三档积分精度

`opacity.accuracy` 选网格，三个键单独给会覆盖预设。**它们改的是答案，不只是耗时**：

| | redshift_step | integration_points | mu_points |
|---|---|---|---|
| `quick` | 0.08 | 140 | 12 |
| `standard` | 0.04 | 300 | 16 |
| `science` | 0.02 | 600 | 24 |

### 6.3 引擎：保持默认

`opacity.engine` 有两个值，**算的是同一套方程，数值一致到 8×10⁻⁹**：

| | 单次 τ + 精确误差传播（quick 网格） | （science 网格） |
|---|---|---|
| `packaged`（默认） | 1.00 s | 8.33 s |
| `legacy` | 50.0 s | 226 s |

差别在于：精确误差传播要算 15 条 S21 误差响应，`legacy` 把每一条当成独立的视线
积分重算一遍，`packaged` 把中心场和 15 条响应一起推过积分。

**生产跑一律用默认的 `packaged`。** `legacy` 只在做逐位对照时才有用——而且那时
两边都要设成 `legacy`：MCMC 是混沌的，8×10⁻⁹ 的差几步之后就会把链岔开，那不是
谁算错了。

### 6.4 science 档要跑多久

FL16Y 真正参与光深计算的是 17 个能量点（≥ 1 GeV）。单次调用 6.3 s，
64×(800+2000) = 179,200 次：

| | 单核 | 32 进程 |
|---|---|---|
| `packaged` | 13.1 天 | **约 9.8 h** |
| `legacy` | 406 天 | 12.7 天 |

**并行度上限是 walkers 的一半**：emcee 的 stretch move 每步只更新一半 ensemble，
所以 64 walkers 最多用 32 个进程，再多的进程只是闲着。要再往上就得提高
`sampler.walkers`。

---

## 七、实用技巧

1. **先 quick 跑通，再 science。** 换了源、改了数据路径、动了先验，都先用
   `--profile quick --nm-runs 1` 花十分钟确认管线通，再提交长任务。

2. **把 `--print-config` 的输出存成模板。** 它包含每一个设置的实际取值，
   在它上面改比从空文件写起可靠得多。

3. **初值不好时先用 `--visualize` 把 SED 对上。** 比反复调 `prefit.runs` 直观，
   而且调完可以存下来重复使用。

4. **`--processes` 别超过 walkers 的一半**，超出的部分不会加速。

5. **换一个源只改三处**：`source.name`、`source.redshift`，和 `--sed` 指向的 CSV。
   输出文件名是从 `source.name` 拼出来的。

6. **先验改宽时，SSC 的 `scatter` 留空**，让它跟着先验一起变宽；写死了就不会。

7. **同一个输出目录会被覆盖。** 每次跑给一个新的 `--out`，或者先把上一次的结果挪走。

8. **随机种子决定可复现性。** `--seed` 不变、配置不变、引擎不变，结果就能逐位复现。

9. **想知道某份旧结果是怎么跑出来的**：看该目录下的 `*_results.txt` 开头和
   `legacy_fit_config.yaml`——后者可以直接再当 `--config` 用来重跑。

10. **quick 档的 4 步不能用来判断收敛**，也不要拿它的参数区间做任何科学陈述。

---

## 八、常见问题

**找不到星表。** 默认星表随安装包自带，不需要下载。只有在配置里自己填了 `data.root`
或某个文件名时才会报这个错：核对路径，或把那一行重新注释掉，改回内置数据。

**窗口不弹出来。** 看日志的 `Matplotlib backend:` 一行；是 `Agg` 就说明当前环境
没有显示（远程 ssh、无桌面的服务器、批处理）。运行不会卡住，但也不会停下来等。

**配置文件读不回去 / YAML 报错。** 检查 Windows 路径有没有写在双引号里；
用单引号或正斜杠。

**改了配置但没生效。** 用 `--print-config --config 你的文件` 看解析后的实际取值。
如果是拼错的键，它会直接报错而不是静默忽略。

**跑得太慢。** 确认 `opacity.engine` 是默认的 `packaged`（`*_results.txt` 里写着
`EXACT_EBL_ENGINE`）；确认 `--processes` 没有超过 walkers 的一半。

**内存不够。** Pantheon+ 的 1701×1701 逆协方差常驻内存，在 Windows 上每个进程各有一份。先把
`--processes` 调小。用 `cosmoebl fit` 拟合多个源时，按源并行：`cosmoebl batch --workers N`。

---

## 附录 A：命令速查

```
cosmoebl info                  版本、采样档位与积分精度档位
cosmoebl prepare-sed           把原始 SED CSV 整理成拟合表
cosmoebl tau                   算 γγ 光深
cosmoebl emulator              建 (t0, H0, q0) → τ 插值器并测误差
cosmoebl fit                   拟合单个源
cosmoebl batch                 拟合整个星表，--workers N 按源并行
cosmoebl legacy-fit            18 参数联合拟合（本手册主角）
cosmoebl fetch-data            下载并校验观测星表
```

`legacy-fit` 的全部参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--config FILE` | 无 | 配置 YAML；不给则全用内置默认值 |
| `--print-config` | — | 打印解析后的完整配置并退出 |
| `--sed SED` | 内置示例 | SED 数据 CSV |
| `--profile {quick,science}` | `quick` | 采样规模与积分网格 |
| `--nm-runs N` | 3 | Nelder–Mead 预拟合轮数；0 跳过 |
| `--visualize` / `--no-visualize` | 看配置 | 开/关交互窗口 |
| `--seed SEED` | 42 | 随机种子 |
| `--processes N` | 1 | 初始化与 MCMC 的进程数 |
| `--out OUT` | `legacy_fit_output` | 输出目录 |
