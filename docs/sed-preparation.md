# SED 数据处理接口 / SED preparation

## 用法

在项目根目录安装当前源码：

```bash
python -m pip install -e ".[prepare]"
cosmoebl prepare-sed "path/to/FL16Y J0000.0+3145/_5352768007_Sed.csv" \
    --out results/sed_prepared
```

该接口处理已下载到本地的单个对象 CSV（例如 Firmamento 导出的 SED 表），
不下载数据，不运行 SED 拟合，也不做红移或 EBL 吸收修正。

| 参数 | 作用 | 默认值 |
|---|---|---|
| `input_csv` | 一个原始 SED CSV 路径，必填 | — |
| `--source-name` | 对象名称 | CSV 所在文件夹名 |
| `--out` / `--output-dir` | 输出目录 | CSV 所在目录 |
| `--overwrite` | 允许替换已有输出 | 不替换 |
| `--no-plots` | 只生成拟合表 | 生成表格和两张图 |

输入文件始终保留。程序先生成全部所需文件，再替换目标文件；
若筛选或绘图失败，已有结果保持不变。

Python 中调用：

```python
from cosmoebl.pipeline import prepare_sed

result = prepare_sed(
    "path/to/FL16Y J0000.0+3145/_5352768007_Sed.csv",
    source_name="FL16Y J0000.0+3145",  # 可省略
    output_directory="results/sed_prepared",
)
print(result.fit_csv)       # 拟合表路径
print(result.raw_plot)      # 原始 SED 图路径
print(result.fit_plot)      # 处理后的 SED 图路径
print(result.detections, result.upper_limits)
```

返回 `SedPreparationResult`，其中 `files` 为全部输出路径；`raw_rows` 为输入行数，
`raw_plot_points` 为符合原始图绘制条件的点数，`fit_rows` 为输出行数。
`plots=False` 时不绘图，两张图的路径为 `None`，也不加载 matplotlib。

## 输入与筛选规则

必须包含 `freq.`、`flux`、`err_flux` 三列，分别表示观测频率（Hz）、
SED 能量流量 νFν 及其误差（erg cm⁻² s⁻¹）。兼容 `frequency`、`nu`、
`nuFnu`、`flux_err` 等原脚本支持的别名。读取 UTF-8 CSV，必要时回退为 GBK；
损坏的 CSV 行报错，不静默跳过。

1. 删除频率或流量非有限、非正的数据。根据 `reference` 中最后一个
   1900—2099 年份确定参考年份；无法提取时记为 2000。
2. `flag=UL`（忽略大小写）、`is_upper` 为真，或 `err_flux≤0`，任一满足即为上限。
   `is_upper` 支持 `true`、`1`、`yes`、`y`、`ul`；误差缺失不直接视为上限。
3. 由 E=hν 计算能量，h=4.135667696×10⁻¹⁵ eV s。
   E≥100 MeV 时，每个完全相同的频率先保留最新参考年份的数据，测量与上限共同参与年份筛选。
   E<100 MeV 时使用所有年份。
4. 同频率测量点反方差加权平均；误差包含加权平均误差和组内散布项。
   合并前、后均应用 5% 相对误差下限及 10⁻³⁰ 绝对误差下限，不另加仪器系统误差。
   非有限的测量误差以误差下限替代。
5. 同频率上限独立处理，保留流量最大的一个，误差记为 0。
   同一频率可同时保留测量点和上限点。最终按频率升序输出。

加权平均使用 wᵢ=1/σᵢ²、F̄=ΣwᵢFᵢ/Σwᵢ；合并误差的平方为
1/Σwᵢ + Σwᵢ(Fᵢ−F̄)²/(NΣwᵢ)，最后再应用误差下限。

## 三个输出文件

| 文件 | 内容与作用 |
|---|---|
| `{源名}_fit_data.csv` | 筛选、合并后的拟合输入表，保留上限标记 |
| `{源名}_SED.png` | 原始数据的 SED 图，检查输入数据分布 |
| `{源名}_fit_data_SED_plot.png` | 处理后数据的 SED 图，检查拟合表中的测量点和上限 |

CSV 文件名保留源名中的空格；PNG 文件名将空白替换为下划线。
两图均使用观测频率与 νFν 的对数坐标，自适应显示范围。
黑色圆点及误差棒表示测量，绿色倒三角表示上限。
原始图沿用原脚本约定：仅绘制有限、正频率和正流量且误差非负的点；
正误差画为测量、零误差画为上限。筛选图使用输出表中经标记判定和误差处理后的数值。
因此，原始图的点数可能少于输入表行数，且原始图与筛选图对异常误差记录的处理不同。

| 输出列 | 含义 |
|---|---|
| `freq.` | 观测频率，Hz |
| `energy_eV` | 由频率换算的光子能量，eV |
| `flux` | νFν，erg cm⁻² s⁻¹ |
| `err_flux` | 处理后误差，erg cm⁻² s⁻¹；上限为 0 |
| `catalog` | 星表来源；合并测量点标记为 `Gamma_latest_avg` 或 `LowE_Avg` |
| `reference` | 原参考文献；合并测量点记为 `Gamma_latest_{源名}` 或 `Avg_{源名}` |
| `year` | 参考年份；低能段多点合并记为 0，表示未指定单一年份 |
| `flag` | 上限为 `UL`；测量点为空 |
| `is_upper` | 是否为上限，`True` / `False` |
| `n_averaged` | 合并的测量点数量；对上限表示参与选取最大值的候选上限数量 |

原始附加列保留自代表行：测量取该组第一行，上限取最终保留的上限行；
附加列不做平均，例如时间列不代表合并后的平均观测时间。

在 CosmoEBL 拟合配置中，将 `data.sed` 指向生成的 `*_fit_data.csv` 即可使用。
接口模块为 `cosmoebl.pipeline.sed_prepare`，数据读取及筛选实现位于
`cosmoebl.io.sed_preparation`，无需依赖原来的独立脚本。

## English reference

`cosmoebl prepare-sed INPUT_CSV` processes one local SED CSV and produces a fit
table plus raw/selected PNG diagnostics. It neither downloads data nor performs
a fit or redshift/EBL correction. Install the current source with
`python -m pip install -e ".[prepare]"`; the lightweight EBL core is unchanged.

Required columns are `freq.` (observed Hz), `flux` and `err_flux`
(νFν in erg cm⁻² s⁻¹). Common standalone-script aliases are accepted.
UTF-8 and GBK are supported; malformed CSV records raise errors.

Selection preserves the standalone rules. Reject nonfinite/nonpositive
frequencies and fluxes. Extract the last 1900–2099 year from `reference`,
defaulting to 2000 when absent. At E≥100 MeV retain the latest year per exact
frequency before splitting detections and upper limits; below 100 MeV use all
years. Average detections with inverse-variance weights, a scatter contribution
and a 5% error floor (absolute minimum 10⁻³⁰). Retain the largest upper limit
separately. An upper limit is identified by `flag=UL`, a true `is_upper` value,
or a nonpositive error. Missing detection errors receive the floor.

The three outputs are `{source}_fit_data.csv`, `{source}_SED.png` and
`{source}_fit_data_SED_plot.png`; PNG names replace whitespace with underscores.
The raw plot uses positive errors as detections and zero errors as upper limits,
omitting negative/nonfinite errors. The selected plot uses the corrected output
errors. Both use logarithmic observed-frequency and νFν axes.

`--source-name` overrides the input-folder name, `--out` (alias `--output-dir`)
overrides the input directory, `--overwrite` permits replacing outputs, and
`--no-plots` writes only the CSV. The original input is never replaced.
Selection and plotting finish in temporary files before outputs are replaced.

The Python API is `cosmoebl.pipeline.prepare_sed(input_csv, source_name=None,
output_directory=None, overwrite=False, plots=True)`. Its result exposes
`fit_csv`, `raw_plot`, `fit_plot`, `files`, `raw_rows`, `raw_plot_points`,
`fit_rows`, `detections` and `upper_limits`. `plots=False` leaves both PNG paths
as `None` and does not import matplotlib.

The output preserves metadata and adds `energy_eV`, `year`, `flag`, `is_upper`
and `n_averaged`. The latter counts combined detections or candidate upper
limits, not an upper-limit average. Low-energy multi-detection averages have
`year=0`. Extra columns come from the first detection or selected upper-limit
row and are not averaged. Set `data.sed` to the generated CSV to use it in a fit.
