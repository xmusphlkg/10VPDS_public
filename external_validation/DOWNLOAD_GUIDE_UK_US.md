# 英国（UKHSA/NOIDs）与 2006 年前美国（Project Tycho）3 分钟数据获取与一键重跑指南

> 当前状态（2026-12-03 检查）：`input/uk/` 与 `input/us/` 均为空。GlobalID2 导出已覆盖 9 国（含美国 2006–2026 临时周报），唯独缺少 **英国（1994–2025 月度/历史周度）** 与 **2006 年前美国（Project Tycho 1916–2014，涵盖 wP 抑制期与 1991/1997 DTaP 换苗前全周期）**。按以下 3 步放入文件即可直接跑出外部验证结果。

---

## 第一步：官方页面下载（约 2 分钟）

### 1. 英国（UKHSA 月度百日咳 + 可选 NOIDs 周度麻疹/百日咳）

| 优先级 | 数据集 | 官方入口与检索词 | 建议保存路径（相对 `revision/ext_validation/`） | 默认期望列名（不同可在 `config.yaml` 修改） |
| :---: | :--- | :--- | :--- | :--- |
| **1a (必选)** | **UKHSA 英格兰实验室确诊百日咳月报**（1994–2025） | `https://www.gov.uk/government/collections/pertussis-guidance-data-and-analysis`<br>打开最新年度/季度页 *"Pertussis: laboratory confirmed cases reported in England"*，下载附带的月度数据表（`.xlsx` / `.ods` 另存为 `.csv` 或直接保留 `.xlsx`） | `input/uk/ukhsa_pertussis_monthly.csv`（或 `.xlsx`） | 宽表（`layout: "wide"`）：`Year, Jan, Feb, Mar, Apr, May, Jun, Jul, Aug, Sep, Oct, Nov, Dec`<br>*(若为长表，在 `config.yaml` 改 `layout: "long"` 并填 `year, month, cases`)* |
| **1b (可选)** | **UKHSA NOIDs 英格兰与威尔士法定传染病周报**（含麻疹消除对照 + 百日咳） | `https://www.gov.uk/government/collections/notifications-of-infectious-diseases-noids`<br>下载历史年度/周度汇总表（Whooping cough & Measles） | `input/uk/ukhsa_noids_weekly.csv` | `Disease, Year, Week, Cases`（可选 `Region`；若用周结束日期列则填 `date`） |

### 2. 美国（2006 年前 Project Tycho 周度 + 2015+ CDC NNDSS 衔接）

| 优先级 | 数据集 | 官方入口与 DOI | 建议保存路径（相对 `revision/ext_validation/`） | 默认期望列名（不同可在 `config.yaml` 修改） |
| :---: | :--- | :--- | :--- | :--- |
| **2a (必选)** | **Project Tycho 美国历史周度百日咳 & 麻疹**（1916–2014；可选加脊灰/白喉） | `https://www.tycho.pitt.edu/`（免费注册登录下载 ZIP，或从 Zenodo / `https://healthdata.gov` 下载 Level 1 CSV）<br>• 百日咳 DOI：`10.25337/T7/ptycho.v2.0/US.27836007`<br>• 麻疹 DOI：`10.25337/T7/ptycho.v2.0/US.14189004`<br>*(将两病合并为一张 CSV，或单病分别测试)* | `input/us/tycho_weekly.csv` | • **Tycho Level 1**：`epi_week, state, disease, number`<br>• **Tycho Level 2**：改 `config.yaml` `sources.us_tycho.column_map` 为 `disease: ConditionName`, `date: PeriodStartDate`, `epi_week: null`, `cases: CountValue`, `region: Admin1Name` |
| **2b (可选)** | **CDC NNDSS 2015–2025 周报**（与 Tycho 2014 无缝衔接，`split_year=2015` 已固化） | `https://data.cdc.gov/` 搜索 *NNDSS Weekly Data*（或直接复制已有 GlobalID2 文件 `input/weekly/united_states_admin1_weekly.csv` 并配置 `date` 列） | `input/us/cdc_nndss_weekly.csv` | `disease, MMWR Year, MMWR Week, Reporting Area, Current week`（自动排除 `US RESIDENTS`/`TOTAL` 防双计，`-` 自动记 0） |

---

## 第二步：在 `config.yaml` 启用对应数据源（约 30 秒）

打开 `revision/ext_validation/config.yaml`：
1. 将已放入文件的对应源改为 `enabled: true`（例如 `uk_ukhsa_monthly`、`us_tycho`、`us_nndss`）；
2. 若下载文件的实际列名与默认 `column_map` 不同，直接修改 `column_map` 中的列名（**loader 绝不猜列**，缺列或列名不符会立即报错并打印文件实际表头）；
3. 预设断点与事件窗口已在 `config.yaml` 中固化（英国 `split_years: [2004, 2012]`，美国 `split_years: [1997, 2015]`；英国 2004–2011 / 2014–2023，美国 wP 1960–1980 / DTaP 1992–2004 / 1997–2011 / 麻疹 1980–2000），无需修改代码。

---

## 第三步：一键体检与全量重跑命令（约 30 秒触发）

```bash
EXT_DIR=/home/likangguo/10VPDS/critical_transitions/nature_comms_submission/revision/ext_validation
PY=/home/likangguo/10VPDS/.venv/bin/python

# 1. 先跑 2 秒数据体检（--dry-run：核查列名、缺失月、零值率、<200 与 <380-1,250 下限、断点合规与窗口就绪度）
$PY $EXT_DIR/run_external_validation.py \
  --config $EXT_DIR/config.yaml \
  --sources uk_ukhsa_monthly,us_tycho,us_nndss \
  --dry-run \
  --outdir $EXT_DIR/results/uk_us_validation

# 2. 体检无误后，去掉 --dry-run 执行全量验证（零前瞻证明 + 500次 IAAFT/Holm/BH + 1,000次观测零模型 + ROC/中国阈值迁移 + 州级空间同步）
$PY $EXT_DIR/run_external_validation.py \
  --config $EXT_DIR/config.yaml \
  --sources uk_ukhsa_monthly,us_tycho,us_nndss \
  --outdir $EXT_DIR/results/uk_us_validation
```

*(注：若只放了英国或只放了美国，将 `--sources` 改为对应单个或多个已启用 key 即可，如 `--sources uk_ukhsa_monthly` 或 `--sources us_tycho`。运行完成后结果 CSV 自动写入 `results/uk_us_validation/`，可直接并入 Supplementary Note 9 及 Tables 20–24。)*
