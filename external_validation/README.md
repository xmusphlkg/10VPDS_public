# External Validation Pipeline — Drop-In Runbook (`revision/ext_validation/`)

This directory contains the **drop-in external validation suite** replicating the manuscript's temporal early-warning signal (EWS), genuine IAAFT surrogate testing, zero-look-ahead detrending audit, 1,000-replicate observation-process null suite, matched-volume ROC/AUC, China pre-2004 frozen-threshold transfer, and optional subnational spatial synchrony analyses on independent non-China statutory surveillance datasets.

> **Protocol Lock Notice (看数据之前已设定):** All country breakpoints (`split_years`), positive/negative transition windows, observation-null baseline/target eras, and detectability-floor criteria in [`config.yaml`](config.yaml) were **pre-specified before inspecting any external surveillance data**, corresponding to **Supplementary Note 9 (`#note-s9`)** and **Supplementary Tables 14–15 (`#table-s14`, `#table-s15`)**.

---

## 1. Where to Put Downloaded External Files (`input/`)

Download official public surveillance files (URLs in [`data_sources_manifest.csv`](data_sources_manifest.csv)) and drop them into the matching folder under `revision/ext_validation/input/`:

| Priority | Source Key in `config.yaml` | Drop-In Path (Relative to `revision/ext_validation/`) | Supported Formats | Key Breakpoints Locked in `config.yaml` |
| :---: | :--- | :--- | :--- | :--- |
| **1a** | `us_tycho` | `input/us/tycho_weekly.csv` | Project Tycho Level 1 (`epi_week`, `state`, `disease`, `number`) or Level 2 (`PeriodStartDate`, `Admin1Name`, `ConditionName`, `CountValue`) | Pertussis: `split_year=[1997, 2015]` (mandatory `2015` stitch); Measles: `[2015]` |
| **1b** | `us_nndss` | `input/us/cdc_nndss_weekly.csv` | CDC NNDSS weekly CSV/Excel (`MMWR Year`, `MMWR Week`, `Reporting Area`, `Current week`; `year_min_inclusive: 2015`) | Cleanly stitched after Tycho (`<=2014`) with automatic exclusion of US/regional summary rows |
| **2a** | `uk_ukhsa_monthly` | `input/uk/ukhsa_pertussis_monthly.csv` (or `.xlsx`/`.xls`) | UKHSA lab-confirmed monthly pertussis (`wide`: `Year` + `Jan..Dec`, or `long`: `Year`, `Month`, `Cases`) | Pertussis: `split_year=[2004, 2012]` (2004 aP switch & serology/oral-fluid; Oct 2012 maternal Tdap) |
| **2b** | `uk_noids_weekly` | `input/uk/ukhsa_noids_weekly.csv` (or `.xlsx`/`.xls`) | UKHSA NOIDs weekly statutory notifications (ISO week $\to$ calendar month; optional `Region`) | Measles: `split_year=[1988]` (MMR introduction) |
| **3** | `australia_nndss` | `input/australia/nndss_monthly.csv` (or `.xlsx`/`.xls`) | Australia NNDSS monthly notifications (`long` or `wide`; `State` column preserved for spatial synchrony) | Pertussis: `split_year=[1999, 2008]` (1999 aP switch; 2007–2011 Medicare PCR expansion audit) |
| **4** | `japan_idwr` | `input/japan/idwr_weekly.csv` **or** folder `input/japan/idwr_weekly/` | Japan JIHS/NIID IDWR weekly CSV(s) or R `jpinfect` export (English or Japanese disease names; 47 prefectures in `region`) | Pertussis: **MANDATORY `split_year=[2018]`** (Jan 2018 sentinel $\to$ all-case notifiable; script halts if violated); Measles: `[2008]` |
| **Opt.** | `reference_annual_totals` | `input/reference/who_annual_reference.csv` | WHO JRF or official annual totals (`country,disease,year,annual_cases_ref`) for annual reconciliation audit | Used ONLY for `--dry-run` / health-check reconciliation (never as monthly EWS input) |

### Configuring Column Names (Strict No-Guessing Policy)

1. Open [`config.yaml`](config.yaml) and set `enabled: true` for each source you placed in `input/`.
2. If a downloaded file's header names differ from the defaults in `sources.<key>.column_map`, **edit `column_map` in `config.yaml`**.
3. **Loaders never guess column names.** If any configured column is absent, the loader raises a clear `ColumnMappingError` printing the exact actual columns found in your file and the exact YAML key to update.
4. For `.xlsx` spreadsheets, the loader uses `openpyxl` if installed and automatically falls back to a built-in Python stdlib `.xlsx` reader; `.xls` uses `xlrd`.

---

## 2. Command Reference

All commands use the project's Python 3.13.5 virtual environment (`/home/likangguo/10VPDS/.venv/bin/python`).

### Step 0 — Verify Pipeline Integrity & China Parity (No External Data Required)

```bash
# 0a. Run synthetic format-only loader & --dry-run unit tests (writes only to temp dir, never results/):
/home/likangguo/10VPDS/.venv/bin/python -m unittest discover \
  -s /home/likangguo/10VPDS/critical_transitions/nature_comms_submission/revision/ext_validation/tests \
  -p 'test_*.py' -v

# 0b. Verify exact numerical parity against Modules 2 & 8 on China's local database (internal self-test only):
/home/likangguo/10VPDS/.venv/bin/python \
  /home/likangguo/10VPDS/critical_transitions/nature_comms_submission/revision/ext_validation/run_external_validation.py \
  --self-test
```

### Step 1 — Dry-Run & Data Health Check (`--dry-run` / 数据体检)

Run this **first** whenever new external files are dropped into `input/`. It executes all enabled loaders, checks missing calendar months, zero-case %, annual totals vs optional WHO reference (`>5%` discrepancy flagging), detectability floor warnings (`<200/yr` thinning breakdown; `<380–1,250/yr` mechanistic floor), mandatory breakpoint compliance (e.g., Japan 2018), episode window readiness, and spatial synchrony readiness in <2 seconds without running heavy Monte Carlo surrogates:

```bash
/home/likangguo/10VPDS/.venv/bin/python \
  /home/likangguo/10VPDS/critical_transitions/nature_comms_submission/revision/ext_validation/run_external_validation.py \
  --config /home/likangguo/10VPDS/critical_transitions/nature_comms_submission/revision/ext_validation/config.yaml \
  --dry-run \
  --outdir /home/likangguo/10VPDS/critical_transitions/nature_comms_submission/revision/ext_validation/results
```

To dry-run a single country (e.g., US Tycho + CDC NNDSS only) with an optional WHO annual reference table:

```bash
/home/likangguo/10VPDS/.venv/bin/python \
  /home/likangguo/10VPDS/critical_transitions/nature_comms_submission/revision/ext_validation/run_external_validation.py \
  --config /home/likangguo/10VPDS/critical_transitions/nature_comms_submission/revision/ext_validation/config.yaml \
  --sources us_tycho,us_nndss \
  --who-ref /home/likangguo/10VPDS/critical_transitions/nature_comms_submission/revision/ext_validation/input/reference/who_annual_reference.csv \
  --dry-run \
  --outdir /home/likangguo/10VPDS/critical_transitions/nature_comms_submission/revision/ext_validation/results
```

### Step 2 — Full External Validation Run

Once `--dry-run` passes cleanly and you have reviewed `ext_val_data_health_check.csv` and `ext_val_episode_readiness.csv`, remove `--dry-run`:

```bash
/home/likangguo/10VPDS/.venv/bin/python \
  /home/likangguo/10VPDS/critical_transitions/nature_comms_submission/revision/ext_validation/run_external_validation.py \
  --config /home/likangguo/10VPDS/critical_transitions/nature_comms_submission/revision/ext_validation/config.yaml \
  --outdir /home/likangguo/10VPDS/critical_transitions/nature_comms_submission/revision/ext_validation/results
```

*(Alternative direct standardized CSV mode without `config.yaml` loaders: pass `--input path/to/monthly.csv --episodes external_episodes_template.csv`, adding `--weekly` if the CSV is weekly.)*

---

## 3. Output Files & Mapping to Manuscript / Supplementary Information

Currently, the manuscript's Supplementary Information contains **Supplementary Notes 1–11** (where **Note 9 `#note-s9`** holds the pre-specified external validation protocol) and **Supplementary Tables 1–19** (where **Tables 14–15** document external sources and frozen China thresholds, and **Tables 16–19** hold the statistical robustness audit).

Once real external data are run, each output CSV in `results/` maps directly to the following planned additions after **Note 9 / Tables 14–15** (and sequentially after Table 19):

| Output File in `results/` | Contents | Target Manuscript / SI Placement |
| :--- | :--- | :--- |
| `ext_val_data_health_check.csv` | Series spans, missing calendar months, zero-case %, annual counts, detectability-floor flags (`<200`, `<380`, `<1,250`), mandatory breakpoint checks, region counts | **Supplementary Note 9 (`#note-s9`)** — Data Quality & Health-Check subsection; **Supplementary Table 20** (new: External Surveillance Data Audit & Episode Readiness) |
| `ext_val_annual_reconciliation.csv` | Year-by-year comparison of loader annual sums vs WHO / official annual reference totals (`rel_diff_pct`, `exceeds_5pct_tol`) | **Supplementary Note 9 (`#note-s9`)** & **Supplementary Table 20** (footnote / audit panel) |
| `ext_val_episode_readiness.csv` & `ext_val_loader_audit.csv` | Per-episode window counts, median annual volumes, Week-53 adjustments, summary-row exclusions | **Supplementary Note 9 (`#note-s9`)** (reproducibility provenance log) |
| `ext_val_zero_lookahead_audit.csv` | Future-perturbation proof (`max_abs_diff_ar1 == 0.0` for all three causal detrenders) | **Supplementary Note 9 (`#note-s9`)** — Methods verification sentence |
| `ext_val_rolling_ews.csv` | Full annual trailing 60-month Spearman $\mathrm{AR}(1)$, Pearson $\mathrm{AR}(1)$, spectral reddening, $R_{\text{corr}}$, causal CDF across all 4 detrenders | Source Data for a new External Validation Figure / **Supplementary Figure** |
| `ext_val_episode_kendall_iaaft.csv` | Pre-specified episode Kendall's $\tau$, 500-replicate IAAFT / FT / AR(1) *P*, Holm–Bonferroni *P*, BH–FDR *q*, and honest `validation_verdict` (`CONCORDANT_SIGNIFICANT`, `CONCORDANT_UNDERPOWERED_OR_NULL`, `DISCORDANT_NEGATIVE`, `BELOW_DETECTABILITY_FLOOR_THINNING_CONFOUNDED`) | **Main Text Results (Option B2 in `memo.md`)** + **Supplementary Table 21** (new: External Episode Kendall's $\tau$ & IAAFT Surrogates) |
| `ext_val_observation_nulls.csv` | 1,000-replicate observation-process nulls (binomial thinning, NegBin $k \in \{5,10,20\}$, 0.5/1.2-mo delays, +50%/+100% PCR ascertainment ramps, combined worst-case) under both segmented and zero-look-ahead detrending | **Supplementary Table 22** (new: External Observation-Process & PCR Ascertainment Nulls) |
| `ext_val_roc_auc.csv` & `ext_val_china_threshold_transfer.csv` | External matched-volume ROC/AUC (raw `380–10,000`, `1,000–10,000`, per-capita `0.07–0.71` & `0.10–10.0`/100k, pre-surge, non-overlapping 5-yr blocks, block/episode-cluster bootstrap) + zero-recalibration transfer of China's frozen pre-2004 10% FPR thresholds (`Table S15`) | **Main Text Results (Option B2 in `memo.md`)** + **Supplementary Table 23** (new: External Matched-Volume ROC/AUC & Frozen-Threshold Transfer) |
| `ext_val_spatial_synchrony.csv` | *(Generated automatically when `region` has $\ge 4$ units, e.g., US states, Australian states/territories, UK regions, Japanese prefectures)* Rolling 5-year active & fixed balanced-panel pairwise synchrony | **Supplementary Table 24** (new: External Subnational Spatial Synchrony, when subnational data supplied) |

---

## 4. Synthetic Test Fixtures Disclaimer

All files under `tests/fixtures/` are prefixed with `SYNTHETIC_` and exist **strictly** to verify loader parsing, MMWR/ISO Week-53 mapping, summary-row exclusion, strict `ColumnMappingError` reporting, mandatory Japan `2018` breakpoint enforcement, and `--dry-run` health checks. Tests execute in ephemeral temporary directories and never write to `results/`.
