# Spatiotemporal Dynamical Indicators and Operating Boundaries for Distinguishing Disease Elimination from Resurgence

Public code, Source Data, 24-indicator zero-shot meta-learning benchmark, and multi-country external validation repository for:

> **Spatiotemporal dynamical indicators and operating boundaries for distinguishing disease elimination from resurgence**  
> Mengjie Geng\*, Kangguo Li\*, Wentao Song\*, Guzainuer Abudurusuli, Yulun Xie, Jiadong Wu, Ruixin Zhang, Zhouze Chen, Jia Rui, Tianxin Xiang†, Tianmu Chen†  
> *Nature Communications* (manuscript under submission)

Repository URL: **https://github.com/xmusphlkg/10VPDS_public**  
*(A frozen release matching the published manuscript will be archived permanently on Zenodo with a persistent citable DOI upon acceptance.)*

---

## Repository Structure

```text
10VPDS_public/
├── LICENSE                          # MIT License
├── README.md                        # This documentation
├── MANIFEST_PUBLIC_FILES.txt        # Complete file list, byte sizes, SHA-256 checksums & exclusion audit
├── requirements.txt                 # Python & R package versions
├── schema/
│   └── schema.sql                   # Relational SQLite schema (DDL only; restricted raw DB excluded)
├── source_data/
│   ├── Source_Data.xlsx             # Official 37-sheet Source Data workbook covering Main Figs. 1-6 & Tables 1-2
│   ├── SI_Source_Data_Note8_Policy.xlsx  # 4-sheet companion workbook for migrated policy projections (SI Note 8)
│   ├── csv/                         # 37 UTF-8 panel CSVs matching Source_Data.xlsx
│   └── csv_si_note8/                # 4 UTF-8 CSVs matching SI_Source_Data_Note8_Policy.xlsx
├── scripts/
│   ├── core/                        # Modules 1-10 (01_76yr_dynamical_atlas.py .. 10_mechanistic_falsification_and_sensitivity.py),
│   │                                # main figure scripts (plot_fig1..5*.R), Source Data builder, and run_all.sh
│   ├── perturbation_spectroscopy/   # 2020-2025 perturbation, Kuramoto synchrony, wavefront & 2D phase diagram scripts
│   ├── stats_audit/                 # Effective-N/LOEO AUC, Holm/BH multiplicity, 2004/2008 sensitivity, operational lead time, 2000-rep IAAFT
│   ├── meta_ews/                    # 24 zero-look-ahead indicators, 3,000-trajectory pure-synthetic generator,
│   │                                # zero-shot epiFFORMA/MonoLogistic meta-models, Sim-to-Real ablation & US/UK locked hold-out scripts
│   └── data_audit/                  # 52-number programmatic manuscript-to-Source-Data traceability verifier
└── external_validation/
    ├── README.md                    # Drop-in external validation guide (UK/US/Australia/Japan & GlobalID2)
    ├── DOWNLOAD_GUIDE_UK_US.md      # 3-minute acquisition guide for public US Project Tycho & UK UKHSA/NOIDs archives
    ├── config.yaml                  # Pre-specified national transition splits, column mappings & candidate episodes
    ├── run_external_validation.py   # Zero-look-ahead temporal EWS, IAAFT, observation nulls, ROC & China threshold transfer
    ├── run_globalid_subnational_synchrony.py  # 6-country subnational spatial synchrony & 1,000-rep network bootstraps
    ├── prepare_fig_ext_validation_data.py     # Main Fig. 6 data preparation
    ├── plot_fig_external_validation.R         # Upgraded Main Fig. 6a-d publication renderer
    ├── china_frozen_pre2004_thresholds.csv    # Frozen China pre-2004 10% FPR thresholds for zero-recalibration transfer
    ├── data_sources_manifest.csv              # Official public surveillance portal URLs (UKHSA, CDC/Tycho, Australia, Japan)
    ├── external_data_schema_template.csv      # Standard input schema template
    ├── external_episodes_template.csv         # Episode configuration template
    ├── globalid_episodes_clean.csv            # GlobalID2 episode specification table
    ├── loaders/                     # Country-specific YAML-configured CSV/Excel/MMWR/ISO-week loaders
    └── tests/                       # Isolated unit tests & SYNTHETIC format-only test fixtures (7/7 PASS)
```

---

## Data Availability & What Is Intentionally Excluded

- **Included openly**: All aggregated numerical data required to reproduce Main Figs. 1–6 and Main Tables 1–2 are provided in `source_data/Source_Data.xlsx` (37 sheets) and `source_data/csv/`, alongside migrated policy projection outputs in `source_data/SI_Source_Data_Note8_Policy.xlsx` (4 sheets).
- **Excluded from this public repository**: Raw primary surveillance databases (`vpds_10.sqlite`, 1950–2003 digitized Ministry of Health / China CDC historical yearbook tables, 2022–2025 China CDC extracts, and third-party GlobalID2 / raw US Tycho / UK raw extracts) are intentionally omitted to comply with institutional data-use agreements and keep the repository lightweight. Official primary portals are documented in the manuscript **Data availability** section, `external_validation/data_sources_manifest.csv`, and `external_validation/DOWNLOAD_GUIDE_UK_US.md`.

---

## Computational Environment & Quick Verification

Tested on Linux x86_64 with:
- **Python 3.13.5**: `numpy`, `scipy`, `pandas`, `scikit-learn`, `pyyaml` (plus standard library `sqlite3`, `zipfile`, `xml`)
- **R 4.5.0**: `ggplot2`, `dplyr`, `tidyr`, `scales`, `patchwork`, `grid` (Cairo PDF device)

### 1. Run standalone external validation loader & dry-run unit tests (no restricted data required)
```bash
python3 -m unittest discover -s external_validation/tests -p 'test_*.py' -v
```

### 2. Run external validation on user-supplied country surveillance CSV/Excel files
Place official national monthly or weekly CSV/Excel files (see `external_validation/README.md` and `external_validation/DOWNLOAD_GUIDE_UK_US.md`) into `external_validation/input/`, then run:
```bash
python3 external_validation/run_external_validation.py \
  --config external_validation/config.yaml \
  --dry-run \
  --outdir external_validation/results
```

### 3. Reproduce Main Figures 1–6 directly from `source_data/`
All figure-generation scripts in `scripts/core/` and `external_validation/plot_fig_external_validation.R` render publication-ready vector PDFs and 300-DPI PNGs using the panel tables stored in `source_data/csv/` (matching `source_data/Source_Data.xlsx`). Full end-to-end regeneration from the raw China database (`vpds_10.sqlite`, schema in `schema/schema.sql`) runs via `scripts/core/run_all.sh`.

---

## License

All custom analytical, modeling, external validation, meta-learning, and plotting code is released under the **MIT License** (see `LICENSE`).
