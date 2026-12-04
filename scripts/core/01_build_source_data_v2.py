#!/usr/bin/env python3
"""
Build revised Nature Communications Source Data workbooks synchronized with the
revised manuscript structure (trimmed Main Figs. 1-5 + GlobalID2 External Validation):

1. Source_Data_v2.xlsx (26 sheets: README_Index + 25 panel/summary sheets):
   - Retains Main Figs. 1a-5b (excluding migrated policy panels Fig4d, Fig5c, Fig5d)
   - Fills all Table 1 / Fig 3 / Fig 5 traceability gaps identified by data-audit:
     * Fig3a_Spatial_NetBoot (fixed balanced panel + 1,000-rep province bootstraps)
     * Fig3c_Thinning_Nulls (provincial 1,000-rep binomial thinning nulls)
     * Fig3c_Age_Rewiring (2015-2025 age spectrum & JSD)
     * Fig3c_OxCGRT_Audit (8-pathogen OxCGRT stringency regressions)
     * Fig5a_LeadTime_Audit (operational zero-look-ahead vs retrospective lead times)
   - Adds complete GlobalID2 multi-country external validation sheets (9 national + 6 subnational):
     * ExtVal_Health_Check (17 national series & <200/yr floor)
     * ExtVal_Episode_IAAFT (14 external episodes Kendall tau + IAAFT/Holm/BH)
     * ExtVal_ROC_AUC (cross-country ROC/AUC across raw & per-capita strata)
     * ExtVal_China_Transfer (zero-recalibration China pre-2004 threshold transfer)
     * ExtVal_Subnat_Trends (6-country subnational spatial synchrony trends & P_boot)
     * ExtVal_Subnat_Series (6-country rolling 5-year subnational synchrony trajectories)

2. SI_Source_Data_Note8_Policy.xlsx (4 sheets: README_Index + 3 migrated policy sheets):
   - Note8_Control_Win (former Fig 4d)
   - Note8_Pertussis_2035 (former Fig 5c)
   - Note8_Measles_2035 (former Fig 5d)
"""

import math
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

ROOT = Path("/home/likangguo/10VPDS")
CT_TBL = ROOT / "critical_transitions/outputs/tables"
SP_TBL = ROOT / "spectroscopy/outputs/tables"
REV_DIR = ROOT / "critical_transitions/nature_comms_submission/revision"
EXT_NAT = REV_DIR / "ext_validation/results/globalid_national"
EXT_SUB = REV_DIR / "ext_validation/results/globalid_subnational"
STATS_DIR = REV_DIR / "stats_audit"

OUT_DIR = REV_DIR / "source_data_v2"
CSV_MAIN = OUT_DIR / "csv_main"
CSV_SI = OUT_DIR / "csv_si_note8"
CSV_MAIN.mkdir(parents=True, exist_ok=True)
CSV_SI.mkdir(parents=True, exist_ok=True)


def col_letter(idx: int) -> str:
    out = []
    while idx > 0:
        idx, rem = divmod(idx - 1, 26)
        out.append(chr(65 + rem))
    return "".join(reversed(out))


def write_xlsx(sheets: list[tuple[str, pd.DataFrame]], out_path: Path) -> None:
    ns_main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ns_rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

    ct_overrides = [
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>',
    ]
    wb_sheets = []
    wb_rels = []

    for i, (sname, _) in enumerate(sheets, start=1):
        safe_name = escape(sname[:31])
        ct_overrides.append(
            f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
            f'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        )
        wb_sheets.append(f'<sheet name="{safe_name}" sheetId="{i}" r:id="rId{i}"/>')
        wb_rels.append(
            f'<Relationship Id="rId{i}" '
            f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{i}.xml"/>'
        )
    wb_rels.append(
        f'<Relationship Id="rId{len(sheets) + 1}" '
        f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
        f'Target="styles.xml"/>'
    )

    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        + "".join(ct_overrides)
        + "</Types>"
    )
    root_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        "</Relationships>"
    )
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        f'<workbook xmlns="{ns_main}" xmlns:r="{ns_rel}">'
        "<sheets>" + "".join(wb_sheets) + "</sheets></workbook>"
    )
    workbook_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + "".join(wb_rels)
        + "</Relationships>"
    )
    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        f'<styleSheet xmlns="{ns_main}">'
        '<fonts count="2">'
        '<font><sz val="10"/><name val="Calibri"/></font>'
        '<font><b/><sz val="10"/><color rgb="FF0F172A"/><name val="Calibri"/></font>'
        "</fonts>"
        '<fills count="3">'
        '<fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFF1F5F9"/></patternFill></fill>'
        "</fills>"
        '<borders count="2">'
        '<border><left/><right/><top/><bottom/><diagonal/></border>'
        '<border><left/><right/><top style="thin"><color rgb="FF0F172A"/></top><bottom style="thin"><color rgb="FF334155"/></bottom><diagonal/></border>'
        "</borders>"
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="2">'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="2" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1"/>'
        "</cellXfs>"
        "</styleSheet>"
    )

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("_rels/.rels", root_rels_xml)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", workbook_rels_xml)
        zf.writestr("xl/styles.xml", styles_xml)

        for idx, (_, df) in enumerate(sheets, start=1):
            rows_xml = []
            hdr_cells = []
            for c_i, col in enumerate(df.columns, start=1):
                ref = f"{col_letter(c_i)}1"
                hdr_cells.append(f'<c r="{ref}" t="inlineStr" s="1"><is><t>{escape(str(col))}</t></is></c>')
            rows_xml.append(f'<row r="1">{"".join(hdr_cells)}</row>')

            for r_i, tup in enumerate(df.itertuples(index=False, name=None), start=2):
                cells = []
                for c_i, val in enumerate(tup, start=1):
                    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))) or pd.isna(val):
                        continue
                    ref = f"{col_letter(c_i)}{r_i}"
                    if isinstance(val, (bool, np.bool_)):
                        cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{str(bool(val))}</t></is></c>')
                    elif isinstance(val, (int, np.integer)):
                        cells.append(f'<c r="{ref}"><v>{int(val)}</v></c>')
                    elif isinstance(val, (float, np.floating)):
                        cells.append(f'<c r="{ref}"><v>{float(val):.8g}</v></c>')
                    else:
                        cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{escape(str(val))}</t></is></c>')
                rows_xml.append(f'<row r="{r_i}">{"".join(cells)}</row>')

            sheet_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
                f'<worksheet xmlns="{ns_main}">'
                '<sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews>'
                f'<sheetData>{"".join(rows_xml)}</sheetData>'
                "</worksheet>"
            )
            zf.writestr(f"xl/worksheets/sheet{idx}.xml", sheet_xml)


def validate_xlsx(xlsx_path: Path, expected_sheets: int) -> None:
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        xml_files = [n for n in zf.namelist() if n.endswith(".xml") or n.endswith(".rels")]
        for xf in xml_files:
            ET.fromstring(zf.read(xf))
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        names = [s.attrib["name"] for s in wb.findall(".//m:sheet", ns)]
        assert len(names) == expected_sheets, f"Expected {expected_sheets} sheets, got {len(names)}"
        assert len(set(names)) == len(names), f"Duplicate sheet names: {names}"
        print(f"Verified {xlsx_path.name}: {len(names)} sheets, {len(xml_files)} valid XML parts, size = {xlsx_path.stat().st_size / 1e3:.1f} KB")


def build_all():
    # --- Main Figures 1-5 (trimmed) ---
    f1a = pd.read_csv(CT_TBL / "ct1_76yr_annual_atlas.csv")
    f1b = pd.read_csv(CT_TBL / "ct1_wavelet_2d_grid.csv")
    f1b = f1b[f1b["disease"].isin(["Pertussis", "Diphtheria"])].reset_index(drop=True)
    f1c = f1a[f1a["disease"].isin(["Pertussis", "Measles", "ECM", "Diphtheria", "Polio"])][
        ["disease", "year", "cases", "R1", "R_corr"]
    ].reset_index(drop=True)

    f2a = pd.read_csv(CT_TBL / "ct2_76yr_causal_ews.csv")
    f2a_sub = f2a[f2a["end_year"] >= 1980][
        ["disease", "end_year", "ann_mean", "ar1_spearman", "ar1_pearson", "reddening", "composite_ews", "slope5_ews"]
    ].reset_index(drop=True)
    f2b_mv = f2a_sub[(f2a_sub["ann_mean"] >= 1000) & (f2a_sub["ann_mean"] <= 10000)].reset_index(drop=True)
    f2b_null = pd.read_csv(CT_TBL / "ct2_temporal_poisson_thinning_1000.csv")
    f2c = pd.read_csv(CT_TBL / "ct2_roc_curves.csv")
    f2c = f2c[f2c["benchmark"].isin(["Matched_Volume_1k_10k", "Strictly_PreSurge_vs_MatchedElim"])].reset_index(drop=True)
    f2c_auc = pd.read_csv(CT_TBL / "ct2_roc_auc_benchmark.csv")
    f2d = pd.read_csv(CT_TBL / "ct2_episode_kendall_surrogate.csv")

    f3ab = pd.read_csv(CT_TBL / "ct3_46yr_spatial_ews.csv")
    f3a_net = pd.read_csv(CT_TBL / "ct9_spatial_network_bootstrap_and_nulls.csv")
    f3a_net = f3a_net[
        (f3a_net["version"] == "strict")
        & (f3a_net["definition"].isin(["active_sigma12", "fixed_panel_zero0"]))
    ].reset_index(drop=True)
    f3c = pd.read_csv(SP_TBL / "spec2_era_synchrony_boot.csv")
    f3c = f3c[
        f3c["disease"].isin(["Pertussis", "Mumps", "Hepatitis A", "Measles", "Rubella"])
        & f3c["era"].isin(["2015-2019", "2020-2022", "2023-2025"])
    ].reset_index(drop=True)
    f3c_thin = pd.read_csv(SP_TBL / "spec2_poisson_thinning_null_1000.csv")
    f3c_age = pd.read_csv(SP_TBL / "spec1_age_spectrum_rewiring.csv")
    f3c_ox = pd.read_csv(CT_TBL / "ct9_oxcgrt_hysteresis_robustness.csv")
    f3c_ox = f3c_ox[f3c_ox["specification"].isin(["orig_spec3_replicated", "orig_spec3_ratio_free", "orig_spec3_plus_pretrend"])].reset_index(drop=True)
    f3d = pd.read_csv(SP_TBL / "spec3_pertussis_wavefront_31prov.csv")

    f4a = pd.read_csv(CT_TBL / "ct4_asymmetric_transcritical_law.csv")
    f4b = pd.read_csv(CT_TBL / "ct4_76yr_simulated_paths.csv")
    f4c = pd.read_csv(SP_TBL / "spec4_phase_diagram_2d.csv")

    f5a = pd.read_csv(CT_TBL / "ct6_multimodel_surveillance_benchmark.csv")
    f5a_lt = pd.read_csv(STATS_DIR / "audit_d2_operational_leadtime_and_uncertainty.csv")
    f5b = pd.read_csv(CT_TBL / "ct7_multimodel_structural_invariance.csv")

    # --- External Validation & 24-Indicator Meta-EWS sheets (Main Fig. 6a-d) ---
    ext_fig_dir = REV_DIR / "ext_validation/figures"
    ext_ukus = REV_DIR / "ext_validation/results/uk_us_validation"
    meta_dir = REV_DIR / "meta_ews"
    meta_lock = meta_dir / "uk_us_locked_holdout"

    ext_health = pd.read_csv(EXT_NAT / "ext_val_data_health_check.csv")
    ext_iaaft = pd.read_csv(EXT_NAT / "ext_val_episode_kendall_iaaft.csv")
    ext_roc = pd.read_csv(EXT_NAT / "ext_val_roc_auc.csv")
    ext_roc_curves = pd.read_csv(ext_fig_dir / "fig_ext_panel_c_roc_curves.csv")
    ext_xfer = pd.read_csv(EXT_NAT / "ext_val_china_threshold_transfer.csv")
    ext_sub_tr = pd.read_csv(EXT_SUB / "ext_val_spatial_synchrony_trends.csv")
    ext_sub_ser = pd.read_csv(EXT_SUB / "ext_val_spatial_synchrony_all6.csv")

    f6a_scale = pd.read_csv(meta_lock / "elimination_scaling_law_ledger.csv")
    f6b_us_sp = pd.read_csv(ext_ukus / "us_tycho_spatial_synchrony_trends.csv")
    f6c_minimax = pd.read_csv(meta_lock / "three_archive_minimax_summary.csv")
    f6c_us_roc = pd.read_csv(meta_lock / "us_tycho_locked_roc_specA_198.csv")
    f6d_weights = pd.read_csv(meta_dir / "real_regime_dynamic_weights.csv")
    f6d_uk_aud = pd.read_csv(meta_lock / "uk_complete_eligibility_and_scale_audit.csv")
    f6d_uk_m9 = pd.read_csv(ext_ukus / "uk_native_resolution/uk_measles_9region_synchrony_trends.csv")

    main_specs = [
        ("Fig1a_76yr_Atlas", "Fig. 1a", f1a, "76-year (1950-2025) national annual cases, incidence, CBR, TFR across 6 continuous pathogens"),
        ("Fig1b_Wavelets", "Fig. 1b", f1b, "Continuous Morlet wavelet 2D power spectra for Pertussis and Diphtheria (1950-2025)"),
        ("Fig1c_Seasonal_R1", "Fig. 1c", f1c, "76-year annual seasonal concentration (R1, R_corr) trajectories"),
        ("Fig2a_Causal_AR1", "Fig. 2a", f2a_sub, "60-month trailing-window Spearman AR(1) and spectral reddening (1980-2025)"),
        ("Fig2b_Matched_Vol", "Fig. 2b", f2b_mv, "Volume-matched (1,000-10,000 cases/yr) suppression windows across pathogens"),
        ("Fig2b_Thinning_Null", "Fig. 2b", f2b_null, "1,000-replicate temporal binomial-thinning null benchmark summary"),
        ("Fig2c_ROC_Curves", "Fig. 2c", f2c, "ROC curve coordinates (FPR, TPR) for Matched-Volume and Strictly Pre-Surge benchmarks"),
        ("Fig2c_AUC_Summary", "Fig. 2c", f2c_auc, "ROC/AUC summary with 1,000 stratified bootstrap 95% CIs"),
        ("Fig2d_Episode_Tau", "Fig. 2d", f2d, "Episode-level Kendall tau trends and 500-rep IAAFT surrogate P values"),
        ("Fig3a_b_Spatial_46yr", "Fig. 3a-b", f3ab, "46-year (1984-2025) 31-province rolling spatial synchrony and fadeout front"),
        ("Fig3a_Spatial_NetBoot", "Fig. 3a / Table 1", f3a_net, "[ADDED v2] Strict active & fixed balanced-panel spatial synchrony Kendall tau and 1,000-rep province network bootstraps"),
        ("Fig3c_Stress_Test", "Fig. 3c", f3c, "2020-2025 Hep B-adjusted provincial growth synchrony with bootstrap 95% CIs"),
        ("Fig3c_Thinning_Nulls", "Fig. 3c", f3c_thin, "[ADDED v2] 1,000-replicate provincial binomial-thinning nulls (Pertussis, Mumps, Rubella, Measles, Hep A)"),
        ("Fig3c_Age_Rewiring", "Fig. 3c", f3c_age, "[ADDED v2] 2015-2025 national age-spectrum shifts and Jensen-Shannon divergence (JSD)"),
        ("Fig3c_OxCGRT_Audit", "Fig. 3c / Table 1", f3c_ox, "[ADDED v2] Eight-pathogen provincial OxCGRT stringency regressions (OLS, HC3, 2,000 permutations, jackknife)"),
        ("Fig3d_Wavefront_31p", "Fig. 3d", f3d, "31-province 2023-2025 Pertussis East-to-West continental wavefront timing"),
        ("Fig4a_Transcritical", "Fig. 4a", f4a, "Strictly subcritical analytical (R_eff < 1) and discrete-time calibrated 31-province stochastic sweep"),
        ("Fig4b_76yr_Sim", "Fig. 4b", f4b, "Continuous 76-year 31-province stochastic simulation trajectories (Paths A, B, C)"),
        ("Fig4c_2D_Phase_Grid", "Fig. 4c", f4c, "2D perturbation phase diagram across 4,056 continental runs (Delta R vs R_eff,0 and omega)"),
        ("Fig5a_Surv_Bench", "Fig. 5a", f5a, "Multi-model surveillance comparison and prospective fusion ROC/AUC benchmark"),
        ("Fig5a_LeadTime_Audit", "Fig. 5a / Note 10", f5a_lt, "[ADDED v2] Zero-look-ahead operational vs retrospective pertussis lead times and block-bootstrap uncertainty"),
        ("Fig5b_Struct_Robust", "Fig. 5b", f5b, "Four-model structural robustness sweep (M1-M4) across R_eff in [0.10, 1.00]"),
        ("Fig6a_PopScale_Law", "Fig. 6a / T29b", f6a_scale, "[ADDED v3] Main Fig. 6a: 15-episode cross-continental population-scale law (12/12 large-pop vs <200/yr sparse inversion)"),
        ("Fig6a_GlobalID2_Health", "Fig. 6a / T20", ext_health, "GlobalID2 external validation: 17 national series across 9 countries & <200/yr detectability audit"),
        ("Fig6b_US_51State_Spatial", "Fig. 6b / T25a", f6b_us_sp, "[ADDED v3] Main Fig. 6b: US Project Tycho century 51-state pre-pandemic bidirectional spatial synchrony & 1,000-rep bootstraps"),
        ("Fig6b_GlobalID2_Subnat_Tr", "Fig. 6b / T24", ext_sub_tr, "Main Fig. 6b: GlobalID2 6-country subnational spatial synchrony trends & 1,000-rep network bootstraps"),
        ("Fig6b_GlobalID2_Subnat_Ser", "Fig. 6b / T24", ext_sub_ser, "GlobalID2 6-country rolling 5-year subnational spatial synchrony trajectories"),
        ("Fig6c_3Archive_Minimax", "Fig. 6c / T29a", f6c_minimax, "[ADDED v3] Main Fig. 6c: 24-indicator & pure-synthetic zero-shot meta-learning two-regime duality & 3-archive Minimax summary"),
        ("Fig6c_US_Locked_ROC", "Fig. 6c / T27", f6c_us_roc, "[ADDED v3] Main Fig. 6c: Timestamp-locked US Project Tycho blind ROC/AUC & China frozen-threshold transfer (78.4-79.1% vs 50.9%)"),
        ("Fig6c_GlobalID2_IAAFT", "Fig. 6 / T21", ext_iaaft, "GlobalID2 14 episodes Kendall tau & 500-rep IAAFT / Holm / BH-FDR"),
        ("Fig6c_GlobalID2_ROC_Curves", "Fig. 6 / T22", ext_roc_curves, "GlobalID2 cross-country ROC curve coordinates (FPR, TPR)"),
        ("Fig6c_GlobalID2_ROC_AUC", "Fig. 6 / T22", ext_roc, "GlobalID2 cross-country ROC/AUC summary across raw and per-capita strata"),
        ("Fig6c_GlobalID2_Transfer", "Fig. 6 / T22", ext_xfer, "GlobalID2 zero-recalibration transfer of frozen China pre-2004 10% FPR thresholds"),
        ("Fig6d_Sim2Real_Weights", "Fig. 6d / T28", f6d_weights, "[ADDED v3] Main Fig. 6d: Sim-to-real variance sign inversion & epiFFORMA regime dynamic weights"),
        ("Fig6d_UK_Native_Audit", "Fig. 6d / T26a", f6d_uk_aud, "[ADDED v3] Main Fig. 6d: UK UKHSA/NOIDs eligibility audit (0/3 monthly >=48 mo) & native quarterly pertussis scale audit"),
        ("Fig6d_UK_Measles_9Reg", "Fig. 6d / T26c", f6d_uk_m9, "[ADDED v3] Main Fig. 6d: UKHSA 9-region weekly measles spatial synchrony trends (post-2024 decoupling P_boot=0.032 vs pre-2026 P=0.318)"),
    ]

    readme_main = pd.DataFrame([
        dict(Sheet_Name=name, Figure_Panel=panel, Rows=len(df), Columns=len(df.columns), Description=desc)
        for name, panel, df, desc in main_specs
    ])
    all_main = [("README_Index", readme_main)] + [(name, df) for name, _, df, _ in main_specs]

    for name, df in all_main:
        df.to_csv(CSV_MAIN / f"Source_Data_v2_{name}.csv", index=False)
    main_xlsx = OUT_DIR / "Source_Data_v2.xlsx"
    write_xlsx(all_main, main_xlsx)
    validate_xlsx(main_xlsx, len(all_main))

    # --- Companion SI Source Data for Migrated Policy Projections (Supplementary Note 8) ---
    n8_ctrl = pd.read_csv(SP_TBL / "spec4_control_experiments.csv")
    n8_pert = pd.read_csv(CT_TBL / "ct7_pertussis_2025_2035_multimodel.csv")
    n8_mr = pd.read_csv(CT_TBL / "ct7_measles_elimination_2025_2035_multimodel.csv")

    si_specs = [
        ("Note8_Control_Win", "SI Note 8 / Fig S6d", n8_ctrl, "Migrated from former Fig. 4d: Fixed 20% susceptible-reduction vaccination control experiments (n = 80 ensembles)"),
        ("Note8_Pertussis_2035", "SI Note 8 / T10b", n8_pert, "Migrated from former Fig. 5c: China pertussis 2025-2035 three-model ensemble (M1-M3 + LOP consensus)"),
        ("Note8_Measles_2035", "SI Note 8 / T10c", n8_mr, "Migrated from former Fig. 5d: Post-desynchronization measles/rubella 2026-2035 three-model ensemble (M1, M2, M4 + LOP)"),
    ]
    readme_si = pd.DataFrame([
        dict(Sheet_Name=name, SI_Location=loc, Rows=len(df), Columns=len(df.columns), Description=desc)
        for name, loc, df, desc in si_specs
    ])
    all_si = [("README_Index", readme_si)] + [(name, df) for name, _, df, _ in si_specs]

    for name, df in all_si:
        df.to_csv(CSV_SI / f"SI_Note8_{name}.csv", index=False)
    si_xlsx = OUT_DIR / "SI_Source_Data_Note8_Policy.xlsx"
    write_xlsx(all_si, si_xlsx)
    validate_xlsx(si_xlsx, len(all_si))


if __name__ == "__main__":
    build_all()
