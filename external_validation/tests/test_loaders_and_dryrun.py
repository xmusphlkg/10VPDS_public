#!/usr/bin/env python3
"""
Unit & Integration Tests for External Surveillance Loaders, Strict YAML Mapping,
Mandatory Breakpoint Enforcement, and `--dry-run` Data Health Check ("数据体检").

IMPORTANT: Uses ONLY clearly marked SYNTHETIC format-only fixtures in `tests/fixtures/`
and writes temporary outputs exclusively to an ephemeral TemporaryDirectory (never `results/`).
"""

from __future__ import annotations

import copy
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import pandas as pd
import yaml

EXT_VAL_DIR = Path(__file__).resolve().parent.parent
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
PYTHON_BIN = sys.executable

if str(EXT_VAL_DIR) not in sys.path:
    sys.path.insert(0, str(EXT_VAL_DIR))

from loaders import (
    ColumnMappingError,
    load_all_sources_from_config,
    load_australia_nndss,
    load_japan_idwr,
    load_uk_ukhsa_noids,
    load_us_tycho_nndss,
)
from loaders.common import iso_week_to_year_month, mmwr_week_to_year_month, read_tabular_file
from run_external_validation import episodes_df_from_config, run_data_health_check


def _write_minimal_synthetic_xlsx(path: Path) -> None:
    """Create a valid minimal .xlsx workbook using only stdlib zipfile to test stdlib .xlsx reading."""
    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>'
        '</Types>'
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        '</Relationships>'
    )
    wb = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="PertussisMonthly" sheetId="1" r:id="rId1"/></sheets>'
        '</workbook>'
    )
    wb_rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.xml"/>'
        '</Relationships>'
    )
    strings = ["Year", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    ss_items = "".join(f"<si><t>{s}</t></si>" for s in strings)
    shared_strings = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="{len(strings)}" uniqueCount="{len(strings)}">{ss_items}</sst>'
    )
    cols = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M"]
    row1 = "".join(f'<c r="{cols[i]}1" t="s"><v>{i}</v></c>' for i in range(13))
    vals_2012 = [2012, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]
    row2 = "".join(f'<c r="{cols[i]}2"><v>{vals_2012[i]}</v></c>' for i in range(13))
    sheet1 = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData><row r="1">{row1}</row><row r="2">{row2}</row></sheetData>'
        '</worksheet>'
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("xl/workbook.xml", wb)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        zf.writestr("xl/sharedStrings.xml", shared_strings)
        zf.writestr("xl/worksheets/sheet1.xml", sheet1)


class TestExternalLoadersAndDryRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(EXT_VAL_DIR / "config.yaml", "r", encoding="utf-8") as fh:
            cls.base_cfg = yaml.safe_load(fh)

    def test_01_week53_mmwr_and_iso_conversion(self):
        # 2014 has 53 MMWR weeks (Week 53 midpoint is Dec 31, 2014 -> 2014-12)
        # 2015 has 52 MMWR weeks (archival Week 53 adjusted to 2015-12 with audit counter = 1)
        yrs, mos, n_adj = mmwr_week_to_year_month([2014, 2014, 2015], [1, 53, 53])
        self.assertEqual(list(yrs), [2014, 2014, 2015])
        self.assertEqual(list(mos), [1, 12, 12])
        self.assertEqual(n_adj, 1)

        # 2015 has 53 ISO weeks (ISO 2015-W53-4 is 2015-12-31 -> 2015-12)
        # 2014 has 52 ISO weeks (archival Week 53 adjusted to 2014-12 with audit counter = 1)
        iy, im, i_adj = iso_week_to_year_month([2015, 2014], [53, 53])
        self.assertEqual(list(iy), [2015, 2014])
        self.assertEqual(list(im), [12, 12])
        self.assertEqual(i_adj, 1)

    def test_02_us_tycho_and_nndss_stitch_no_double_counting(self):
        cfg = copy.deepcopy(self.base_cfg)
        cfg["sources"]["us_tycho"]["enabled"] = True
        cfg["sources"]["us_tycho"]["path"] = str(FIXTURES_DIR / "SYNTHETIC_us_tycho_weekly.csv")
        cfg["sources"]["us_nndss"]["enabled"] = True
        cfg["sources"]["us_nndss"]["path"] = str(FIXTURES_DIR / "SYNTHETIC_us_nndss_weekly.csv")

        df_nat, df_reg, df_audit = load_all_sources_from_config(cfg, EXT_VAL_DIR, only_sources=["us_tycho", "us_nndss"])
        # Verify 'UNITED STATES' and 'US RESIDENTS' summary rows were excluded (no double-counting)
        p_2014_01 = df_nat[(df_nat.disease == "Pertussis") & (df_nat.year == 2014) & (df_nat.month == 1)]["cases"].iloc[0]
        self.assertAlmostEqual(p_2014_01, 75.0)  # 45 (CA) + 30 (NY), NOT 150
        p_2014_12 = df_nat[(df_nat.disease == "Pertussis") & (df_nat.year == 2014) & (df_nat.month == 12)]["cases"].iloc[0]
        self.assertAlmostEqual(p_2014_12, 90.0)  # W52 (50+25) + W53 (10+5)
        p_2015_01 = df_nat[(df_nat.disease == "Pertussis") & (df_nat.year == 2015) & (df_nat.month == 1)]["cases"].iloc[0]
        self.assertAlmostEqual(p_2015_01, 40.0)  # 40 (CA) + 0 ('-' in NY), NOT 80
        # Verify frozen split_year=[1997, 2015] attached
        self.assertEqual(df_nat[df_nat.disease == "Pertussis"]["split_year"].iloc[0], "1997;2015")
        self.assertEqual(set(df_reg["region"].unique()), {"CA", "NY"})
        self.assertEqual(len(df_audit), 2)

    def test_03_uk_ukhsa_wide_csv_and_xlsx_plus_noids_weekly(self):
        src_wide = copy.deepcopy(self.base_cfg["sources"]["uk_ukhsa_monthly"])
        src_wide["path"] = str(FIXTURES_DIR / "SYNTHETIC_uk_ukhsa_monthly_wide.csv")
        df_nat, df_reg, _ = load_uk_ukhsa_noids("uk_ukhsa_monthly", src_wide, EXT_VAL_DIR)
        self.assertEqual(len(df_nat), 24)
        self.assertAlmostEqual(df_nat[df_nat.year == 2011]["cases"].sum(), 1860.0)
        self.assertIsNone(df_reg)

        # Test stdlib .xlsx fallback reader on UK wide format
        with tempfile.TemporaryDirectory() as tmpd:
            xlsx_p = Path(tmpd) / "SYNTHETIC_uk_ukhsa.xlsx"
            _write_minimal_synthetic_xlsx(xlsx_p)
            src_xl = copy.deepcopy(src_wide)
            src_xl["path"] = str(xlsx_p)
            src_xl["sheet_name"] = "PertussisMonthly"
            df_xl, _, _ = load_uk_ukhsa_noids("uk_ukhsa_monthly", src_xl, EXT_VAL_DIR)
            self.assertEqual(len(df_xl), 12)
            self.assertAlmostEqual(df_xl["cases"].sum(), 780.0)

        # Test UK NOIDs weekly (including Week 53 & England and Wales exclusion)
        src_noids = copy.deepcopy(self.base_cfg["sources"]["uk_noids_weekly"])
        src_noids["path"] = str(FIXTURES_DIR / "SYNTHETIC_uk_noids_weekly.csv")
        df_n, df_nr, _ = load_uk_ukhsa_noids("uk_noids_weekly", src_noids, EXT_VAL_DIR)
        p_jan = df_n[(df_n.disease == "Pertussis") & (df_n.month == 1)]["cases"].iloc[0]
        p_dec = df_n[(df_n.disease == "Pertussis") & (df_n.month == 12)]["cases"].iloc[0]
        self.assertAlmostEqual(p_jan, 25.0)
        self.assertAlmostEqual(p_dec, 32.0)  # ISO 2015-W53
        self.assertEqual(set(df_nr["region"].unique()), {"London", "North West"})

    def test_04_australia_nndss_monthly_loader(self):
        src_aus = copy.deepcopy(self.base_cfg["sources"]["australia_nndss"])
        src_aus["path"] = str(FIXTURES_DIR / "SYNTHETIC_aus_nndss_monthly.csv")
        df_nat, df_reg, audit = load_australia_nndss("australia_nndss", src_aus, EXT_VAL_DIR)
        p_jan = df_nat[(df_nat.disease == "Pertussis") & (df_nat.month == 1)]["cases"].iloc[0]
        self.assertAlmostEqual(p_jan, 430.0)  # NSW 250 + VIC 180, excluding Australia summary
        self.assertEqual(audit["n_excluded_summary_rows"], 1)
        self.assertEqual(set(df_reg["region"].unique()), {"NSW", "VIC"})

    def test_05_japan_idwr_weekly_and_mandatory_split_2018(self):
        cfg = copy.deepcopy(self.base_cfg)
        cfg["sources"]["japan_idwr"]["enabled"] = True
        cfg["sources"]["japan_idwr"]["path"] = str(FIXTURES_DIR / "SYNTHETIC_jpn_idwr_weekly.csv")
        df_nat, df_reg, _ = load_all_sources_from_config(cfg, EXT_VAL_DIR, only_sources=["japan_idwr"])
        # Verify Japanese disease names mapped & 全国 excluded
        p_2017 = df_nat[(df_nat.disease == "Pertussis") & (df_nat.year == 2017)]["cases"].iloc[0]
        p_2018 = df_nat[(df_nat.disease == "Pertussis") & (df_nat.year == 2018)]["cases"].iloc[0]
        self.assertAlmostEqual(p_2017, 20.0)
        self.assertAlmostEqual(p_2018, 95.0)
        self.assertEqual(df_nat[df_nat.disease == "Pertussis"]["split_year"].iloc[0], "2018")
        self.assertEqual(set(df_reg["region"].unique()), {"Tokyo", "Osaka"})

        # Verify mandatory split_year=2018 enforcement fails loudly if someone strips split_year
        df_broken = df_nat.copy()
        df_broken["split_year"] = ""
        with self.assertRaises(ValueError) as ctx:
            run_data_health_check(df_broken, df_reg, episodes_df_from_config(cfg), cfg=cfg)
        self.assertIn("MANDATORY BREAKPOINT VIOLATION", str(ctx.exception))
        self.assertIn("2018", str(ctx.exception))

    def test_06_strict_no_column_guessing_and_yaml_override(self):
        with tempfile.TemporaryDirectory() as tmpd:
            bad_csv = Path(tmpd) / "SYNTHETIC_renamed_cols.csv"
            pd.DataFrame({"Yr": [2008], "Mo": ["Jan"], "Cond": ["Pertussis"], "Count": [500]}).to_csv(bad_csv, index=False)
            src = copy.deepcopy(self.base_cfg["sources"]["australia_nndss"])
            src["path"] = str(bad_csv)
            src["column_map"]["region"] = None
            # Must raise explicit ColumnMappingError listing actual columns rather than guessing
            with self.assertRaises(ColumnMappingError) as ctx:
                load_australia_nndss("australia_nndss", src, EXT_VAL_DIR)
            msg = str(ctx.exception)
            self.assertIn("Actual columns present", msg)
            self.assertIn("never guesses", msg)

            # Once mapped explicitly in YAML config, succeeds cleanly
            src["column_map"].update({"disease": "Cond", "year": "Yr", "month": "Mo", "cases": "Count"})
            df_ok, _, _ = load_australia_nndss("australia_nndss", src, EXT_VAL_DIR)
            self.assertEqual(len(df_ok), 1)
            self.assertAlmostEqual(df_ok["cases"].iloc[0], 500.0)

    def test_07_end_to_end_dry_run_health_check_and_who_reconciliation(self):
        with tempfile.TemporaryDirectory() as tmpd:
            tmp_path = Path(tmpd)
            cfg = copy.deepcopy(self.base_cfg)
            # Enable synthetic fixtures across all 4 countries (UK monthly wide, US Tycho+NNDSS, Aus, Japan)
            cfg["sources"]["us_tycho"]["enabled"] = True
            cfg["sources"]["us_tycho"]["path"] = str(FIXTURES_DIR / "SYNTHETIC_us_tycho_weekly.csv")
            cfg["sources"]["us_nndss"]["enabled"] = True
            cfg["sources"]["us_nndss"]["path"] = str(FIXTURES_DIR / "SYNTHETIC_us_nndss_weekly.csv")
            cfg["sources"]["uk_ukhsa_monthly"]["enabled"] = True
            cfg["sources"]["uk_ukhsa_monthly"]["path"] = str(FIXTURES_DIR / "SYNTHETIC_uk_ukhsa_monthly_wide.csv")
            cfg["sources"]["australia_nndss"]["enabled"] = True
            cfg["sources"]["australia_nndss"]["path"] = str(FIXTURES_DIR / "SYNTHETIC_aus_nndss_monthly.csv")
            cfg["sources"]["japan_idwr"]["enabled"] = True
            cfg["sources"]["japan_idwr"]["path"] = str(FIXTURES_DIR / "SYNTHETIC_jpn_idwr_weekly.csv")
            cfg["reference_annual_totals"]["enabled"] = True
            cfg["reference_annual_totals"]["path"] = str(FIXTURES_DIR / "SYNTHETIC_who_annual_ref.csv")

            tmp_cfg = tmp_path / "SYNTHETIC_config.yaml"
            with open(tmp_cfg, "w", encoding="utf-8") as fh:
                yaml.safe_dump(cfg, fh, sort_keys=False)

            out_dir = tmp_path / "dry_run_out"
            cmd = [
                PYTHON_BIN,
                str(EXT_VAL_DIR / "run_external_validation.py"),
                "--config",
                str(tmp_cfg),
                "--dry-run",
                "--outdir",
                str(out_dir),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, msg=f"STDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout}")

            df_h = pd.read_csv(out_dir / "ext_val_data_health_check.csv")
            df_rec = pd.read_csv(out_dir / "ext_val_annual_reconciliation.csv")
            self.assertTrue((out_dir / "ext_val_episode_readiness.csv").exists())
            self.assertTrue((out_dir / "ext_val_loader_audit.csv").exists())

            # Check missing-month detection (US Pertussis fixture has 2014-01, 2014-12, 2015-01, 2015-12 -> 20 missing months)
            us_p = df_h[(df_h.country == "United States") & (df_h.disease == "Pertussis")].iloc[0]
            self.assertEqual(int(us_p["n_missing_months"]), 20)
            self.assertIn("BELOW_THINNING_BREAKDOWN", str(us_p["detectability_warning"]))

            # Check UK Pertussis WHO reconciliation (2011 exact match 1860 vs 1860 -> 0%; 2012 4920 vs 5500 -> >5% flagged)
            uk_p = df_h[(df_h.country == "United Kingdom") & (df_h.disease == "Pertussis")].iloc[0]
            self.assertEqual(int(uk_p["n_missing_months"]), 0)
            self.assertEqual(int(uk_p["who_ref_overlap_years"]), 2)
            self.assertEqual(int(uk_p["who_ref_years_gt_5pct"]), 1)
            self.assertIn("OK_ABOVE_DETECTABILITY_FLOOR", str(uk_p["detectability_warning"]))
            self.assertEqual(len(df_rec), 2)

            # Confirm dry-run did NOT run heavy IAAFT outputs
            self.assertFalse((out_dir / "ext_val_episode_kendall_iaaft.csv").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
