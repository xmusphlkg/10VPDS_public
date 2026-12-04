"""
Common utilities, strict YAML column-mapping validation (no guessing),
MMWR/ISO week-to-calendar-month conversion (with explicit Week-53 handling),
and CSV/XLS/XLSX reading (including a zero-dependency stdlib .xlsx fallback).
"""

from __future__ import annotations

import datetime as dt
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


STANDARD_COLUMNS = [
    "country",
    "disease",
    "year",
    "month",
    "cases",
    "region",
    "population",
    "split_year",
    "source_system",
]

MONTH_NAME_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


class ColumnMappingError(ValueError):
    """Raised when a configured source column is missing; loaders NEVER guess columns."""


def require_column(
    df: pd.DataFrame,
    col_name: Optional[str],
    logical_field: str,
    source_key: str,
    file_path: Path,
) -> str:
    """Strictly verify that a configured column name exists verbatim in df.columns."""
    if col_name is None or str(col_name).strip() == "":
        raise ColumnMappingError(
            f"[{source_key}] Required logical field '{logical_field}' is not configured in config.yaml "
            f"(file: {file_path}). Actual columns in file: {list(df.columns)}. "
            f"Set `sources.{source_key}.column_map.{logical_field}` explicitly in config.yaml."
        )
    if col_name not in df.columns:
        raise ColumnMappingError(
            f"[{source_key}] Configured column '{col_name}' for logical field '{logical_field}' "
            f"was NOT found in {file_path}.\n"
            f"  Actual columns present: {list(df.columns)}\n"
            f"  Action: Update `sources.{source_key}.column_map.{logical_field}` in config.yaml "
            f"(this pipeline never guesses column names)."
        )
    return col_name


def optional_column(
    df: pd.DataFrame,
    col_name: Optional[str],
    logical_field: str,
    source_key: str,
    file_path: Path,
) -> Optional[str]:
    """If configured (non-null), strictly verify column exists; if null, return None."""
    if col_name is None or str(col_name).strip() == "":
        return None
    return require_column(df, col_name, logical_field, source_key, file_path)


def _col_letters_to_idx(letters: str) -> int:
    idx = 0
    for ch in letters:
        if "A" <= ch <= "Z":
            idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _read_xlsx_stdlib(path: Path, sheet_name: Optional[Any] = None, skiprows: int = 0) -> pd.DataFrame:
    """Minimal zero-dependency .xlsx reader using stdlib zipfile + ElementTree."""
    ns_main = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    ns_rel = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
    with zipfile.ZipFile(path, "r") as zf:
        shared_strings: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root_ss = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root_ss.findall(f"{ns_main}si"):
                parts = [t.text or "" for t in si.iter(f"{ns_main}t")]
                shared_strings.append("".join(parts))

        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        sheets = wb_root.findall(f".//{ns_main}sheet")
        rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rel_map = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels_root}

        target_sheet = None
        if sheet_name is None:
            target_sheet = sheets[0]
        elif isinstance(sheet_name, int):
            target_sheet = sheets[sheet_name]
        else:
            for sh in sheets:
                if sh.attrib.get("name") == str(sheet_name):
                    target_sheet = sh
                    break
            if target_sheet is None:
                avail = [sh.attrib.get("name") for sh in sheets]
                raise ValueError(f"Sheet '{sheet_name}' not found in {path}. Available sheets: {avail}")

        rid = target_sheet.attrib[f"{ns_rel}id"]
        target = rel_map[rid].lstrip("/")
        if not target.startswith("xl/"):
            target = "xl/" + target

        sh_root = ET.fromstring(zf.read(target))
        rows_raw: List[List[Any]] = []
        max_col = 0
        for row_el in sh_root.findall(f".//{ns_main}sheetData/{ns_main}row"):
            row_dict: Dict[int, Any] = {}
            for c_el in row_el.findall(f"{ns_main}c"):
                ref = c_el.attrib.get("r", "")
                letters = "".join(ch for ch in ref if ch.isalpha())
                c_idx = _col_letters_to_idx(letters) if letters else len(row_dict)
                c_type = c_el.attrib.get("t", "")
                val: Any = None
                if c_type == "inlineStr":
                    val = "".join(t.text or "" for t in c_el.iter(f"{ns_main}t"))
                else:
                    v_el = c_el.find(f"{ns_main}v")
                    if v_el is not None and v_el.text is not None:
                        if c_type == "s":
                            val = shared_strings[int(v_el.text)]
                        elif c_type == "b":
                            val = v_el.text == "1"
                        else:
                            val = v_el.text
                row_dict[c_idx] = val
                if c_idx + 1 > max_col:
                    max_col = c_idx + 1
            if row_dict:
                rows_raw.append([row_dict.get(i, None) for i in range(max_col)])

    if skiprows > 0:
        rows_raw = rows_raw[skiprows:]
    if not rows_raw:
        return pd.DataFrame()
    width = max(len(r) for r in rows_raw)
    rows_padded = [r + [None] * (width - len(r)) for r in rows_raw]
    header = [str(c).strip() if c is not None else f"Unnamed_{i}" for i, c in enumerate(rows_padded[0])]
    return pd.DataFrame(rows_padded[1:], columns=header)


def read_tabular_file(path: Path, sheet_name: Optional[Any] = None, skiprows: int = 0) -> pd.DataFrame:
    """Read CSV, TSV, XLS, or XLSX with UTF-8 BOM handling and stdlib .xlsx fallback."""
    if not path.exists():
        raise FileNotFoundError(f"Input surveillance file not found: {path}")
    suf = path.suffix.lower()
    if suf in (".csv", ".txt"):
        return pd.read_csv(path, encoding="utf-8-sig", skiprows=skiprows)
    if suf == ".tsv":
        return pd.read_csv(path, sep="\t", encoding="utf-8-sig", skiprows=skiprows)
    if suf == ".xls":
        return pd.read_excel(path, sheet_name=0 if sheet_name is None else sheet_name, skiprows=skiprows, engine="xlrd")
    if suf == ".xlsx":
        try:
            import openpyxl  # noqa: F401
            return pd.read_excel(path, sheet_name=0 if sheet_name is None else sheet_name, skiprows=skiprows, engine="openpyxl")
        except ImportError:
            return _read_xlsx_stdlib(path, sheet_name=sheet_name, skiprows=skiprows)
    raise ValueError(f"Unsupported file format '{suf}' for {path}. Supported: .csv, .tsv, .xls, .xlsx")


def mmwr_week_to_year_month(years: np.ndarray, weeks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Convert CDC MMWR (year, week) to unambiguous calendar (year, month) using the
    week midpoint Wednesday (Sun-Sat week where Week 1 contains Jan 4).
    Handles Week 53 explicitly: valid 53-week years map via exact midpoint; rare archival
    Week 53 in 52-week years maps to December of `year` and increments `n_w53_adjusted`.
    """
    out_y = np.empty(len(years), dtype=int)
    out_m = np.empty(len(years), dtype=int)
    n_w53_adjusted = 0
    for i, (yr_raw, wk_raw) in enumerate(zip(years, weeks)):
        yr = int(yr_raw)
        wk = int(wk_raw)
        if wk < 1 or wk > 53:
            raise ValueError(f"Invalid MMWR week number: year={yr}, week={wk} (must be 1..53).")
        jan4 = dt.date(yr, 1, 4)
        # Python weekday(): Mon=0..Sun=6 -> (weekday()+1)%7 gives days since Sunday
        week1_sun = jan4 - dt.timedelta(days=(jan4.weekday() + 1) % 7)
        # Check if year actually has 53 MMWR weeks (next year's week1_sun minus this year's)
        next_jan4 = dt.date(yr + 1, 1, 4)
        next_w1_sun = next_jan4 - dt.timedelta(days=(next_jan4.weekday() + 1) % 7)
        n_weeks_yr = (next_w1_sun - week1_sun).days // 7
        if wk == 53 and n_weeks_yr < 53:
            out_y[i] = yr
            out_m[i] = 12
            n_w53_adjusted += 1
        else:
            midpoint_wed = week1_sun + dt.timedelta(days=7 * (wk - 1) + 3)
            out_y[i] = midpoint_wed.year
            out_m[i] = midpoint_wed.month
    return out_y, out_m, n_w53_adjusted


def iso_week_to_year_month(years: np.ndarray, weeks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Convert ISO-8601 (year, week) to unambiguous calendar (year, month) using the
    week midpoint Thursday (Mon-Sun week where Week 1 contains Jan 4).
    Handles Week 53 explicitly.
    """
    out_y = np.empty(len(years), dtype=int)
    out_m = np.empty(len(years), dtype=int)
    n_w53_adjusted = 0
    for i, (yr_raw, wk_raw) in enumerate(zip(years, weeks)):
        yr = int(yr_raw)
        wk = int(wk_raw)
        if wk < 1 or wk > 53:
            raise ValueError(f"Invalid ISO week number: year={yr}, week={wk} (must be 1..53).")
        max_iso_wk = dt.date(yr, 12, 28).isocalendar()[1]
        if wk == 53 and max_iso_wk < 53:
            out_y[i] = yr
            out_m[i] = 12
            n_w53_adjusted += 1
        else:
            midpoint_thu = dt.date.fromisocalendar(yr, wk, 4)
            out_y[i] = midpoint_thu.year
            out_m[i] = midpoint_thu.month
    return out_y, out_m, n_w53_adjusted


def parse_month_values(series: pd.Series, source_key: str) -> pd.Series:
    """Parse numeric 1..12 or English month names; fail loudly on unknown values."""
    out = np.empty(len(series), dtype=int)
    for i, raw in enumerate(series):
        if pd.isna(raw):
            raise ValueError(f"[{source_key}] Encountered NaN in month column at row {i}.")
        s = str(raw).strip()
        try:
            m_int = int(float(s))
            if 1 <= m_int <= 12:
                out[i] = m_int
                continue
        except ValueError:
            pass
        key = s.lower()
        if key in MONTH_NAME_MAP:
            out[i] = MONTH_NAME_MAP[key]
            continue
        raise ValueError(
            f"[{source_key}] Unrecognized month value '{raw}' at row {i}. "
            f"Expected integer 1..12 or English month name/abbreviation."
        )
    return pd.Series(out, index=series.index, dtype=int)


def parse_case_counts(series: pd.Series, dash_as_zero: bool = True) -> Tuple[pd.Series, int]:
    """Parse numeric case counts (handling thousands commas and optional '-' -> 0 markers)."""
    s_str = series.astype(str).str.strip().str.replace(",", "", regex=False)
    dash_mask = s_str.isin(["-", "–", "—", ""])
    n_dash = int(dash_mask.sum())
    if dash_as_zero:
        s_str = s_str.where(~dash_mask, "0")
    vals = pd.to_numeric(s_str, errors="coerce")
    return vals, n_dash


def standardize_disease_names(
    series: pd.Series,
    disease_map: Optional[Dict[str, str]],
    source_key: str,
) -> pd.Series:
    """Map raw disease names via YAML disease_map; keep only mapped canonical names when map is provided."""
    s_clean = series.astype(str).str.strip()
    if not disease_map:
        return s_clean
    # Case-insensitive lookup built strictly from user-configured disease_map
    ci_map = {str(k).strip().lower(): str(v).strip() for k, v in disease_map.items()}
    mapped = s_clean.str.lower().map(ci_map)
    return mapped


def aggregate_and_finalize(
    df_raw_std: pd.DataFrame,
    country: str,
    source_system: str,
    exclude_region_values: Optional[List[str]] = None,
    year_min_inclusive: Optional[int] = None,
    year_max_inclusive: Optional[int] = None,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], dict]:
    """
    Aggregate standardized monthly rows to:
      1) National monthly series (`country, disease, year, month, cases, population, source_system`)
      2) Optional subnational monthly series (`..., region, ...`) if `region` is populated.
    Strictly filters configured summary rows (e.g., 'UNITED STATES', 'TOTAL') to prevent double-counting.
    """
    df = df_raw_std.copy()
    df = df.dropna(subset=["disease", "year", "month", "cases"])
    df["year"] = df["year"].astype(int)
    df["month"] = df["month"].astype(int)
    df["cases"] = df["cases"].astype(float)
    df["country"] = country

    if year_min_inclusive is not None:
        df = df[df["year"] >= int(year_min_inclusive)]
    if year_max_inclusive is not None:
        df = df[df["year"] <= int(year_max_inclusive)]

    has_region = "region" in df.columns and df["region"].notna().any() and (df["region"].astype(str).str.strip() != "").any()
    n_excluded_summary = 0
    df_regional = None

    if has_region:
        df["region"] = df["region"].astype(str).str.strip()
        if exclude_region_values:
            excl_set = {str(v).strip().lower() for v in exclude_region_values}
            mask_excl = df["region"].str.lower().isin(excl_set)
            n_excluded_summary = int(mask_excl.sum())
            df = df.loc[~mask_excl].copy()
        reg_agg = {"cases": "sum"}
        if "population" in df.columns and df["population"].notna().any():
            reg_agg["population"] = "mean"
        df_regional = (
            df.groupby(["country", "disease", "region", "year", "month"], as_index=False)
            .agg(reg_agg)
            .sort_values(["country", "disease", "region", "year", "month"])
            .reset_index(drop=True)
        )
        if "population" not in df_regional.columns:
            df_regional["population"] = np.nan
        df_regional["source_system"] = source_system

        # Aggregate states/regions to national total
        nat_agg = {"cases": "sum"}
        if df_regional["population"].notna().any():
            nat_agg["population"] = "sum"
        df_nat = (
            df_regional.groupby(["country", "disease", "year", "month"], as_index=False)
            .agg(nat_agg)
            .sort_values(["country", "disease", "year", "month"])
            .reset_index(drop=True)
        )
    else:
        nat_agg = {"cases": "sum"}
        if "population" in df.columns and df["population"].notna().any():
            nat_agg["population"] = "mean"
        df_nat = (
            df.groupby(["country", "disease", "year", "month"], as_index=False)
            .agg(nat_agg)
            .sort_values(["country", "disease", "year", "month"])
            .reset_index(drop=True)
        )

    if "population" not in df_nat.columns:
        df_nat["population"] = np.nan
    df_nat["region"] = ""
    df_nat["source_system"] = source_system

    audit = dict(
        source_system=source_system,
        country=country,
        n_national_rows=int(len(df_nat)),
        n_regional_rows=int(len(df_regional)) if df_regional is not None else 0,
        n_regions=int(df_regional["region"].nunique()) if df_regional is not None and len(df_regional) > 0 else 0,
        n_excluded_summary_rows=n_excluded_summary,
        diseases=",".join(sorted(df_nat["disease"].unique())) if len(df_nat) > 0 else "",
        year_min=int(df_nat["year"].min()) if len(df_nat) > 0 else None,
        year_max=int(df_nat["year"].max()) if len(df_nat) > 0 else None,
    )
    return df_nat, df_regional, audit
