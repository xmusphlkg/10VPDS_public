"""
Loader for United States Project Tycho (1916-2014 weekly) & CDC NNDSS (2015-2025 weekly).
Supports:
  - Project Tycho Level 1 (`epi_week` = YYYYWW, `state`, `disease`, `number`)
  - Project Tycho Level 2 (`PeriodStartDate`, `Admin1Name`, `ConditionName`, `CountValue`)
  - CDC NNDSS Weekly Tables (`MMWR Year`, `MMWR Week`, `Reporting Area`, `Current week`)
Strictly uses YAML-configured column mappings; never guesses missing columns.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .common import (
    ColumnMappingError,
    aggregate_and_finalize,
    iso_week_to_year_month,
    mmwr_week_to_year_month,
    optional_column,
    parse_case_counts,
    read_tabular_file,
    require_column,
    standardize_disease_names,
)


def load_us_tycho_nndss(
    source_key: str,
    src_cfg: dict,
    base_dir: Path,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], dict]:
    path = Path(src_cfg["path"])
    if not path.is_absolute():
        path = base_dir / path
    df_raw = read_tabular_file(
        path,
        sheet_name=src_cfg.get("sheet_name"),
        skiprows=int(src_cfg.get("skiprows", 0)),
    )
    cmap = src_cfg.get("column_map") or {}
    country = str(src_cfg.get("country", "United States"))
    week_conv = str(src_cfg.get("week_convention", "mmwr")).lower()

    # 1. Disease column or fixed_disease
    col_dis = optional_column(df_raw, cmap.get("disease"), "disease", source_key, path)
    fixed_dis = cmap.get("fixed_disease") or src_cfg.get("fixed_disease")
    if col_dis is not None:
        dis_series = standardize_disease_names(df_raw[col_dis], src_cfg.get("disease_map"), source_key)
    elif fixed_dis:
        dis_series = pd.Series(str(fixed_dis), index=df_raw.index)
    else:
        raise ColumnMappingError(
            f"[{source_key}] Configure either `column_map.disease` or `column_map.fixed_disease` in config.yaml. "
            f"Actual columns: {list(df_raw.columns)}"
        )

    # 2. Temporal columns: exactly one of (date) OR (epi_week) OR (year + week)
    col_date = optional_column(df_raw, cmap.get("date"), "date", source_key, path)
    col_ew = optional_column(df_raw, cmap.get("epi_week"), "epi_week", source_key, path)
    col_yr = optional_column(df_raw, cmap.get("year"), "year", source_key, path)
    col_wk = optional_column(df_raw, cmap.get("week"), "week", source_key, path)

    n_w53_adj = 0
    if col_date is not None:
        dt_ser = pd.to_datetime(df_raw[col_date], errors="raise")
        yrs = dt_ser.dt.year.values.astype(int)
        mos = dt_ser.dt.month.values.astype(int)
    elif col_ew is not None:
        ew_int = pd.to_numeric(df_raw[col_ew], errors="raise").astype(int).values
        raw_y = ew_int // 100
        raw_w = ew_int % 100
        if week_conv == "mmwr":
            yrs, mos, n_w53_adj = mmwr_week_to_year_month(raw_y, raw_w)
        else:
            yrs, mos, n_w53_adj = iso_week_to_year_month(raw_y, raw_w)
    elif col_yr is not None and col_wk is not None:
        raw_y = pd.to_numeric(df_raw[col_yr], errors="raise").astype(int).values
        raw_w = pd.to_numeric(df_raw[col_wk], errors="raise").astype(int).values
        if week_conv == "mmwr":
            yrs, mos, n_w53_adj = mmwr_week_to_year_month(raw_y, raw_w)
        else:
            yrs, mos, n_w53_adj = iso_week_to_year_month(raw_y, raw_w)
    else:
        raise ColumnMappingError(
            f"[{source_key}] Temporal columns not configured. Provide `column_map.epi_week`, "
            f"`column_map.date`, OR both `column_map.year` & `column_map.week` in config.yaml. "
            f"Actual columns: {list(df_raw.columns)}"
        )

    # 3. Cases, optional region, optional population
    col_cases = require_column(df_raw, cmap.get("cases"), "cases", source_key, path)
    cases_ser, n_dash = parse_case_counts(df_raw[col_cases], dash_as_zero=True)

    col_reg = optional_column(df_raw, cmap.get("region"), "region", source_key, path)
    col_pop = optional_column(df_raw, cmap.get("population"), "population", source_key, path)

    std = pd.DataFrame(
        dict(
            disease=dis_series,
            year=yrs,
            month=mos,
            cases=cases_ser,
        )
    )
    if col_reg is not None:
        std["region"] = df_raw[col_reg]
    if col_pop is not None:
        std["population"] = pd.to_numeric(df_raw[col_pop], errors="coerce")

    df_nat, df_reg, audit = aggregate_and_finalize(
        std,
        country=country,
        source_system=source_key,
        exclude_region_values=src_cfg.get("exclude_region_values"),
        year_min_inclusive=src_cfg.get("year_min_inclusive"),
        year_max_inclusive=src_cfg.get("year_max_inclusive"),
    )
    audit["week_convention"] = week_conv
    audit["n_week53_adjusted"] = n_w53_adj
    audit["n_dash_converted_to_zero"] = n_dash
    return df_nat, df_reg, audit
