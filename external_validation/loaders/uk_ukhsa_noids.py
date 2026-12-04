"""
Loader for United Kingdom (England & Wales) surveillance archives:
  1) UKHSA laboratory-confirmed monthly pertussis tables (`wide` Year x Jan..Dec OR `long` year/month/cases)
  2) UKHSA statutory Notifications of Infectious Diseases (NOIDs) weekly CSV/Excel exports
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
    optional_column,
    parse_case_counts,
    parse_month_values,
    read_tabular_file,
    require_column,
    standardize_disease_names,
)


def load_uk_ukhsa_noids(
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
    country = str(src_cfg.get("country", "United Kingdom"))
    subsource = str(src_cfg.get("subsource", "ukhsa_monthly")).lower()

    col_dis = optional_column(df_raw, cmap.get("disease"), "disease", source_key, path)
    fixed_dis = cmap.get("fixed_disease") or src_cfg.get("fixed_disease")
    col_reg = optional_column(df_raw, cmap.get("region"), "region", source_key, path)
    col_pop = optional_column(df_raw, cmap.get("population"), "population", source_key, path)

    n_w53_adj = 0
    n_dash = 0

    if subsource == "ukhsa_monthly":
        layout = str(src_cfg.get("layout", "wide")).lower()
        if layout == "wide":
            col_yr = require_column(df_raw, cmap.get("year"), "year", source_key, path)
            month_cols = cmap.get("month_columns")
            if not month_cols or len(month_cols) != 12:
                raise ColumnMappingError(
                    f"[{source_key}] Wide layout requires `column_map.month_columns` with 12 month column names. "
                    f"Actual columns: {list(df_raw.columns)}"
                )
            for idx_m, mc in enumerate(month_cols, start=1):
                require_column(df_raw, mc, f"month_columns[{idx_m}]", source_key, path)

            id_vars = [col_yr]
            if col_dis is not None:
                id_vars.append(col_dis)
            if col_reg is not None:
                id_vars.append(col_reg)
            if col_pop is not None:
                id_vars.append(col_pop)

            melted = df_raw.melt(id_vars=id_vars, value_vars=list(month_cols), var_name="_month_col", value_name="_cases_raw")
            m_map = {mc: i for i, mc in enumerate(month_cols, start=1)}
            melted["month"] = melted["_month_col"].map(m_map).astype(int)
            melted["year"] = pd.to_numeric(melted[col_yr], errors="coerce")
            melted = melted.dropna(subset=["year"])
            cases_ser, n_dash = parse_case_counts(melted["_cases_raw"], dash_as_zero=False)
            std = pd.DataFrame(
                dict(
                    disease=(
                        standardize_disease_names(melted[col_dis], src_cfg.get("disease_map"), source_key)
                        if col_dis is not None
                        else str(fixed_dis or "Pertussis")
                    ),
                    year=melted["year"].astype(int),
                    month=melted["month"].astype(int),
                    cases=cases_ser,
                )
            )
            if col_reg is not None:
                std["region"] = melted[col_reg]
            if col_pop is not None:
                std["population"] = pd.to_numeric(melted[col_pop], errors="coerce")

        elif layout == "long":
            col_date = optional_column(df_raw, cmap.get("date"), "date", source_key, path)
            if col_date is not None:
                dt_ser = pd.to_datetime(df_raw[col_date], errors="raise")
                yrs, mos = dt_ser.dt.year.astype(int), dt_ser.dt.month.astype(int)
            else:
                col_yr = require_column(df_raw, cmap.get("year"), "year", source_key, path)
                col_mo = require_column(df_raw, cmap.get("month"), "month", source_key, path)
                yrs = pd.to_numeric(df_raw[col_yr], errors="raise").astype(int)
                mos = parse_month_values(df_raw[col_mo], source_key)

            col_cases = require_column(df_raw, cmap.get("cases"), "cases", source_key, path)
            cases_ser, n_dash = parse_case_counts(df_raw[col_cases], dash_as_zero=False)
            std = pd.DataFrame(
                dict(
                    disease=(
                        standardize_disease_names(df_raw[col_dis], src_cfg.get("disease_map"), source_key)
                        if col_dis is not None
                        else str(fixed_dis or "Pertussis")
                    ),
                    year=yrs,
                    month=mos,
                    cases=cases_ser,
                )
            )
            if col_reg is not None:
                std["region"] = df_raw[col_reg]
            if col_pop is not None:
                std["population"] = pd.to_numeric(df_raw[col_pop], errors="coerce")
        else:
            raise ValueError(f"[{source_key}] Unknown layout '{layout}'. Expected 'wide' or 'long'.")

    elif subsource == "noids_weekly":
        if col_dis is not None:
            dis_series = standardize_disease_names(df_raw[col_dis], src_cfg.get("disease_map"), source_key)
        elif fixed_dis:
            dis_series = pd.Series(str(fixed_dis), index=df_raw.index)
        else:
            raise ColumnMappingError(
                f"[{source_key}] Configure `column_map.disease` or `fixed_disease`. Actual columns: {list(df_raw.columns)}"
            )
        col_date = optional_column(df_raw, cmap.get("date"), "date", source_key, path)
        if col_date is not None:
            dt_ser = pd.to_datetime(df_raw[col_date], errors="raise")
            yrs = dt_ser.dt.year.values.astype(int)
            mos = dt_ser.dt.month.values.astype(int)
        else:
            col_yr = require_column(df_raw, cmap.get("year"), "year", source_key, path)
            col_wk = require_column(df_raw, cmap.get("week"), "week", source_key, path)
            yrs, mos, n_w53_adj = iso_week_to_year_month(
                pd.to_numeric(df_raw[col_yr], errors="raise").astype(int).values,
                pd.to_numeric(df_raw[col_wk], errors="raise").astype(int).values,
            )
        col_cases = require_column(df_raw, cmap.get("cases"), "cases", source_key, path)
        cases_ser, n_dash = parse_case_counts(df_raw[col_cases], dash_as_zero=True)
        std = pd.DataFrame(dict(disease=dis_series, year=yrs, month=mos, cases=cases_ser))
        if col_reg is not None:
            std["region"] = df_raw[col_reg]
        if col_pop is not None:
            std["population"] = pd.to_numeric(df_raw[col_pop], errors="coerce")
    else:
        raise ValueError(f"[{source_key}] Unknown UK subsource '{subsource}'. Expected 'ukhsa_monthly' or 'noids_weekly'.")

    df_nat, df_reg, audit = aggregate_and_finalize(
        std,
        country=country,
        source_system=source_key,
        exclude_region_values=src_cfg.get("exclude_region_values"),
        year_min_inclusive=src_cfg.get("year_min_inclusive"),
        year_max_inclusive=src_cfg.get("year_max_inclusive"),
    )
    audit["n_week53_adjusted"] = n_w53_adj
    audit["n_dash_converted"] = n_dash
    return df_nat, df_reg, audit
