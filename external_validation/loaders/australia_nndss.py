"""
Loader for Australia National Notifiable Diseases Surveillance System (NNDSS) monthly exports.
Supports long format (Year, Month or Date, Disease, State, Notifications) and wide format (Year + Jan..Dec).
Strictly uses YAML-configured column mappings; never guesses missing columns.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import pandas as pd

from .common import (
    ColumnMappingError,
    aggregate_and_finalize,
    optional_column,
    parse_case_counts,
    parse_month_values,
    read_tabular_file,
    require_column,
    standardize_disease_names,
)


def load_australia_nndss(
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
    country = str(src_cfg.get("country", "Australia"))
    layout = str(src_cfg.get("layout", "long")).lower()

    col_dis = optional_column(df_raw, cmap.get("disease"), "disease", source_key, path)
    fixed_dis = cmap.get("fixed_disease") or src_cfg.get("fixed_disease")
    col_reg = optional_column(df_raw, cmap.get("region"), "region", source_key, path)
    col_pop = optional_column(df_raw, cmap.get("population"), "population", source_key, path)

    if layout == "long":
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
            yrs, mos = dt_ser.dt.year.astype(int), dt_ser.dt.month.astype(int)
        else:
            col_yr = require_column(df_raw, cmap.get("year"), "year", source_key, path)
            col_mo = require_column(df_raw, cmap.get("month"), "month", source_key, path)
            yrs = pd.to_numeric(df_raw[col_yr], errors="raise").astype(int)
            mos = parse_month_values(df_raw[col_mo], source_key)

        col_cases = require_column(df_raw, cmap.get("cases"), "cases", source_key, path)
        cases_ser, n_dash = parse_case_counts(df_raw[col_cases], dash_as_zero=True)
        std = pd.DataFrame(dict(disease=dis_series, year=yrs, month=mos, cases=cases_ser))
        if col_reg is not None:
            std["region"] = df_raw[col_reg]
        if col_pop is not None:
            std["population"] = pd.to_numeric(df_raw[col_pop], errors="coerce")

    elif layout == "wide":
        col_yr = require_column(df_raw, cmap.get("year"), "year", source_key, path)
        month_cols = cmap.get("month_columns")
        if not month_cols or len(month_cols) != 12:
            raise ColumnMappingError(
                f"[{source_key}] Wide layout requires `column_map.month_columns` with 12 columns. "
                f"Actual columns: {list(df_raw.columns)}"
            )
        for idx_m, mc in enumerate(month_cols, start=1):
            require_column(df_raw, mc, f"month_columns[{idx_m}]", source_key, path)
        id_vars = [col_yr] + [c for c in (col_dis, col_reg, col_pop) if c is not None]
        melted = df_raw.melt(id_vars=id_vars, value_vars=list(month_cols), var_name="_mc", value_name="_cv")
        m_map = {mc: i for i, mc in enumerate(month_cols, start=1)}
        melted["month"] = melted["_mc"].map(m_map).astype(int)
        cases_ser, n_dash = parse_case_counts(melted["_cv"], dash_as_zero=False)
        std = pd.DataFrame(
            dict(
                disease=(
                    standardize_disease_names(melted[col_dis], src_cfg.get("disease_map"), source_key)
                    if col_dis is not None
                    else str(fixed_dis or "Pertussis")
                ),
                year=pd.to_numeric(melted[col_yr], errors="raise").astype(int),
                month=melted["month"],
                cases=cases_ser,
            )
        )
        if col_reg is not None:
            std["region"] = melted[col_reg]
        if col_pop is not None:
            std["population"] = pd.to_numeric(melted[col_pop], errors="coerce")
    else:
        raise ValueError(f"[{source_key}] Unknown Australia layout '{layout}'. Expected 'long' or 'wide'.")

    df_nat, df_reg, audit = aggregate_and_finalize(
        std,
        country=country,
        source_system=source_key,
        exclude_region_values=src_cfg.get("exclude_region_values"),
        year_min_inclusive=src_cfg.get("year_min_inclusive"),
        year_max_inclusive=src_cfg.get("year_max_inclusive"),
    )
    audit["n_dash_converted"] = n_dash
    return df_nat, df_reg, audit
