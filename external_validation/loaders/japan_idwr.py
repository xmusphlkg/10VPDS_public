"""
Loader for Japan JIHS (formerly NIID) Infectious Diseases Weekly Report (IDWR) CSVs
(supports either a single combined CSV / R `jpinfect` export OR a directory of weekly CSV files).
Maps ISO epidemiological weeks to calendar months (handling Week 53), preserves 47 prefectures
as optional `region`, and enforces `split_year=2018` for pertussis (sentinel -> all-case notifiable).
Strictly uses YAML-configured column mappings; never guesses missing columns.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd

from .common import (
    ColumnMappingError,
    aggregate_and_finalize,
    iso_week_to_year_month,
    optional_column,
    parse_case_counts,
    read_tabular_file,
    require_column,
    standardize_disease_names,
)


def load_japan_idwr(
    source_key: str,
    src_cfg: dict,
    base_dir: Path,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], dict]:
    path = Path(src_cfg["path"])
    if not path.is_absolute():
        path = base_dir / path
    if not path.exists():
        raise FileNotFoundError(f"[{source_key}] Japan IDWR file or directory not found: {path}")

    if path.is_dir():
        files = sorted(list(path.glob("*.csv")) + list(path.glob("*.tsv")))
        if not files:
            raise FileNotFoundError(f"[{source_key}] Directory {path} contains no .csv or .tsv files.")
        dfs: List[pd.DataFrame] = [read_tabular_file(f, skiprows=int(src_cfg.get("skiprows", 0))) for f in files]
        df_raw = pd.concat(dfs, ignore_index=True)
        src_path_label = path
    else:
        df_raw = read_tabular_file(
            path,
            sheet_name=src_cfg.get("sheet_name"),
            skiprows=int(src_cfg.get("skiprows", 0)),
        )
        src_path_label = path

    cmap = src_cfg.get("column_map") or {}
    country = str(src_cfg.get("country", "Japan"))

    col_dis = optional_column(df_raw, cmap.get("disease"), "disease", source_key, src_path_label)
    fixed_dis = cmap.get("fixed_disease") or src_cfg.get("fixed_disease")
    if col_dis is not None:
        dis_series = standardize_disease_names(df_raw[col_dis], src_cfg.get("disease_map"), source_key)
    elif fixed_dis:
        dis_series = pd.Series(str(fixed_dis), index=df_raw.index)
    else:
        raise ColumnMappingError(
            f"[{source_key}] Configure `column_map.disease` or `fixed_disease`. Actual columns: {list(df_raw.columns)}"
        )

    col_date = optional_column(df_raw, cmap.get("date"), "date", source_key, src_path_label)
    n_w53_adj = 0
    if col_date is not None:
        dt_ser = pd.to_datetime(df_raw[col_date], errors="raise")
        yrs = dt_ser.dt.year.values.astype(int)
        mos = dt_ser.dt.month.values.astype(int)
    else:
        col_yr = require_column(df_raw, cmap.get("year"), "year", source_key, src_path_label)
        col_wk = require_column(df_raw, cmap.get("week"), "week", source_key, src_path_label)
        yrs, mos, n_w53_adj = iso_week_to_year_month(
            pd.to_numeric(df_raw[col_yr], errors="raise").astype(int).values,
            pd.to_numeric(df_raw[col_wk], errors="raise").astype(int).values,
        )

    col_cases = require_column(df_raw, cmap.get("cases"), "cases", source_key, src_path_label)
    cases_ser, n_dash = parse_case_counts(df_raw[col_cases], dash_as_zero=True)

    col_reg = optional_column(df_raw, cmap.get("region"), "region", source_key, src_path_label)
    col_pop = optional_column(df_raw, cmap.get("population"), "population", source_key, src_path_label)

    std = pd.DataFrame(dict(disease=dis_series, year=yrs, month=mos, cases=cases_ser))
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
    audit["n_week53_adjusted"] = n_w53_adj
    audit["n_dash_converted"] = n_dash
    audit["pertussis_split_2018_enforced"] = bool(src_cfg.get("enforce_pertussis_split_2018", True))
    return df_nat, df_reg, audit
