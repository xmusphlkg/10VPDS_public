"""
Unified External Surveillance Loader Registry & Config-Driven Aggregator.
Stitches enabled raw sources from config.yaml into standardized monthly national & optional
regional DataFrames (`country, disease, year, month, cases[, region, population, split_year, source_system]`),
and attaches frozen per-country regime breakpoints (split_years) from config.yaml.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .australia_nndss import load_australia_nndss
from .common import ColumnMappingError
from .japan_idwr import load_japan_idwr
from .uk_ukhsa_noids import load_uk_ukhsa_noids
from .us_tycho_nndss import load_us_tycho_nndss

LOADER_REGISTRY = {
    "us_tycho_nndss": load_us_tycho_nndss,
    "uk_ukhsa_noids": load_uk_ukhsa_noids,
    "australia_nndss": load_australia_nndss,
    "japan_idwr": load_japan_idwr,
}


def load_all_sources_from_config(
    cfg: dict,
    base_dir: Path,
    only_sources: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], pd.DataFrame]:
    """Load all enabled sources specified in config.yaml and attach pre-specified country breakpoints."""
    sources_cfg: Dict[str, dict] = cfg.get("sources") or {}
    breakpoints_cfg: Dict[str, Dict[str, dict]] = cfg.get("country_breakpoints") or {}

    nat_frames: List[pd.DataFrame] = []
    reg_frames: List[pd.DataFrame] = []
    audit_rows: List[dict] = []

    for src_key, src_cfg in sources_cfg.items():
        if only_sources is not None:
            if src_key not in only_sources:
                continue
        else:
            if not bool(src_cfg.get("enabled", False)):
                continue

        loader_name = str(src_cfg.get("loader", "")).strip()
        if loader_name not in LOADER_REGISTRY:
            raise ValueError(
                f"[{src_key}] Unknown loader '{loader_name}'. Available: {sorted(LOADER_REGISTRY.keys())}"
            )
        fn = LOADER_REGISTRY[loader_name]
        df_nat, df_reg, audit = fn(src_key, src_cfg, base_dir)
        nat_frames.append(df_nat)
        if df_reg is not None and len(df_reg) > 0:
            reg_frames.append(df_reg)
        audit_rows.append(audit)

    if not nat_frames:
        raise RuntimeError(
            "No enabled external data sources found in config.yaml.\n"
            "Place your downloaded surveillance CSV/Excel file(s) in revision/ext_validation/input/<country>/, "
            "set `enabled: true` for those source(s) in config.yaml, and re-run with --dry-run first."
        )

    df_nat_all = pd.concat(nat_frames, ignore_index=True)

    # Check for duplicate (country, disease, year, month) overlaps across distinct sources
    dup_mask = df_nat_all.duplicated(subset=["country", "disease", "year", "month"], keep=False)
    if dup_mask.any():
        dups = df_nat_all.loc[dup_mask, ["country", "disease", "year", "month", "source_system"]].drop_duplicates()
        sample = dups.head(8).to_dict(orient="records")
        raise ValueError(
            f"Overlapping monthly records detected across multiple enabled sources ({len(dups)} rows; "
            f"sample: {sample}). Set `year_max_inclusive` / `year_min_inclusive` in config.yaml to stitch cleanly "
            f"(e.g., us_tycho <= 2014 and us_nndss >= 2015) or disable one overlapping source."
        )

    df_nat_all = df_nat_all.sort_values(["country", "disease", "year", "month"]).reset_index(drop=True)

    # Attach pre-specified frozen split_years from config.yaml
    split_strs = []
    for c, d in zip(df_nat_all["country"], df_nat_all["disease"]):
        bp = (breakpoints_cfg.get(c) or {}).get(d) or {}
        s_yrs = bp.get("split_years") or []
        split_strs.append(";".join(str(int(y)) for y in sorted(set(s_yrs))))
    df_nat_all["split_year"] = split_strs

    df_reg_all = None
    if reg_frames:
        df_reg_all = pd.concat(reg_frames, ignore_index=True)
        dup_r = df_reg_all.duplicated(subset=["country", "disease", "region", "year", "month"], keep=False)
        if dup_r.any():
            raise ValueError(
                "Overlapping subnational (country, disease, region, year, month) records detected across sources. "
                "Adjust `year_min_inclusive` / `year_max_inclusive` in config.yaml."
            )
        df_reg_all = df_reg_all.sort_values(["country", "disease", "region", "year", "month"]).reset_index(drop=True)
        r_splits = []
        for c, d in zip(df_reg_all["country"], df_reg_all["disease"]):
            bp = (breakpoints_cfg.get(c) or {}).get(d) or {}
            s_yrs = bp.get("split_years") or []
            r_splits.append(";".join(str(int(y)) for y in sorted(set(s_yrs))))
        df_reg_all["split_year"] = r_splits

    return df_nat_all, df_reg_all, pd.DataFrame(audit_rows)


__all__ = [
    "ColumnMappingError",
    "LOADER_REGISTRY",
    "load_all_sources_from_config",
    "load_us_tycho_nndss",
    "load_uk_ukhsa_noids",
    "load_australia_nndss",
    "load_japan_idwr",
]
