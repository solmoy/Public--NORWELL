import numpy as np
import pandas as pd
from typing import Optional

# ---------------------------------------------------------------------------
# Column classification
# ---------------------------------------------------------------------------

# Categorical columns: scored by exact match (case-insensitive, stripped).
CATEGORICAL_COLS = {
    "reservoir_formation",
    "depositional_environment",
    "reservoir_lithology",
    "well_completion_type",   # e.g. "Open hole", "Cased and perforated"
    "recovery_strategy",      # e.g. "Water injection", "Natural depletion"
}

# Numeric columns where distance should be computed on log10 scale.
# Permeability spans orders of magnitude so log scale is physically meaningful.
LOG_SCALE_COLS = {"perm_avg", "perm_min", "perm_max", "kh_sum", "kh_avg"}

# ---------------------------------------------------------------------------
# Default weights
# ---------------------------------------------------------------------------
# Keys must match column names in metadata.csv.
# Values are relative weights — they are normalised automatically, so only
# their ratios matter.  Adjust freely in the dashboard sliders or by passing
# a custom weights dict to score_analogues().
#
# Rationale:
#   perm_avg              — most diagnostic for flow performance; log-scaled
#   kh_sum                — permeability × height integrated over interval; log-scaled;
#                           strong productivity proxy (replaces some perm_avg weight)
#   water_sat_avg         — controls moveable oil fraction
#   poro_eff_avg          — pore volume, correlates with STOOIP
#   effective_well_length — drainage area proxy; relevant for horizontal wells
#   reservoir_formation   — geological match; discriminating across fields
#   depositional_environment — depositional analogy; discriminating across fields
#   well_completion_type  — completion design (open hole vs cased); 0.0 until data available
#   recovery_strategy     — drive mechanism (water injection, natural depletion); 0.0 until data available

DEFAULT_WEIGHTS = {
    "perm_avg":                0.23,   # high — direct flow capacity proxy (log-scaled)
    "kh_sum":                  0.27,   # highest — integrates perm × net pay; best PI predictor
    "water_sat_avg":           0.17,   # medium — controls moveable HC fraction
    "poro_eff_avg":            0.13,   # lower — correlated with STOOIP but less diagnostic for rate shape
    "effective_well_length_m": 0.20,   # significant — drainage length scales directly with rate for NCS horizontals
}


def score_analogues(
    target: dict,
    metadata: pd.DataFrame,
    weights: Optional[dict] = None,
    exclude_injectors: bool = True,
) -> pd.DataFrame:
    """
    Score and rank analogue wells by similarity to a target well specification.

    Each parameter in `weights` is scored independently on a 0–1 scale and
    then combined as a weighted average.  Missing metadata values reduce that
    parameter's contribution proportionally — the denominator of the weighted
    average is adjusted so missing values do not penalise a well unfairly.

    Numeric scoring
    ---------------
    similarity = 1 - |target - analogue| / range(pool)
    clipped to [0, 1].  Permeability columns use log10 scale so that
    1 mD → 10 mD is treated the same as 10 mD → 100 mD.

    Categorical scoring
    -------------------
    similarity = 1.0 if exact match (case-insensitive, stripped), else 0.0.

    Parameters
    ----------
    target : dict
        Target well properties.  Keys must match column names in metadata.
        Only keys present in `weights` are used for scoring.  Any key can be
        omitted — the corresponding weight is simply not counted.
    metadata : pd.DataFrame
        Pool of candidate analogue wells (loaded from metadata.csv).
    weights : dict, optional
        Per-parameter weights.  Defaults to DEFAULT_WEIGHTS.
    exclude_injectors : bool
        If True (default), wells with status == "INJECTING" are removed
        from the results entirely.

    Returns
    -------
    pd.DataFrame
        A copy of metadata (filtered if exclude_injectors=True) with two
        additional columns:
          similarity_score  float in [0, 1]; higher = better match
          rank              int, 1 = best analogue
        Sorted by similarity_score descending.
    """
    if weights is None:
        weights = DEFAULT_WEIGHTS

    pool = metadata.copy()

    # Remove injection wells — they have no oil production history to draw on
    if exclude_injectors and "status" in pool.columns:
        pool = pool[pool["status"].fillna("").str.upper() != "INJECTING"].copy()

    if pool.empty:
        return pool.assign(similarity_score=pd.NA, rank=pd.NA)

    # ------------------------------------------------------------------
    # Score each parameter
    # ------------------------------------------------------------------
    score_cols = {}   # col -> pd.Series of per-well scores (NaN = unusable)

    for col, _weight in weights.items():
        if col not in pool.columns:
            continue

        target_val = target.get(col)
        if target_val is None:
            continue   # user did not specify this parameter — skip entirely

        if col in CATEGORICAL_COLS:
            target_str = str(target_val).strip().lower()
            score_cols[col] = pool[col].apply(
                lambda v: 1.0
                if (pd.notna(v) and str(v).strip().lower() == target_str)
                else 0.0
            )

        else:
            # Numeric scoring
            raw = pd.to_numeric(pool[col], errors="coerce")

            if col in LOG_SCALE_COLS:
                # Work in log10 space; guard against non-positive values
                target_num = float(target_val)
                if target_num <= 0:
                    continue   # can't log-scale a non-positive target
                log_target = np.log10(target_num)
                log_vals   = raw.apply(
                    lambda v: np.log10(v) if (pd.notna(v) and v > 0) else np.nan
                )
                col_min   = log_vals.min()
                col_max   = log_vals.max()
                col_range = col_max - col_min
                if col_range == 0:
                    scores = log_vals.apply(lambda v: 1.0 if pd.notna(v) else np.nan)
                else:
                    scores = 1.0 - (log_vals - log_target).abs() / col_range
                    scores = scores.clip(0.0, 1.0)
            else:
                target_num = float(target_val)
                col_min   = raw.min()
                col_max   = raw.max()
                col_range = col_max - col_min
                if col_range == 0:
                    scores = raw.apply(lambda v: 1.0 if pd.notna(v) else np.nan)
                else:
                    scores = 1.0 - (raw - target_num).abs() / col_range
                    scores = scores.clip(0.0, 1.0)

            # Propagate NaN for wells that had NaN in the original column
            scores = scores.where(raw.notna(), other=np.nan)
            score_cols[col] = scores

    # ------------------------------------------------------------------
    # Weighted average, skipping NaN contributions per well
    # ------------------------------------------------------------------
    total_score  = pd.Series(0.0, index=pool.index)
    total_weight = pd.Series(0.0, index=pool.index)

    for col, series in score_cols.items():
        w     = weights.get(col, 0.0)
        valid = series.notna()
        total_score  += series.fillna(0.0) * w * valid.astype(float)
        total_weight += w * valid.astype(float)

    # Avoid division by zero for wells with no scoreable parameters
    pool["similarity_score"] = (
        total_score.where(total_weight > 0, other=np.nan) / total_weight
    ).round(4)

    pool = pool.sort_values("similarity_score", ascending=False).reset_index(drop=True)
    pool["rank"] = pool.index + 1

    return pool
