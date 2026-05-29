import re

import numpy as np
import pandas as pd
from typing import Optional

try:
    from scipy.optimize import curve_fit as _scipy_curve_fit
    _SCIPY_AVAILABLE = True
except ImportError:
    _SCIPY_AVAILABLE = False


def _normalise_well_name(name: str) -> str:
    """
    Reduce a well name to its bare block/well form for fuzzy matching.
    Mirrors the logic in join_sodir._normalise_well_name.
    """
    name = re.sub(r'^[A-Z]{2}_', '', name.strip())
    name = re.sub(r'[\s_]+[A-Z0-9]*H[A-Z0-9]*\d*$', '', name, flags=re.IGNORECASE)
    return name.strip()

# ---------------------------------------------------------------------------
# P10 / P50 / P90 convention used throughout this module
# ---------------------------------------------------------------------------
# SPE / industry standard (PRMS):
#   P10 = optimistic  — only 10% probability of EXCEEDING this value (high case)
#   P50 = base case   — 50% probability of being exceeded
#   P90 = pessimistic — 90% probability of EXCEEDING this value (low / proved case)
#
# In NumPy percentile terms this maps as:
#   P10 -> np.percentile(..., 90)   ← high production value
#   P50 -> np.percentile(..., 50)
#   P90 -> np.percentile(..., 10)   ← low production value
# ---------------------------------------------------------------------------


def align_production(
    analogues: pd.DataFrame,
    production: pd.DataFrame,
    n_analogues: Optional[int] = None,
    fluid: str = "liquid",
) -> pd.DataFrame:
    """
    Extract and align production histories for the selected analogue wells.

    Each well's production is re-indexed to months in chronological order
    (month_num 1 = first available monthly record, 2 = second, etc.).
    Months with zero production are retained.

    Parameters
    ----------
    analogues : pd.DataFrame
        Ranked analogues from score_analogues(). Must have columns:
        well_name, rank, similarity_score.
    production : pd.DataFrame
        Raw monthly production data. Must have columns:
        name (or well_name), year, month, oil.
    n_analogues : int or None
        Take only the top-N ranked analogues. None = use all.
    fluid : str
        "liquid" (default) — use oil + condensate.
        "gas"             — use gas_sm3.

    Returns
    -------
    pd.DataFrame with columns:
        well_name, month_num, oil_sm3, rate_sm3_per_day, similarity_score, rank
    Sorted by well_name and month_num.
    """
    prod = production.copy()

    # Normalise column names (handle both raw and cleaned production)
    if "name" in prod.columns and "well_name" not in prod.columns:
        prod = prod.rename(columns={"name": "well_name"})
    if "oil_sm3" in prod.columns and "oil" not in prod.columns:
        prod = prod.rename(columns={"oil_sm3": "oil"})
    if "condensate_sm3" in prod.columns and "condensate" not in prod.columns:
        prod = prod.rename(columns={"condensate_sm3": "condensate"})

    # Coerce volume columns to numeric (raw CSVs may have blank strings)
    for col in ("oil", "condensate"):
        if col in prod.columns:
            prod[col] = pd.to_numeric(prod[col], errors="coerce").fillna(0)

    # Combined liquid: oil + condensate — handles gas/condensate fields (e.g. Kristin)
    if "condensate" in prod.columns:
        prod["_liquid"] = prod["oil"] + prod["condensate"]
    else:
        prod["_liquid"] = prod["oil"]

    # Override with gas when requested
    if fluid == "gas":
        gas_col = next((c for c in ["gas_sm3", "gas"] if c in prod.columns), None)
        prod["_liquid"] = pd.to_numeric(prod[gas_col], errors="coerce").fillna(0) if gas_col else 0

    # Normalised-name lookup for fallback matching
    prod["_norm"] = prod["well_name"].apply(_normalise_well_name)

    # Build sortable date from year + month
    if "date" not in prod.columns:
        prod["date"] = pd.to_datetime(
            prod[["year", "month"]].assign(day=1)
        )
    else:
        prod["date"] = pd.to_datetime(prod["date"])
    prod["_days_in_month"] = prod["date"].dt.days_in_month.astype(float)

    # Early exit for empty analogue list
    if analogues.empty or "rank" not in analogues.columns:
        return pd.DataFrame(
            columns=["well_name", "month_num", "oil_sm3", "rate_sm3_per_day", "similarity_score", "rank"]
        )

    # Select top-N analogues by rank
    pool = analogues.sort_values("rank")
    if n_analogues is not None:
        pool = pool.head(n_analogues)

    records = []
    for _, meta_row in pool.iterrows():
        well  = meta_row["well_name"]
        score = meta_row["similarity_score"]
        rank  = meta_row["rank"]

        # Step 1: exact match; Step 2: normalised fallback
        well_prod = prod[prod["well_name"] == well].copy()
        if well_prod.empty:
            norm = _normalise_well_name(well)
            well_prod = prod[prod["_norm"] == norm].copy()

        liq_months = (
            well_prod[well_prod["_liquid"] >= 0]
            .sort_values("date")
            .reset_index(drop=True)
        )

        if liq_months.empty:
            continue

        for month_num, (_, row) in enumerate(liq_months.iterrows(), start=1):
            days_in_month = float(row["_days_in_month"]) if pd.notna(row["_days_in_month"]) else 0.0
            records.append({
                "well_name":        well,
                "month_num":        month_num,
                "oil_sm3":          float(row["_liquid"]),
                "rate_sm3_per_day": float(row["_liquid"]) / days_in_month if days_in_month > 0 else 0.0,
                "similarity_score": score,
                "rank":             rank,
            })

    if not records:
        return pd.DataFrame(
            columns=["well_name", "month_num", "oil_sm3", "rate_sm3_per_day", "similarity_score", "rank"]
        )

    return pd.DataFrame(records).sort_values(["well_name", "month_num"]).reset_index(drop=True)


def align_cumulative_by_operation_days(
    analogues: pd.DataFrame,
    production: pd.DataFrame,
    n_analogues: Optional[int] = None,
    fluid: str = "liquid",
    day_step: int = 30,
) -> pd.DataFrame:
    """
    Align analogue production by cumulative operation time instead of month index.

    For each analogue well, monthly production is accumulated over cumulative
    operation days, then sampled on a regular day grid (default 30-day step)
    that starts at day 0.

    Duplicate rows at the same well/date are collapsed before alignment:
      - production volumes are summed
      - operation_days uses max (not sum) to avoid physically impossible month lengths

    Parameters
    ----------
    analogues : pd.DataFrame
        Ranked analogues with columns: well_name, rank, similarity_score.
    production : pd.DataFrame
        Processed monthly production with columns including:
        well_name (or name), date (or year/month), operation_days, and fluid volumes.
    n_analogues : int or None
        Take only top-N ranked analogues. None = use all.
    fluid : str
        "liquid" (default) for oil + condensate, "gas" for gas_sm3.
    day_step : int
        Day interval for sampling cumulative curves.

    Returns
    -------
    pd.DataFrame with columns:
        well_name, day_num, cumulative_sm3, similarity_score, rank

    Notes
    -----
    Each retained well is anchored at (day_num=0, cumulative_sm3=0). This keeps
    early-time analogue counts stable and ensures cumulative curves begin at zero.
    """
    if day_step <= 0:
        raise ValueError("day_step must be > 0")

    prod = production.copy()

    # Normalise column names (handle both raw and cleaned production)
    if "name" in prod.columns and "well_name" not in prod.columns:
        prod = prod.rename(columns={"name": "well_name"})
    if "oil_sm3" in prod.columns and "oil" not in prod.columns:
        prod = prod.rename(columns={"oil_sm3": "oil"})
    if "condensate_sm3" in prod.columns and "condensate" not in prod.columns:
        prod = prod.rename(columns={"condensate_sm3": "condensate"})
    if "operationTime" in prod.columns and "operation_days" not in prod.columns:
        prod = prod.rename(columns={"operationTime": "operation_days"})

    # Build sortable date from year + month when date is absent
    if "date" not in prod.columns:
        prod["date"] = pd.to_datetime(prod[["year", "month"]].assign(day=1))
    else:
        prod["date"] = pd.to_datetime(prod["date"])

    # Coerce numeric columns
    for col in ("oil", "condensate", "operation_days"):
        if col in prod.columns:
            prod[col] = pd.to_numeric(prod[col], errors="coerce").fillna(0)
    if "operation_days" in prod.columns:
        prod["operation_days"] = prod["operation_days"].clip(lower=0)

    # Combined liquid for oil + condensate mode
    if "condensate" in prod.columns:
        prod["_liquid"] = prod["oil"] + prod["condensate"]
    else:
        prod["_liquid"] = prod.get("oil", 0)

    # Override with gas when requested
    if fluid == "gas":
        gas_col = next((c for c in ["gas_sm3", "gas"] if c in prod.columns), None)
        prod["_liquid"] = pd.to_numeric(prod[gas_col], errors="coerce").fillna(0) if gas_col else 0

    # Deduplicate same well/date rows: sum volumes, take max operation days
    prod = (
        prod.groupby(["well_name", "date"], as_index=False)
        .agg({"_liquid": "sum", "operation_days": "max"})
        .sort_values(["well_name", "date"])
        .reset_index(drop=True)
    )

    # Normalised-name lookup for fallback matching
    prod["_norm"] = prod["well_name"].apply(_normalise_well_name)

    # Early exit for empty analogue list
    if analogues.empty or "rank" not in analogues.columns:
        return pd.DataFrame(
            columns=["well_name", "day_num", "cumulative_sm3", "similarity_score", "rank"]
        )

    pool = analogues.sort_values("rank")
    if n_analogues is not None:
        pool = pool.head(n_analogues)

    records = []
    for _, meta_row in pool.iterrows():
        well = meta_row["well_name"]
        score = meta_row["similarity_score"]
        rank = meta_row["rank"]

        # Step 1: exact match; Step 2: normalised fallback
        well_prod = prod[prod["well_name"] == well].copy()
        if well_prod.empty:
            norm = _normalise_well_name(well)
            well_prod = prod[prod["_norm"] == norm].copy()

        if well_prod.empty:
            continue

        well_prod = well_prod.sort_values("date").reset_index(drop=True)
        well_prod["cum_days"] = well_prod["operation_days"].cumsum()
        well_prod["cum_prod"] = well_prod["_liquid"].cumsum()

        # Keep only positive operation-time points, then collapse repeated day values.
        curve = well_prod.loc[well_prod["cum_days"] > 0, ["cum_days", "cum_prod"]].copy()
        if curve.empty:
            continue
        curve = (
            curve.groupby("cum_days", as_index=False)["cum_prod"]
            .max()
            .sort_values("cum_days")
            .reset_index(drop=True)
        )

        # Anchor at day 0 so cumulative starts from zero for every well.
        curve = pd.concat(
            [pd.DataFrame({"cum_days": [0.0], "cum_prod": [0.0]}), curve],
            ignore_index=True,
        )

        max_day = int(np.floor(curve["cum_days"].iloc[-1]))
        if max_day <= 0:
            continue

        day_grid = np.arange(0, max_day + 1, day_step, dtype=float)
        if len(day_grid) == 0:
            day_grid = np.array([0.0, float(max_day)])

        y_interp = np.interp(day_grid, curve["cum_days"].values, curve["cum_prod"].values)

        for day_num, cum_val in zip(day_grid, y_interp):
            records.append({
                "well_name": well,
                "day_num": int(round(float(day_num))),
                "cumulative_sm3": float(cum_val),
                "similarity_score": score,
                "rank": rank,
            })

    if not records:
        return pd.DataFrame(
            columns=["well_name", "day_num", "cumulative_sm3", "similarity_score", "rank"]
        )

    return pd.DataFrame(records).sort_values(["well_name", "day_num"]).reset_index(drop=True)


def build_cumulative_envelope_by_days(aligned_days: pd.DataFrame) -> pd.DataFrame:
    """
    Compute P10/P50/P90 cumulative envelope on day-based aligned curves.

    Parameters
    ----------
    aligned_days : pd.DataFrame
        Output of align_cumulative_by_operation_days(). Must have:
        day_num, cumulative_sm3.

    Returns
    -------
    pd.DataFrame with columns:
        day_num, p10, p50, p90, n_wells
    """
    if aligned_days.empty:
        return pd.DataFrame(columns=["day_num", "p10", "p50", "p90", "n_wells"])

    rows = []
    for day_num, group in aligned_days.groupby("day_num"):
        vals = group["cumulative_sm3"].dropna().values
        if len(vals) == 0:
            continue
        rows.append({
            "day_num": int(day_num),
            "p10": float(np.percentile(vals, 90)),  # SPE P10 = optimistic high case
            "p50": float(np.percentile(vals, 50)),
            "p90": float(np.percentile(vals, 10)),  # SPE P90 = pessimistic low case
            "n_wells": len(vals),
        })

    return pd.DataFrame(rows).sort_values("day_num").reset_index(drop=True)


def _weighted_percentile(values: np.ndarray, weights: np.ndarray, percentile: float) -> float:
    """
    Compute a weighted percentile.

    Uses the midpoint cumulative-weight method so that equal weights degenerate
    exactly to the standard (unweighted) np.percentile result.

    Parameters
    ----------
    values     : 1D array of data values
    weights    : 1D array of non-negative similarity scores (need not sum to 1)
    percentile : target percentile in [0, 100]
    """
    if len(values) == 1:
        return float(values[0])

    w = np.asarray(weights, dtype=float)
    if w.sum() <= 0:          # fall back to uniform if all scores are zero
        w = np.ones_like(w)
    w = w / w.sum()

    idx = np.argsort(values)
    sv  = values[idx]
    sw  = w[idx]

    # Midpoint of each weight interval - standard interpolation method
    cw = np.cumsum(sw) - sw / 2.0
    return float(np.interp(percentile / 100.0, cw, sv))


def build_envelope(aligned: pd.DataFrame, rate_col: str = "rate_sm3_per_day") -> pd.DataFrame:
    """
    Compute P10/P50/P90 production envelope using independent per-month percentiles.

    At each month_num, the rates from all contributing analogue wells are
    collected and percentiles are computed directly. Wells that have stopped
    producing do not contribute to later months, so n_wells decreases naturally
    over time.

    Convention (SPE / industry standard):
        P10 = optimistic  (high case  — 90th numpy percentile of analogue rates)
        P50 = base case   (50th percentile)
        P90 = pessimistic (low case   — 10th numpy percentile of analogue rates)

    Parameters
    ----------
    aligned : pd.DataFrame
        Output of align_production(). Must have columns:
        well_name, month_num, and a rate column.
    rate_col : str
        Column used for percentile calculation. Defaults to
        ``rate_sm3_per_day`` (monthly production divided by calendar days in
        that month). Falls back to ``oil_sm3`` for backwards compatibility.

    Returns
    -------
    pd.DataFrame with columns:
        month_num   int    — production month index (1 = first month of oil)
        p10         float  — optimistic rate (Sm³/day when using default rate_col)
        p50         float  — base case rate (Sm³/day when using default rate_col)
        p90         float  — pessimistic rate (Sm³/day when using default rate_col)
        n_wells     int    — number of analogue wells contributing at this month
    Sorted by month_num ascending.
    """
    if aligned.empty:
        return pd.DataFrame(columns=["month_num", "p10", "p50", "p90", "n_wells"])

    source_col = rate_col if rate_col in aligned.columns else "oil_sm3"
    if source_col not in aligned.columns:
        return pd.DataFrame(columns=["month_num", "p10", "p50", "p90", "n_wells"])

    rows = []
    for month_num, group in aligned.groupby("month_num"):
        rates = group[source_col].dropna().values
        if len(rates) == 0:
            continue
        rows.append({
            "month_num": int(month_num),
            "p10":       float(np.percentile(rates, 90)),  # SPE P10 = high case
            "p50":       float(np.percentile(rates, 50)),
            "p90":       float(np.percentile(rates, 10)),  # SPE P90 = low case
            "n_wells":   len(rates),
        })

    return pd.DataFrame(rows).sort_values("month_num").reset_index(drop=True)


def build_cumulative_envelope(aligned: pd.DataFrame, volume_col: str = "oil_sm3") -> pd.DataFrame:
    """
    Compute P10/P50/P90 on per-well cumulative production histories.

    This differs from summing monthly percentiles. For each month_num, each
    contributing well is first converted to cumulative production through that
    month, then percentiles are computed across those cumulative values.

    Parameters
    ----------
    aligned : pd.DataFrame
        Output of align_production(). Must have columns:
        well_name, month_num, and a volume column.
    volume_col : str
        Monthly production column to cumulatively sum per well. Defaults to
        ``oil_sm3`` (used for both liquid and gas alignments in this module).

    Returns
    -------
    pd.DataFrame with columns:
        month_num, p10, p50, p90, n_wells
    """
    if aligned.empty:
        return pd.DataFrame(columns=["month_num", "p10", "p50", "p90", "n_wells"])

    source_col = volume_col if volume_col in aligned.columns else "oil_sm3"
    if source_col not in aligned.columns:
        return pd.DataFrame(columns=["month_num", "p10", "p50", "p90", "n_wells"])

    df = aligned.copy().sort_values(["well_name", "month_num"]).reset_index(drop=True)
    df["_cumulative"] = df.groupby("well_name")[source_col].cumsum()

    rows = []
    for month_num, group in df.groupby("month_num"):
        vals = group["_cumulative"].dropna().values
        if len(vals) == 0:
            continue
        rows.append({
            "month_num": int(month_num),
            "p10": float(np.percentile(vals, 90)),
            "p50": float(np.percentile(vals, 50)),
            "p90": float(np.percentile(vals, 10)),
            "n_wells": len(vals),
        })

    return pd.DataFrame(rows).sort_values("month_num").reset_index(drop=True)


def extend_cumulative_envelope(
    base_cumulative: pd.DataFrame,
    extrapolated_rate_envelope: pd.DataFrame,
) -> pd.DataFrame:
    """
    Extend a cumulative envelope beyond analogue months using extrapolated rates.

    The analogue portion remains based on direct cumulative percentiles from
    aligned wells. Only months after the last analogue month are appended by
    cumulatively summing extrapolated P10/P50/P90 monthly rates.
    """
    if base_cumulative.empty:
        return base_cumulative.copy()
    if extrapolated_rate_envelope.empty:
        return base_cumulative.copy()

    result = base_cumulative.copy().sort_values("month_num").reset_index(drop=True)
    last_month = int(result["month_num"].iloc[-1])
    tail = extrapolated_rate_envelope[extrapolated_rate_envelope["month_num"] > last_month].copy()
    if tail.empty:
        return result

    prev = result.iloc[-1]
    rows = []
    p10 = float(prev["p10"])
    p50 = float(prev["p50"])
    p90 = float(prev["p90"])
    for _, row in tail.sort_values("month_num").iterrows():
        p10 += float(row["p10"])
        p50 += float(row["p50"])
        p90 += float(row["p90"])
        rows.append({
            "month_num": int(row["month_num"]),
            "p10": p10,
            "p50": p50,
            "p90": p90,
            "n_wells": int(row["n_wells"]) if "n_wells" in row and pd.notna(row["n_wells"]) else 0,
            "extrapolated": True,
        })

    if "extrapolated" not in result.columns:
        result["extrapolated"] = False
    return pd.concat([result, pd.DataFrame(rows)], ignore_index=True)


def _fit_arps(
    rates: np.ndarray,
    months: np.ndarray,
    fit_window: int = 18,
) -> tuple:
    """
    Fit Arps decline to the tail of a rate series.

    Strategy
    --------
    1. Detect whether the tail is on plateau (rate not clearly declining).
       Plateau = monthly decline rate < 0.5 % on average over the fit window.
    2. If declining: attempt hyperbolic Arps fit (scipy).
       Falls back to exponential if fitting fails or b > 1.5.
    3. If plateau: force a conservative onset-of-decline scenario —
       hold at the last observed rate for the remainder of the plateau,
       then apply a minimum decline rate of 1 %/month.  This prevents
       the runaway-flat-rate projection that exponential gives for plateau
       wells.

    Returns
    -------
    (qi, Di, b, t0, is_plateau)
                qi         : rate at start of fit window (same unit as input series)
      Di         : initial monthly decline rate (dimensionless, ≥ 0)
      b          : Arps exponent (0 = exponential, > 0 = hyperbolic)
      t0         : month_num at start of fit window (for time normalisation)
      is_plateau : True if tail was classified as plateau
    Returns None if fitting is impossible (too few data points).
    """
    tail = min(fit_window, len(months))
    t_raw = months[-tail:].astype(float)
    q_raw = rates[-tail:].astype(float)

    mask = q_raw > 0
    if mask.sum() < 3:
        return None

    t0     = t_raw[mask][0]
    t_fit  = t_raw[mask] - t0   # normalised: starts at 0
    q_fit  = q_raw[mask]

    # ── Plateau detection ────────────────────────────────────────────────────
    # Relative slope: negative = declining, near-zero or positive = plateau
    slope = np.polyfit(t_fit, q_fit, 1)[0]
    rel_slope = slope / q_fit.mean() if q_fit.mean() > 0 else 0.0
    is_plateau = rel_slope > -0.005   # less than 0.5 %/month = plateau

    if is_plateau:
        # Conservative plateau projection: use last observed rate, minimum Di
        qi = float(q_fit[-1])
        Di = 0.01            # 1 %/month minimum decline
        b  = 0.5             # typical NCS hyperbolic exponent
        return qi, Di, b, t0, True

    # ── Hyperbolic Arps (scipy) ──────────────────────────────────────────────
    if _SCIPY_AVAILABLE:
        def _hyperbolic(t, qi, Di, b):
            b = max(b, 1e-4)
            return qi / (1.0 + b * Di * t) ** (1.0 / b)

        try:
            p0     = [q_fit[0], 0.05, 0.5]
            bounds = ([0.0, 1e-6, 0.0], [np.inf, 1.0, 1.5])
            popt, _ = _scipy_curve_fit(
                _hyperbolic, t_fit, q_fit, p0=p0, bounds=bounds, maxfev=10_000
            )
            qi, Di, b = popt
            if Di > 0 and b <= 1.5:
                return float(qi), float(Di), float(b), t0, False
        except Exception:
            pass

    # ── Exponential fallback ─────────────────────────────────────────────────
    try:
        log_q  = np.log(np.maximum(q_fit, 1e-10))
        coeffs = np.polyfit(t_fit, log_q, 1)
        Di     = max(-coeffs[0], 0.0)
        qi     = np.exp(coeffs[1])
        return float(qi), float(Di), 0.0, t0, False
    except Exception:
        return None


def extrapolate_envelope(
    envelope: pd.DataFrame,
    extra_months: int,
    fit_window: int = 18,
) -> pd.DataFrame:
    """
    Extend the rate envelope beyond the last analogue month using
    Arps hyperbolic decline with automatic plateau detection.

    Decline model:  q(t) = qi / (1 + b·Di·t)^(1/b)
      b = 0  →  exponential  (fallback when scipy unavailable or fit unstable)
      b > 0  →  hyperbolic   (slower decline over time — typical NCS wells)

    Plateau detection
    -----------------
    If the tail of each P-case is flat or still increasing, the well is on
    plateau and exponential/hyperbolic fitting would project an unrealistically
    flat or growing rate.  Plateau cases are forced to a minimum monthly
    decline of 1 %/month (Di = 0.01, b = 0.5) so the extrapolation is
    always conservative.

    Parameters
    ----------
    envelope     : Output of build_envelope(). Must have month_num, p10, p50, p90.
    extra_months : Number of additional months to project forward.
    fit_window   : Tail months used to characterise the decline (default 18).

    Returns
    -------
    pd.DataFrame — same schema as envelope with an added boolean column
    `extrapolated` (False for analogue-data months, True for projected months).
    """
    if envelope.empty or extra_months <= 0:
        env = envelope.copy()
        env["extrapolated"] = False
        return env

    env = envelope.copy().sort_values("month_num").reset_index(drop=True)
    env["extrapolated"] = False

    last_month = int(env["month_num"].iloc[-1])
    months_arr = env["month_num"].values

    extra_rows = []
    for m_offset in range(1, extra_months + 1):
        m   = last_month + m_offset
        row = {"month_num": m, "n_wells": 0, "extrapolated": True}

        for col in ["p10", "p50", "p90"]:
            fit = _fit_arps(env[col].values, months_arr, fit_window)
            if fit is None:
                row[col] = 0.0
                continue

            qi, Di, b, t0, _ = fit
            t_proj = float(m) - t0   # time from start of fit window

            if b < 1e-3:             # exponential
                val = qi * np.exp(-Di * t_proj)
            else:                    # hyperbolic
                val = qi / (1.0 + b * Di * t_proj) ** (1.0 / b)

            row[col] = max(float(val), 0.0)

        extra_rows.append(row)

    if extra_rows:
        env = pd.concat([env, pd.DataFrame(extra_rows)], ignore_index=True)

    return env.sort_values("month_num").reset_index(drop=True)


def cumulative_envelope(envelope: pd.DataFrame) -> pd.DataFrame:
    """
    Convert monthly envelope data to cumulative P10/P50/P90.

    Backwards-compatible behavior:
      - If given an aligned per-well DataFrame (has well_name and oil_sm3),
        compute percentiles on per-well cumulative histories.
      - If given a rate envelope (has p10/p50/p90 only), cumulatively sum the
        monthly percentile columns.

    Parameters
    ----------
    envelope : pd.DataFrame
        Output of build_envelope() or align_production().

    Returns
    -------
    pd.DataFrame with month_num, p10, p50, p90, n_wells.
    """
    if {"well_name", "month_num", "oil_sm3"}.issubset(envelope.columns):
        return build_cumulative_envelope(envelope)

    result = envelope.copy()
    for col in ["p10", "p50", "p90"]:
        result[col] = result[col].cumsum()
    return result
