"""
Chart functions for the norwell dashboard.

Most functions return matplotlib Figure objects (display with st.pyplot).
plot_cumulative_envelope returns a Plotly Figure (display with st.plotly_chart).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import plotly.graph_objects as go


# ── Colour palette ───────────────────────────────────────────────────────────
_P10_COLOR  = "#2ecc71"   # green  — optimistic  (SPE P10 = high case)
_P50_COLOR  = "#3498db"   # blue   — base case
_P90_COLOR  = "#e74c3c"   # red    — pessimistic (SPE P90 = low case)
_BAND_ALPHA = 0.15


# ── 1. Analogue ranking ──────────────────────────────────────────────────────

def plot_analogue_ranking(analogues_df: pd.DataFrame,
                          title: str = "Analogue ranking",
                          max_wells: int = 50) -> plt.Figure:
    """Horizontal bar chart of analogue similarity scores, colour-coded by quality."""
    df = analogues_df.sort_values("rank").head(max_wells)
    labels = df["well_name"].str.replace("6406/3-", "", regex=False)
    scores = df["similarity_score"]
    colors = [
        "#2ecc71" if s >= 0.6 else "#e67e22" if s >= 0.4 else "#e74c3c"
        for s in scores
    ]

    fig, ax = plt.subplots(figsize=(6, max(2.5, len(df) * 0.55)))
    bars = ax.barh(
        labels[::-1], scores[::-1],
        color=colors[::-1], edgecolor="white", height=0.55
    )
    for bar, score in zip(bars, scores[::-1]):
        ax.text(
            bar.get_width() + 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{score:.3f}", va="center", fontsize=9
        )

    ax.set_xlim(0, 1.15)
    ax.set_xlabel("Similarity score")
    ax.set_title(title)
    ax.axvline(0.5, color="grey", linestyle="--", linewidth=0.8, label="0.5 threshold")
    ax.legend(fontsize=8)
    ax.set_frame_on(False)
    ax.tick_params(left=False)
    plt.tight_layout()
    return fig


# ── 2. Parameter comparison ──────────────────────────────────────────────────

def plot_parameter_comparison(target: dict,
                               analogues_df: pd.DataFrame,
                               metadata_df: pd.DataFrame,
                               n_top: int = 3) -> plt.Figure:
    """
    Grouped bar chart comparing the planned well to the top N analogues
    on each numeric parameter.  Values are normalised to [0, 1] within
    the pool's min/max range so all parameters share the same axis.
    """
    params = [
        p for p in ["perm_avg", "poro_eff_avg", "water_sat_avg",
                     "effective_well_length_m", "kh_sum"]
        if p in target and p in metadata_df.columns
    ]
    top = analogues_df.head(n_top)

    def _norm(col, val):
        lo, hi = metadata_df[col].min(), metadata_df[col].max()
        return 0.5 if hi == lo else float(np.clip((val - lo) / (hi - lo), 0, 1))

    short_labels = {
        "perm_avg":                "Perm",
        "poro_eff_avg":            "Porosity",
        "water_sat_avg":           "Water sat",
        "effective_well_length_m": "Length (m)",
        "kh_sum":                  "KH (mD·m)",
    }
    analogue_colors = ["#2ecc71", "#3498db", "#e67e22", "#9b59b6"]

    x = np.arange(len(params))
    width = 0.18

    fig, ax = plt.subplots(figsize=(9, 3.5))

    # Planned well (red)
    target_vals = [_norm(p, target[p]) for p in params]
    ax.bar(x - width * n_top / 2, target_vals, width,
           label="Planned well", color="#e74c3c", alpha=0.85)

    # Top analogues
    for i, (_, row) in enumerate(top.iterrows()):
        vals = [_norm(p, row[p]) for p in params if p in row.index]
        short = row["well_name"].replace("6406/3-", "")
        ax.bar(
            x - width * n_top / 2 + width * (i + 1), vals, width,
            label=f"#{int(row['rank'])} {short} ({row['similarity_score']:.2f})",
            color=analogue_colors[i % len(analogue_colors)], alpha=0.85
        )

    ax.set_xticks(x)
    ax.set_xticklabels([short_labels.get(p, p) for p in params], fontsize=9)
    ax.set_ylabel("Normalised (0 = pool min, 1 = pool max)")
    ax.set_title("Planned well vs top analogues — parameter comparison")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.35)
    ax.set_frame_on(False)
    plt.tight_layout()
    return fig


# ── 3. Rate forecast (P10/P50/P90) ──────────────────────────────────────────

_LOW_WELL_THRESHOLD = 20
_LOW_WELL_COLOR     = "rgba(255,165,0,0.15)"   # light orange


def _add_low_well_shading(fig: go.Figure, envelope_df: pd.DataFrame) -> None:
    """Shade contiguous regions where n_wells < threshold in orange."""
    if "n_wells" not in envelope_df.columns:
        return
    low = envelope_df["n_wells"] < _LOW_WELL_THRESHOLD
    if not low.any():
        return

    # Find contiguous runs where n_wells < threshold
    in_run = False
    x0 = None
    annotated = False
    for _, row in envelope_df.iterrows():
        if low.loc[row.name] and not in_run:
            x0 = row["month_num"]
            in_run = True
        elif not low.loc[row.name] and in_run:
            fig.add_vrect(
                x0=x0, x1=row["month_num"],
                fillcolor=_LOW_WELL_COLOR, line_width=0,
                annotation_text="< 20 wells" if not annotated else "",
                annotation_position="top left",
                annotation_font_size=10,
                annotation_font_color="#b8860b",
            )
            annotated = True
            in_run = False
    if in_run:  # run extends to end of data
        fig.add_vrect(
            x0=x0, x1=envelope_df["month_num"].iloc[-1],
            fillcolor=_LOW_WELL_COLOR, line_width=0,
            annotation_text="< 20 wells" if not annotated else "",
            annotation_position="top left",
            annotation_font_size=10,
            annotation_font_color="#b8860b",
        )


def plot_rate_envelope(envelope_df: pd.DataFrame,
                       title: str = "Rate forecast",
                       ylabel: str = "Rate (Sm³/day)",
                       extrapolation_start: int = None,
                       aligned_df: pd.DataFrame = None) -> go.Figure:
    """Monthly P10/P50/P90 rate curves as an interactive Plotly figure.

    If aligned_df is provided, each analogue well's monthly rate is overlaid
    as a faint grey line — no legend entry, well name appears on hover.

    Regions where fewer than 20 wells contribute are shaded orange to
    indicate elevated uncertainty.
    """
    fig = go.Figure()

    # ── Analogue historical rate lines ────────────────────────────────────────
    if aligned_df is not None and not aligned_df.empty:
        vol_col = next((c for c in ["rate_sm3_per_day", "oil_sm3", "gas_sm3"] if c in aligned_df.columns), None)
        if vol_col:
            for well in aligned_df["well_name"].unique():
                wdf = aligned_df[aligned_df["well_name"] == well].sort_values("month_num")
                field_name = wdf["field"].iloc[0] if "field" in wdf.columns else ""
                hover_name = f"[{field_name}] {well}" if field_name else well
                fig.add_trace(go.Scatter(
                    x=wdf["month_num"], y=wdf[vol_col],
                    mode="lines",
                    line=dict(color="grey", width=1),
                    opacity=0.35,
                    name=hover_name,
                    showlegend=False,
                    hovertemplate=f"<b>{hover_name}</b><br>Month: %{{x}}<br>Rate: %{{y:,.2f}} Sm³/day<extra></extra>",
                ))

    def _add_rate_band(df, alpha=1.0, dash="solid", suffix=""):
        fig.add_trace(go.Scatter(
            x=pd.concat([df["month_num"], df["month_num"][::-1]]),
            y=pd.concat([df["p10"], df["p90"][::-1]]),
            fill="toself",
            fillcolor=f"rgba(52,152,219,{0.1 * alpha})",
            line=dict(color="rgba(0,0,0,0)"),
            showlegend=False,
            hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=df["month_num"], y=df["p10"],
            mode="lines", line=dict(color=f"rgba(46,204,113,{alpha})", width=1.5, dash=dash),
            name=f"P10{suffix}", showlegend=(suffix == ""),
            hovertemplate="P10<br>Month: %{x}<br>%{y:,.2f} Sm³/day<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=df["month_num"], y=df["p50"],
            mode="lines", line=dict(color=f"rgba(52,152,219,{alpha})", width=2.5, dash=dash),
            name=f"P50{suffix}", showlegend=(suffix == ""),
            hovertemplate="P50<br>Month: %{x}<br>%{y:,.2f} Sm³/day<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=df["month_num"], y=df["p90"],
            mode="lines", line=dict(color=f"rgba(231,76,60,{alpha})", width=1.5, dash=dash),
            name=f"P90{suffix}", showlegend=(suffix == ""),
            hovertemplate="P90<br>Month: %{x}<br>%{y:,.2f} Sm³/day<extra></extra>",
        ))

    if extrapolation_start is not None:
        hist   = envelope_df[envelope_df["month_num"] <= extrapolation_start]
        extrap = envelope_df[envelope_df["month_num"] >= extrapolation_start]
        _add_rate_band(hist, alpha=1.0, dash="solid")
        _add_rate_band(extrap, alpha=0.35, dash="dash", suffix=" (extrap.)")
        fig.add_vline(
            x=extrapolation_start, line_dash="dash", line_color="#555555", line_width=1.5,
            annotation_text="← Analogue data | Decline extrapolation →",
            annotation_position="top",
            annotation_font_size=11,
            annotation_font_color="#555555",
        )
    else:
        _add_rate_band(envelope_df)

    _add_low_well_shading(fig, envelope_df)

    fig.update_layout(
        title=title,
        xaxis_title="Months into production life",
        yaxis_title=ylabel,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0),
        margin=dict(t=50, r=20, b=90, l=20),
        height=420,
        plot_bgcolor="white",
        xaxis=dict(showgrid=True, gridcolor="#eeeeee"),
        yaxis=dict(showgrid=True, gridcolor="#eeeeee"),
    )
    return fig


# ── 4. Cumulative recovery ───────────────────────────────────────────────────

def plot_cumulative_envelope(cumulative_df: pd.DataFrame,
                              title: str = "Cumulative production forecast",
                              ylabel: str = "Cumulative oil + condensate (MSm³)",
                              aligned_df: pd.DataFrame = None,
                              extrapolation_start: int = None,
                              rate_df: pd.DataFrame = None) -> go.Figure:
    """
    Cumulative P10/P50/P90 envelope as an interactive Plotly figure.

    If aligned_df is provided, each analogue well's actual cumulative
    production is overlaid as a faint line — no legend entry, but well
    name appears on hover.

    If extrapolation_start is provided, a vertical dashed line marks the
    boundary between analogue data and the extrapolated decline projection.
    """
    fig = go.Figure()

    # ── Analogue historical lines (no legend, hover shows well name) ──────────
    if aligned_df is not None and not aligned_df.empty:
        vol_col = next((c for c in ["oil_sm3", "gas_sm3"] if c in aligned_df.columns), None)
        if vol_col:
            for well in aligned_df["well_name"].unique():
                wdf = aligned_df[aligned_df["well_name"] == well].sort_values("month_num")
                cum = wdf[vol_col].cumsum() / 1e6
                field_name = wdf["field"].iloc[0] if "field" in wdf.columns else ""
                hover_name = f"[{field_name}] {well}" if field_name else well
                fig.add_trace(go.Scatter(
                    x=wdf["month_num"], y=cum,
                    mode="lines",
                    line=dict(color="grey", width=1),
                    opacity=0.35,
                    name=hover_name,
                    showlegend=False,
                    hovertemplate=f"<b>{hover_name}</b><br>Month: %{{x}}<br>Cumulative: %{{y:.3f}} MSm³<extra></extra>",
                ))

    # ── P10/P50/P90 envelope ──────────────────────────────────────────────────
    def _add_envelope(df, alpha=1.0, dash="solid", suffix=""):
        fade = f"rgba(46,204,113,{alpha})"    # P10 green
        fade50 = f"rgba(52,152,219,{alpha})"  # P50 blue
        fade90 = f"rgba(231,76,60,{alpha})"   # P90 red

        # Shaded band between P90 and P10
        fig.add_trace(go.Scatter(
            x=pd.concat([df["month_num"], df["month_num"][::-1]]),
            y=pd.concat([df["p10"] / 1e6, df["p90"][::-1] / 1e6]),
            fill="toself",
            fillcolor=f"rgba(52,152,219,{0.1 * alpha / 1.0})",
            line=dict(color="rgba(0,0,0,0)"),
            showlegend=False,
            hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=df["month_num"], y=df["p10"] / 1e6,
            mode="lines", line=dict(color=fade, width=1.5, dash=dash),
            name=f"P10{suffix}", showlegend=(suffix == ""),
            hovertemplate="P10<br>Month: %{x}<br>%{y:.3f} MSm³<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=df["month_num"], y=df["p50"] / 1e6,
            mode="lines", line=dict(color=fade50, width=2.5, dash=dash),
            name=f"P50{suffix}", showlegend=(suffix == ""),
            hovertemplate="P50<br>Month: %{x}<br>%{y:.3f} MSm³<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=df["month_num"], y=df["p90"] / 1e6,
            mode="lines", line=dict(color=fade90, width=1.5, dash=dash),
            name=f"P90{suffix}", showlegend=(suffix == ""),
            hovertemplate="P90<br>Month: %{x}<br>%{y:.3f} MSm³<extra></extra>",
        ))

    if extrapolation_start is not None:
        hist   = cumulative_df[cumulative_df["month_num"] <= extrapolation_start]
        extrap = cumulative_df[cumulative_df["month_num"] >= extrapolation_start]
        _add_envelope(hist, alpha=1.0, dash="solid")
        _add_envelope(extrap, alpha=0.35, dash="dash", suffix=" (extrap.)")
        fig.add_vline(
            x=extrapolation_start, line_dash="dash", line_color="#555555", line_width=1.5,
            annotation_text="← Analogue data | Decline extrapolation →",
            annotation_position="top",
            annotation_font_size=11,
            annotation_font_color="#555555",
        )
    else:
        _add_envelope(cumulative_df)

    # Shade low-well-count regions using n_wells from rate_df (cumulative_df has no n_wells)
    if rate_df is not None and not rate_df.empty:
        _add_low_well_shading(fig, rate_df)

    fig.update_layout(
        title=title,
        xaxis_title="Months into production life",
        yaxis_title=ylabel,
        hovermode="x unified" if aligned_df is None or aligned_df.empty else "closest",
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0),
        margin=dict(t=50, r=20, b=90, l=20),
        height=420,
        plot_bgcolor="white",
        xaxis=dict(showgrid=True, gridcolor="#eeeeee"),
        yaxis=dict(showgrid=True, gridcolor="#eeeeee"),
    )
    return fig


def plot_cumulative_envelope_operation_days(
    cumulative_df: pd.DataFrame,
    title: str = "Cumulative forecast — operation time (days)",
    ylabel: str = "Cumulative production (MSm³)",
    aligned_df: pd.DataFrame = None,
) -> go.Figure:
    """
    Cumulative P10/P50/P90 envelope against cumulative operation time (days).

    Parameters
    ----------
    cumulative_df : pd.DataFrame
        Must contain columns: day_num, p10, p50, p90, n_wells.
    aligned_df : pd.DataFrame or None
        Optional well-level aligned curves with columns day_num, cumulative_sm3,
        well_name (and optionally field) for hover labels.
    """
    fig = go.Figure()

    # Optional analogue overlays on the operation-time axis
    if aligned_df is not None and not aligned_df.empty:
        required = {"well_name", "day_num", "cumulative_sm3"}
        if required.issubset(aligned_df.columns):
            for well in aligned_df["well_name"].unique():
                wdf = aligned_df[aligned_df["well_name"] == well].sort_values("day_num")
                field_name = wdf["field"].iloc[0] if "field" in wdf.columns else ""
                hover_name = f"[{field_name}] {well}" if field_name else well
                fig.add_trace(go.Scatter(
                    x=wdf["day_num"], y=wdf["cumulative_sm3"] / 1e6,
                    mode="lines",
                    line=dict(color="grey", width=1),
                    opacity=0.35,
                    name=hover_name,
                    showlegend=False,
                    hovertemplate=f"<b>{hover_name}</b><br>Days: %{{x}}<br>Cumulative: %{{y:.3f}} MSm³<extra></extra>",
                ))

    # Envelope band + lines
    fig.add_trace(go.Scatter(
        x=pd.concat([cumulative_df["day_num"], cumulative_df["day_num"][::-1]]),
        y=pd.concat([cumulative_df["p10"] / 1e6, cumulative_df["p90"][::-1] / 1e6]),
        fill="toself",
        fillcolor="rgba(52,152,219,0.1)",
        line=dict(color="rgba(0,0,0,0)"),
        showlegend=False,
        hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=cumulative_df["day_num"], y=cumulative_df["p10"] / 1e6,
        mode="lines", line=dict(color="rgba(46,204,113,1.0)", width=1.5),
        name="P10",
        hovertemplate="P10<br>Days: %{x}<br>%{y:.3f} MSm³<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=cumulative_df["day_num"], y=cumulative_df["p50"] / 1e6,
        mode="lines", line=dict(color="rgba(52,152,219,1.0)", width=2.5),
        name="P50",
        hovertemplate="P50<br>Days: %{x}<br>%{y:.3f} MSm³<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=cumulative_df["day_num"], y=cumulative_df["p90"] / 1e6,
        mode="lines", line=dict(color="rgba(231,76,60,1.0)", width=1.5),
        name="P90",
        hovertemplate="P90<br>Days: %{x}<br>%{y:.3f} MSm³<extra></extra>",
    ))

    # Reuse low-well shading helper by mapping day_num -> month_num key expected by helper
    shade_df = cumulative_df.rename(columns={"day_num": "month_num"})
    _add_low_well_shading(fig, shade_df)

    fig.update_layout(
        title=title,
        xaxis_title="Operation time (days)",
        yaxis_title=ylabel,
        hovermode="x unified" if aligned_df is None or aligned_df.empty else "closest",
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0),
        margin=dict(t=50, r=20, b=90, l=20),
        height=420,
        plot_bgcolor="white",
        xaxis=dict(showgrid=True, gridcolor="#eeeeee"),
        yaxis=dict(showgrid=True, gridcolor="#eeeeee"),
    )
    return fig


# ── 5. Saved-well comparison ─────────────────────────────────────────────────

def plot_comparison(saved_wells: list) -> plt.Figure:
    """
    Two-panel comparison of all saved well configurations:
      Left  — P50 cumulative lines overlaid (with P10–P90 shaded band)
      Right — Final cumulative P10/P50/P90 grouped bar chart
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    colors = plt.cm.tab10.colors
    n = len(saved_wells)

    # Left: overlaid cumulative P50 lines
    ax = axes[0]
    for i, w in enumerate(saved_wells):
        cum = w["cum"]
        x   = cum["month_num"]
        c   = colors[i % len(colors)]
        ax.fill_between(x, cum["p10"] / 1e6, cum["p90"] / 1e6,
                        alpha=0.08, color=c)
        ax.plot(x, cum["p50"] / 1e6, lw=2, label=w["name"], color=c)

    ax.set_xlabel("Months into production life — forecast")
    ax.set_ylabel("Cumulative oil + condensate (MSm³)")
    ax.set_title("P50 cumulative recovery — all saved wells")
    ax.legend(fontsize=8)
    ax.set_frame_on(False)

    # Right: final P10/P50/P90 grouped bars
    ax = axes[1]
    x      = np.arange(n)
    width  = 0.25
    names  = [w["name"] for w in saved_wells]
    p90_v  = [w["cum"]["p90"].iloc[-1] / 1e6 for w in saved_wells]
    p50_v  = [w["cum"]["p50"].iloc[-1] / 1e6 for w in saved_wells]
    p10_v  = [w["cum"]["p10"].iloc[-1] / 1e6 for w in saved_wells]

    ax.bar(x - width, p10_v, width, label="P10", color=_P10_COLOR, alpha=0.85)
    ax.bar(x,         p50_v, width, label="P50", color=_P50_COLOR, alpha=0.90)
    ax.bar(x + width, p90_v, width, label="P90", color=_P90_COLOR, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title("Final cumulative recovery — P10/P50/P90")
    ax.legend(fontsize=8)
    ax.set_frame_on(False)

    plt.tight_layout()
    return fig


def make_comparison_table(saved_wells: list) -> pd.DataFrame:
    """Summary table of forecast results for each saved well."""
    rows = []
    for w in saved_wells:
        cum = w["cum"]
        rows.append({
            "Well":       w["name"],
            "Wells in pool": len(w["ranked"]),
            "P90 (MSm³)": round(cum["p90"].iloc[-1] / 1e6, 3),
            "P50 (MSm³)": round(cum["p50"].iloc[-1] / 1e6, 3),
            "P10 (MSm³)": round(cum["p10"].iloc[-1] / 1e6, 3),
        })
    return pd.DataFrame(rows)


# ── 6. Historical production of analogue wells ───────────────────────────────

def plot_historical_production(production_df: pd.DataFrame,
                                analogues_df: pd.DataFrame,
                                n_analogues: int = None) -> plt.Figure:
    """Calendar-date oil production for each selected analogue well."""
    top = analogues_df.head(n_analogues) if n_analogues else analogues_df

    fig, ax = plt.subplots(figsize=(10, 4))
    tab10 = plt.cm.tab10.colors

    for i, (_, row) in enumerate(top.iterrows()):
        well = row["well_name"]
        df = production_df[production_df["well_name"] == well]
        df = df[df["oil_sm3"] > 0].sort_values("date")
        short = well.replace("6406/3-", "")
        ax.plot(
            df["date"], df["oil_sm3"],
            marker=".", markersize=4, lw=1.4,
            label=short,
            color=tab10[i % len(tab10)]
        )

    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("Date")
    ax.set_ylabel("Oil (Sm³/month)")
    ax.set_title("Historical production — selected analogue wells")
    ax.legend(fontsize=8, ncol=2)
    ax.set_frame_on(False)
    plt.tight_layout()
    return fig
