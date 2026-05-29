"""
Dashboard-wide constants: slider configuration and chart colours.
"""

SLIDER_CONFIG = {
    "perm_avg": {
        "label":         "Average permeability (mD)",
        "min":           0.0,
        "max":           2_000.0,
        "default_range": (0.0, 2000.0),
        "step":          1.0,
    },
    "poro_eff_avg": {
        "label":         "Average effective porosity",
        "min":           0.0,
        "max":           1.0,
        "default_range": (0.0, 1.0),
        "step":          0.01,
    },
    "water_sat_avg": {
        "label":         "Average water saturation",
        "min":           0.0,
        "max":           1.0,
        "default_range": (0.0, 1.0),
        "step":          0.01,
    },
    "effective_well_length_m": {
        "label":         "Effective well length (m)",
        "min":           200,
        "max":           5_000,
        "default_range": (1_000, 2_000),
        "step":          50,
    },
    "well_md_m": {
        "label":         "Total Depth (m RKB)",
        "min":           0,
        "max":           10_000,
        "default_range": (0, 10_000),
        "step":          10,
    },
    "tvd_m": {
        "label":         "Total Vertical Depth (m RKB)",
        "min":           0,
        "max":           10_000,
        "default_range": (0, 10_000),
        "step":          10,
    },
    "kh_sum": {
        "label":         "KH — permeability × net pay (mD·m)",
        "min":           0,
        "max":           500_000,
        "default_range": (20_000, 100_000),
        "step":          500,
    },
}

CHART_COLORS = {
    "p90":  "#2ecc71",   # green  — optimistic
    "p50":  "#3498db",   # blue   — base case
    "p10":  "#e74c3c",   # red    — pessimistic
    "band": "#3498db",
    "good": "#2ecc71",
    "mid":  "#e67e22",
    "poor": "#e74c3c",
}
