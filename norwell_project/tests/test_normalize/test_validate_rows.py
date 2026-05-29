import numpy as np
import pandas as pd
import pytest

from norwell.normalize.validate_rows import drop_empty_rows, filter_outliers

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

RANGES = {
    "default": {
        "permeability_mD":    {"min": 0.001, "max": 5000},
        "porosity_effective": {"min": 0.0,   "max": 0.40},
        "water_saturation":   {"min": 0.0,   "max": 1.0},
    },
    "sandstone": {
        "permeability_mD":    {"min": 0.01,  "max": 5000},
        "porosity_effective": {"min": 0.05,  "max": 0.35},
        "water_saturation":   {"min": 0.05,  "max": 0.95},
    },
}


def make_df(**kwargs) -> pd.DataFrame:
    return pd.DataFrame(kwargs)


# ---------------------------------------------------------------------------
# drop_empty_rows
# ---------------------------------------------------------------------------

class TestDropEmptyRows:
    def test_drops_row_where_all_key_curves_are_nan(self):
        df = make_df(
            permeability_mD=[1.0, None, 5.0],
            porosity_effective=[0.2, None, None],
            water_saturation=[None, None, 0.3],
        )
        result = drop_empty_rows(df)
        assert len(result) == 2   # middle row has all key curves None

    def test_drops_all_rows_when_all_nan(self):
        df = make_df(
            permeability_mD=[None, None],
            porosity_effective=[None, None],
            porosity_total=[None, None],
            water_saturation=[None, None],
        )
        assert len(drop_empty_rows(df)) == 0

    def test_keeps_all_rows_with_values(self):
        df = make_df(
            permeability_mD=[1.0, 2.0, 3.0],
            porosity_effective=[0.1, 0.2, 0.3],
        )
        assert len(drop_empty_rows(df)) == 3

    def test_ignores_non_key_columns(self):
        # Only non-key column has data — row should still be dropped
        df = make_df(
            permeability_mD=[None],
            porosity_effective=[None],
            porosity_total=[None],
            water_saturation=[None],
            some_other_curve=[999.0],
        )
        assert len(drop_empty_rows(df)) == 0


# ---------------------------------------------------------------------------
# filter_outliers
# ---------------------------------------------------------------------------

class TestFilterOutliers:
    def test_sets_out_of_range_values_to_nan(self):
        df = make_df(
            permeability_mD=[0.0005, 1.0, 6000.0],
            porosity_effective=[0.2, 0.2, 0.2],
        )
        result = filter_outliers(df, RANGES, lithology=None)
        # All 3 rows are kept (poro_effective is still valid for rows 0 and 2),
        # but out-of-range perm values are set to NaN.
        assert len(result) == 3
        assert pd.isna(result["permeability_mD"].iloc[0])   # 0.0005 below min
        assert result["permeability_mD"].iloc[1] == pytest.approx(1.0)
        assert pd.isna(result["permeability_mD"].iloc[2])   # 6000 above max

    def test_sandstone_bounds_are_stricter(self):
        # poro_effective=0.02 is valid for default (min=0.0) but not sandstone (min=0.05)
        df = make_df(
            permeability_mD=[10.0, 10.0],
            porosity_effective=[0.02, 0.20],
        )
        result = filter_outliers(df, RANGES, lithology="sandstone")
        assert len(result) == 2
        assert pd.isna(result["porosity_effective"].iloc[0])
        assert result["porosity_effective"].iloc[1] == pytest.approx(0.20)

    def test_unknown_lithology_falls_back_to_default(self):
        df = make_df(permeability_mD=[1.0], porosity_effective=[0.2])
        result = filter_outliers(df, RANGES, lithology="limestone")
        assert len(result) == 1

    def test_removes_non_positive_permeability(self):
        df = make_df(
            permeability_mD=[-1.0, 0.0, 5.0],
            porosity_effective=[0.2, 0.2, 0.2],
        )
        result = filter_outliers(df, RANGES, lithology=None)
        # Rows with bad perm are kept (poro is valid), but perm is NaN'd
        assert len(result) == 3
        assert pd.isna(result["permeability_mD"].iloc[0])
        assert pd.isna(result["permeability_mD"].iloc[1])
        assert result["permeability_mD"].iloc[2] == pytest.approx(5.0)

    def test_missing_columns_do_not_raise(self):
        df = make_df(permeability_mD=[1.0, 2.0])
        result = filter_outliers(df, RANGES, lithology=None)
        assert len(result) == 2
