import pandas as pd
import pytest

from norwell.normalize.clean_production import clean_production
from norwell.normalize.clean_production import (
    add_monthly_qc_flags,
    add_content_from_sodir,
    summarize_monthly_qc,
    summarize_flagged_wellbores,
    remove_flagged_wellbores,
    clean_production_with_qc,
)


def _make_raw():
    return pd.DataFrame({
        "name":             ["WELL-A", "WELL-A", "WELL-B"],
        "field":            ["MARIA", "MARIA", "MARIA"],
        "npdId":            [100, 100, 200],
        "year":             [2018, 2018, 2018],
        "month":            [1, 2, 1],
        "operationTime":    ["13.7", " ", "20.0"],
        "operationTimeUom": ["d", "d", "d"],
        "wellStatus":       ["producing", " ", "producing"],
        "oil":              [12680, 0, 5000],
        "oilUom":           ["Sm3", "Sm3", "Sm3"],
        "gas":              [805954, 0, 300000],
        "gasUom":           ["Sm3", "Sm3", "Sm3"],
        "condensate":       [" ", " ", " "],
        "condensateUom":    ["Sm3", "Sm3", "Sm3"],
        "water":            [0, 17, 50],
        "waterUom":         ["Sm3", "Sm3", "Sm3"],
    })


class TestCleanProduction:
    def test_columns_renamed(self):
        result = clean_production(_make_raw())
        assert "well_name" in result.columns
        assert "name" not in result.columns
        assert "oil_sm3" in result.columns
        assert "oil" not in result.columns

    def test_unit_columns_dropped(self):
        result = clean_production(_make_raw())
        uom_cols = [c for c in result.columns if "Uom" in c]
        assert uom_cols == []

    def test_date_column_created(self):
        result = clean_production(_make_raw())
        assert "date" in result.columns
        assert pd.api.types.is_datetime64_any_dtype(result["date"])

    def test_numeric_coercion(self):
        result = clean_production(_make_raw())
        # operationTime " " should become 0.0
        assert result["operation_days"].dtype == float
        # condensate " " should become 0.0
        assert result["condensate_sm3"].dtype == float

    def test_sorted_by_well_and_date(self):
        result = clean_production(_make_raw())
        assert list(result["well_name"]) == ["WELL-A", "WELL-A", "WELL-B"]
        assert list(result["month"]) == [1, 2, 1]

    def test_all_wells_kept(self):
        result = clean_production(_make_raw())
        assert set(result["well_name"]) == {"WELL-A", "WELL-B"}


def _make_clean_qc_input():
    return pd.DataFrame({
        "well_name": ["W1", "W2", "W3", "W4", "W5", "W6"],
        "field": ["TEST"] * 6,
        "npdid": [1, 2, 3, 4, 5, 6],
        "year": [2020] * 6,
        "month": [1, 2, 3, 4, 5, 6],
        "date": pd.to_datetime([
            "2020-01-01", "2020-02-01", "2020-03-01",
            "2020-04-01", "2020-05-01", "2020-06-01",
        ]),
        "oil_sm3": [1000.0, -1.0, 100.0, 2_000_000.0, 20.0, 10.0],
        "gas_sm3": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "water_sm3": [0.0, 0.0, 0.0, 0.0, 5.0, 0.0],
        "condensate_sm3": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "operation_days": [10.0, 10.0, 2.0, 2.0, 0.0, -1.0],
        "well_status": ["producing"] * 6,
    })


class TestMonthlyQcFlags:
    def test_adds_daily_rates_and_requested_flags(self):
        df = _make_clean_qc_input()
        result = add_monthly_qc_flags(df, daily_rate_limit_sm3_per_day=6000.0)

        required_cols = {
            "oil_rate_sm3_per_day", "gas_rate_sm3_per_day", "water_rate_sm3_per_day",
            "qc_flag_operation_days_out_of_range",
            "qc_flag_negative_volume",
            "qc_redflag_impossible_volume",
            "qc_redflag_impossible_columns",
            "qc_flag_daily_rate_above_limit",
            "qc_flag_content_zero_lifetime",
            "qc_flag_any",
        }
        assert required_cols.issubset(result.columns)

        # W1: valid month
        assert not bool(result.loc[0, "qc_flag_any"])

        # W2: negative volume
        assert bool(result.loc[1, "qc_flag_negative_volume"])

        # W3: low operation_days is allowed when non-negative (rule removed)
        assert not bool(result.loc[2, "qc_flag_operation_days_out_of_range"])

        # W4: impossible monthly oil volume is redflagged
        assert result.loc[3, "oil_rate_sm3_per_day"] == pytest.approx(1_000_000.0)
        assert bool(result.loc[3, "qc_redflag_impossible_volume"])
        assert result.loc[3, "qc_redflag_impossible_columns"] == "oil_sm3>1000000"
        assert not bool(result.loc[3, "qc_flag_daily_rate_above_limit"])

        # W5: operation_days == 0 is accepted by updated rule
        assert not bool(result.loc[4, "qc_flag_operation_days_out_of_range"])
        assert pd.isna(result.loc[4, "oil_rate_sm3_per_day"])

        # W6: operation_days < 0 -> out-of-range
        assert bool(result.loc[5, "qc_flag_operation_days_out_of_range"])

    def test_content_zero_lifetime_flag(self):
        df = pd.DataFrame({
            "well_name": ["W1", "W1", "W2", "W2", "W3", "W3"],
            "content": [
                "OIL", "OIL", "GAS", "GAS", "GAS/CONDENSATE", "GAS/CONDENSATE",
            ],
            "year": [2020] * 6,
            "month": [1, 2, 1, 2, 1, 2],
            "date": pd.to_datetime([
                "2020-01-01", "2020-02-01", "2020-01-01",
                "2020-02-01", "2020-01-01", "2020-02-01",
            ]),
            "oil_sm3": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "gas_sm3": [0.0, 0.0, 0.0, 10.0, 0.0, 0.0],
            "water_sm3": [0.0] * 6,
            "condensate_sm3": [0.0] * 6,
            "operation_days": [10.0] * 6,
        })

        result = add_monthly_qc_flags(df)

        assert bool(result.loc[0, "qc_flag_content_zero_lifetime"])
        assert bool(result.loc[1, "qc_flag_content_zero_lifetime"])
        assert not bool(result.loc[2, "qc_flag_content_zero_lifetime"])
        assert not bool(result.loc[3, "qc_flag_content_zero_lifetime"])
        assert bool(result.loc[4, "qc_flag_content_zero_lifetime"])
        assert bool(result.loc[5, "qc_flag_content_zero_lifetime"])

    def test_summary_counts(self):
        df = _make_clean_qc_input()
        flagged = add_monthly_qc_flags(df, daily_rate_limit_sm3_per_day=6000.0)
        summary = summarize_monthly_qc(flagged)

        assert summary["rows_total"] == 6
        assert summary["qc_flag_negative_volume"] == 1
        assert summary["qc_redflag_impossible_volume"] == 1
        assert summary["qc_flag_daily_rate_above_limit"] == 0
        assert summary["qc_flag_operation_days_out_of_range"] == 1
        assert summary["rows_flagged_any"] == 3

    def test_clean_production_with_qc_returns_flags_and_summary(self):
        qc_df, qc_summary = clean_production_with_qc(_make_raw())

        assert "qc_flag_any" in qc_df.columns
        assert "oil_rate_sm3_per_day" in qc_df.columns
        assert qc_summary["rows_total"] == len(qc_df)
        assert "qc_flag_daily_rate_above_limit" in qc_summary

    def test_add_content_from_sodir_maps_exact_and_normalized_names(self):
        prod = pd.DataFrame({
            "well_name": ["6406/2-R-1 HT2", "WELL-B"],
            "oil_sm3": [0.0, 1.0],
        })
        sodir = pd.DataFrame({
            "wlbWellboreName": ["6406/2-R-1 H", "WELL-B"],
            "wlbContent": ["GAS/CONDENSATE", "OIL"],
        })

        result = add_content_from_sodir(prod, sodir)

        assert list(result["content"]) == ["GAS/CONDENSATE", "OIL"]

    def test_content_zero_lifetime_well_is_removed_entirely(self):
        prod = pd.DataFrame({
            "well_name": ["W1", "W1", "W2"],
            "field": ["TEST", "TEST", "TEST"],
            "npdid": [1, 1, 2],
            "year": [2020, 2020, 2020],
            "month": [1, 2, 1],
            "date": pd.to_datetime(["2020-01-01", "2020-02-01", "2020-01-01"]),
            "oil_sm3": [0.0, 0.0, 10.0],
            "gas_sm3": [0.0, 0.0, 0.0],
            "water_sm3": [5.0, 4.0, 0.0],
            "condensate_sm3": [0.0, 0.0, 0.0],
            "operation_days": [10.0, 10.0, 10.0],
            "well_status": ["producing", "producing", "producing"],
            "content": ["OIL", "OIL", "OIL"],
        })

        flagged = add_monthly_qc_flags(prod)
        filtered, removed = remove_flagged_wellbores(prod, flagged)

        assert "W1" not in set(filtered["well_name"])
        assert set(filtered["well_name"]) == {"W2"}
        assert set(removed["well_name"]) == {"W1"}

    def test_summarize_flagged_wellbores_groups_by_well(self):
        df = _make_clean_qc_input()
        flagged = add_monthly_qc_flags(df, daily_rate_limit_sm3_per_day=6000.0)

        summary = summarize_flagged_wellbores(flagged)

        assert set(summary["well_name"]) == {"W2", "W4", "W6"}
        assert int(summary.loc[summary["well_name"] == "W2", "negative_volume_months"].iloc[0]) == 1
        assert int(summary.loc[summary["well_name"] == "W4", "impossible_volume_months"].iloc[0]) == 1

    def test_remove_flagged_wellbores_drops_entire_wells(self):
        df = _make_clean_qc_input()
        flagged = add_monthly_qc_flags(df, daily_rate_limit_sm3_per_day=6000.0)

        filtered, removed = remove_flagged_wellbores(df, flagged)

        assert set(filtered["well_name"]) == {"W1", "W3", "W5"}
        assert set(removed["well_name"]) == {"W2", "W4", "W6"}
