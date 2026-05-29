import pandas as pd
import pytest

from norwell.forecast.build_envelope import (
    align_production,
    align_cumulative_by_operation_days,
    build_envelope,
    build_cumulative_envelope,
    build_cumulative_envelope_by_days,
    cumulative_envelope,
    extend_cumulative_envelope,
)


def make_analogues(wells: list) -> pd.DataFrame:
    return pd.DataFrame([
        {"well_name": w, "rank": i + 1, "similarity_score": 1.0 - i * 0.1}
        for i, w in enumerate(wells)
    ])


def make_production(rows: list) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["name", "year", "month", "oil"])


def make_production_op(rows: list) -> pd.DataFrame:
    return pd.DataFrame(
        rows,
        columns=[
            "well_name", "date", "oil_sm3", "gas_sm3", "condensate_sm3", "operation_days",
        ],
    )


# ---------------------------------------------------------------------------
# align_production
# ---------------------------------------------------------------------------

class TestAlignProduction:
    def test_returns_dataframe_with_required_columns(self):
        analogues = make_analogues(["WELL-A"])
        prod = make_production([("WELL-A", 2020, 1, 1000), ("WELL-A", 2020, 2, 900)])
        result = align_production(analogues, prod)
        assert set(["well_name", "month_num", "oil_sm3", "rate_sm3_per_day", "similarity_score", "rank"]).issubset(result.columns)

    def test_month_num_starts_at_1(self):
        analogues = make_analogues(["WELL-A"])
        prod = make_production([("WELL-A", 2020, 1, 1000), ("WELL-A", 2020, 2, 900)])
        result = align_production(analogues, prod)
        assert result["month_num"].min() == 1

    def test_zero_oil_months_retained(self):
        analogues = make_analogues(["WELL-A"])
        prod = make_production([
            ("WELL-A", 2020, 1, 1000),
            ("WELL-A", 2020, 2, 0),     # zero — should be retained
            ("WELL-A", 2020, 3, 800),
        ])
        result = align_production(analogues, prod)
        assert len(result) == 3
        assert list(result["month_num"]) == [1, 2, 3]
        assert list(result["oil_sm3"]) == [1000.0, 0.0, 800.0]
        assert result["rate_sm3_per_day"].iloc[0] == pytest.approx(1000.0 / 31.0)
        assert result["rate_sm3_per_day"].iloc[1] == pytest.approx(0.0)
        assert result["rate_sm3_per_day"].iloc[2] == pytest.approx(800.0 / 31.0)

    def test_rate_sm3_per_day_uses_calendar_days(self):
        analogues = make_analogues(["WELL-A"])
        prod = make_production([
            ("WELL-A", 2020, 1, 310.0),
            ("WELL-A", 2020, 4, 300.0),
        ])
        result = align_production(analogues, prod)
        assert result["rate_sm3_per_day"].iloc[0] == pytest.approx(10.0)
        assert result["rate_sm3_per_day"].iloc[1] == pytest.approx(10.0)

    def test_n_analogues_limits_wells(self):
        analogues = make_analogues(["WELL-A", "WELL-B", "WELL-C"])
        prod = make_production([
            ("WELL-A", 2020, 1, 1000),
            ("WELL-B", 2020, 1, 800),
            ("WELL-C", 2020, 1, 600),
        ])
        result = align_production(analogues, prod, n_analogues=2)
        assert set(result["well_name"].unique()) == {"WELL-A", "WELL-B"}

    def test_well_not_in_production_data_skipped(self):
        analogues = make_analogues(["WELL-A", "WELL-Z"])
        prod = make_production([("WELL-A", 2020, 1, 1000)])
        result = align_production(analogues, prod)
        assert "WELL-Z" not in result["well_name"].values

    def test_empty_analogues_returns_empty_dataframe(self):
        analogues = make_analogues([])
        prod = make_production([("WELL-A", 2020, 1, 1000)])
        result = align_production(analogues, prod)
        assert len(result) == 0


# ---------------------------------------------------------------------------
# build_envelope
# ---------------------------------------------------------------------------

class TestBuildEnvelope:
    def _make_aligned(self):
        # Two wells: WELL-A produces 3 months, WELL-B produces 2 months
        return pd.DataFrame([
            {"well_name": "WELL-A", "month_num": 1, "oil_sm3": 1000.0, "rate_sm3_per_day": 32.26, "similarity_score": 0.9, "rank": 1},
            {"well_name": "WELL-A", "month_num": 2, "oil_sm3":  800.0, "rate_sm3_per_day": 27.59, "similarity_score": 0.9, "rank": 1},
            {"well_name": "WELL-A", "month_num": 3, "oil_sm3":  600.0, "rate_sm3_per_day": 19.35, "similarity_score": 0.9, "rank": 1},
            {"well_name": "WELL-B", "month_num": 1, "oil_sm3":  500.0, "rate_sm3_per_day": 16.13, "similarity_score": 0.7, "rank": 2},
            {"well_name": "WELL-B", "month_num": 2, "oil_sm3":  400.0, "rate_sm3_per_day": 13.79, "similarity_score": 0.7, "rank": 2},
        ])

    def test_returns_dataframe_with_required_columns(self):
        result = build_envelope(self._make_aligned())
        assert set(["month_num", "p10", "p50", "p90", "n_wells"]).issubset(result.columns)

    def test_sorted_by_month_num(self):
        result = build_envelope(self._make_aligned())
        assert list(result["month_num"]) == sorted(result["month_num"])

    def test_p10_gte_p50_gte_p90(self):
        # SPE convention: P10 = optimistic (high), P90 = pessimistic (low)
        result = build_envelope(self._make_aligned())
        assert (result["p10"] >= result["p50"]).all()
        assert (result["p50"] >= result["p90"]).all()

    def test_n_wells_decreases_when_wells_drop_off(self):
        result = build_envelope(self._make_aligned())
        n_month1 = result[result["month_num"] == 1]["n_wells"].iloc[0]
        n_month3 = result[result["month_num"] == 3]["n_wells"].iloc[0]
        assert n_month1 == 2   # both wells contribute at month 1
        assert n_month3 == 1   # only WELL-A contributes at month 3

    def test_empty_aligned_returns_empty_dataframe(self):
        empty = pd.DataFrame(columns=["well_name", "month_num", "oil_sm3", "rate_sm3_per_day", "similarity_score", "rank"])
        result = build_envelope(empty)
        assert len(result) == 0

    def test_single_well_p10_equals_p50_equals_p90(self):
        aligned = pd.DataFrame([
            {"well_name": "WELL-A", "month_num": 1, "oil_sm3": 1000.0, "rate_sm3_per_day": 40.0, "similarity_score": 1.0, "rank": 1},
        ])
        result = build_envelope(aligned)
        row = result.iloc[0]
        assert row["p10"] == row["p50"] == row["p90"] == pytest.approx(40.0)

    def test_default_uses_rate_sm3_per_day_when_present(self):
        aligned = pd.DataFrame([
            {"well_name": "WELL-A", "month_num": 1, "oil_sm3": 3100.0, "rate_sm3_per_day": 10.0, "similarity_score": 1.0, "rank": 1},
            {"well_name": "WELL-B", "month_num": 1, "oil_sm3": 6200.0, "rate_sm3_per_day": 20.0, "similarity_score": 1.0, "rank": 2},
        ])
        result = build_envelope(aligned)
        assert result.loc[result["month_num"] == 1, "p50"].iloc[0] == pytest.approx(15.0)


# ---------------------------------------------------------------------------
# align_cumulative_by_operation_days + build_cumulative_envelope_by_days
# ---------------------------------------------------------------------------

class TestOperationTimeEnvelope:
    def test_align_operation_days_returns_required_columns(self):
        analogues = make_analogues(["WELL-A"])
        prod = make_production_op([
            ("WELL-A", "2020-01-01", 100.0, 0.0, 0.0, 20.0),
            ("WELL-A", "2020-02-01", 100.0, 0.0, 0.0, 10.0),
        ])
        result = align_cumulative_by_operation_days(analogues, prod, day_step=10)
        assert set(["well_name", "day_num", "cumulative_sm3", "similarity_score", "rank"]).issubset(result.columns)

    def test_duplicate_well_month_rows_sum_volume_and_max_operation_days(self):
        analogues = make_analogues(["WELL-A"])
        prod = make_production_op([
            ("WELL-A", "2020-01-01", 100.0, 0.0, 0.0, 20.0),
            ("WELL-A", "2020-01-01", 200.0, 0.0, 0.0, 15.0),
            ("WELL-A", "2020-02-01", 100.0, 0.0, 0.0, 10.0),
        ])
        result = align_cumulative_by_operation_days(analogues, prod, day_step=10)
        assert list(result["day_num"]) == [0, 10, 20, 30]
        assert list(result["cumulative_sm3"]) == [0.0, 150.0, 300.0, 400.0]

    def test_each_curve_starts_at_day_zero_with_zero_cumulative(self):
        analogues = make_analogues(["WELL-A", "WELL-B"])
        prod = make_production_op([
            ("WELL-A", "2020-01-01", 100.0, 0.0, 0.0, 20.0),
            ("WELL-A", "2020-02-01", 100.0, 0.0, 0.0, 10.0),
            ("WELL-B", "2020-01-01", 200.0, 0.0, 0.0, 40.0),
            ("WELL-B", "2020-02-01", 100.0, 0.0, 0.0, 20.0),
        ])
        result = align_cumulative_by_operation_days(analogues, prod, day_step=10)
        first_points = result.sort_values(["well_name", "day_num"]).groupby("well_name", as_index=False).first()
        assert (first_points["day_num"] == 0).all()
        assert (first_points["cumulative_sm3"] == 0.0).all()

    def test_wells_without_positive_operation_days_are_skipped(self):
        analogues = make_analogues(["WELL-A"])
        prod = make_production_op([
            ("WELL-A", "2020-01-01", 100.0, 0.0, 0.0, 0.0),
            ("WELL-A", "2020-02-01", 100.0, 0.0, 0.0, 0.0),
        ])
        result = align_cumulative_by_operation_days(analogues, prod, day_step=10)
        assert result.empty

    def test_build_cumulative_envelope_by_days_orders_percentiles(self):
        aligned = pd.DataFrame([
            {"well_name": "A", "day_num": 30, "cumulative_sm3": 1000.0, "similarity_score": 1.0, "rank": 1},
            {"well_name": "B", "day_num": 30, "cumulative_sm3": 500.0,  "similarity_score": 0.9, "rank": 2},
            {"well_name": "A", "day_num": 60, "cumulative_sm3": 1500.0, "similarity_score": 1.0, "rank": 1},
        ])
        env = build_cumulative_envelope_by_days(aligned)
        assert list(env["day_num"]) == [30, 60]
        assert (env["p10"] >= env["p50"]).all()
        assert (env["p50"] >= env["p90"]).all()

    def test_envelope_well_count_does_not_increase_with_time(self):
        analogues = make_analogues(["WELL-A", "WELL-B"])
        prod = make_production_op([
            ("WELL-A", "2020-01-01", 100.0, 0.0, 0.0, 30.0),
            ("WELL-A", "2020-02-01", 100.0, 0.0, 0.0, 30.0),
            ("WELL-B", "2020-01-01", 120.0, 0.0, 0.0, 30.0),
            ("WELL-B", "2020-02-01", 120.0, 0.0, 0.0, 30.0),
            ("WELL-B", "2020-03-01", 120.0, 0.0, 0.0, 30.0),
            ("WELL-B", "2020-04-01", 120.0, 0.0, 0.0, 30.0),
        ])
        aligned = align_cumulative_by_operation_days(analogues, prod, day_step=30)
        env = build_cumulative_envelope_by_days(aligned)
        assert (env["n_wells"].diff().dropna() <= 0).all()


# ---------------------------------------------------------------------------
# cumulative_envelope
# ---------------------------------------------------------------------------

class TestCumulativeEnvelope:
    def _make_aligned(self):
        return pd.DataFrame([
            {"well_name": "WELL-A", "month_num": 1, "oil_sm3": 100.0, "rate_sm3_per_day": 10.0, "similarity_score": 1.0, "rank": 1},
            {"well_name": "WELL-A", "month_num": 2, "oil_sm3": 50.0,  "rate_sm3_per_day": 5.0,  "similarity_score": 1.0, "rank": 1},
            {"well_name": "WELL-B", "month_num": 1, "oil_sm3": 0.0,   "rate_sm3_per_day": 0.0,  "similarity_score": 1.0, "rank": 2},
            {"well_name": "WELL-B", "month_num": 2, "oil_sm3": 200.0, "rate_sm3_per_day": 20.0, "similarity_score": 1.0, "rank": 2},
        ])

    def test_cumulative_is_monotonically_increasing(self):
        result = build_cumulative_envelope(self._make_aligned())
        assert (result["p50"].diff().dropna() >= 0).all()

    def test_cumulative_percentiles_are_based_on_per_well_cumulative(self):
        result = build_cumulative_envelope(self._make_aligned())
        month2 = result[result["month_num"] == 2].iloc[0]
        # Per-well cumulative at month 2: WELL-A=150, WELL-B=200
        assert month2["p50"] == pytest.approx(175.0)
        assert month2["p90"] == pytest.approx(155.0)
        assert month2["p10"] == pytest.approx(195.0)

    def test_cumulative_envelope_accepts_aligned_input(self):
        result = cumulative_envelope(self._make_aligned())
        month2 = result[result["month_num"] == 2].iloc[0]
        assert month2["p50"] == pytest.approx(175.0)

    def test_extend_cumulative_envelope_appends_extrapolated_tail(self):
        base = build_cumulative_envelope(self._make_aligned())
        tail = pd.DataFrame([
            {"month_num": 1, "p10": 90.0, "p50": 50.0, "p90": 10.0, "n_wells": 2},
            {"month_num": 2, "p10": 80.0, "p50": 40.0, "p90": 5.0, "n_wells": 2},
            {"month_num": 3, "p10": 70.0, "p50": 30.0, "p90": 4.0, "n_wells": 0},
        ])
        result = extend_cumulative_envelope(base, tail)
        month3 = result[result["month_num"] == 3].iloc[0]
        assert month3["p50"] == pytest.approx(base["p50"].iloc[-1] + 30.0)
