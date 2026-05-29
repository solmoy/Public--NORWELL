import pandas as pd
import pytest

from norwell.output.write_metadata import summarize_well


def _make_header(**overrides):
    base = {
        "well_name": "TEST-1 H",
        "field": "TESTFIELD",
        "source_file": "test.las",
        "depth_stop_m": 2002.0,
    }
    base.update(overrides)
    return base


def _make_curves(depths, perm_values, kh_values=None):
    data = {"permeability_mD": perm_values}
    if kh_values is not None:
        data["kh_mDm"] = kh_values
    return pd.DataFrame(data, index=pd.Index(depths, name="depth_m"))


class TestSummarizeWellKH:
    def test_kh_calculated_from_perm(self):
        # step_m = 0.5, so kh_i = perm_i * 0.5
        curves = _make_curves(
            depths=[2000.0, 2000.5, 2001.0],
            perm_values=[100.0, 200.0, 300.0],
        )
        row = summarize_well(_make_header(), curves)
        # kh per sample: 50, 100, 150
        assert row["kh_sum"] == pytest.approx(300.0, abs=0.01)
        assert row["kh_avg"] == pytest.approx(100.0, abs=0.01)
        assert row["kh_min"] == pytest.approx(50.0, abs=0.01)
        assert row["kh_max"] == pytest.approx(150.0, abs=0.01)

    def test_kh_from_las_curve(self):
        curves = _make_curves(
            depths=[2000.0, 2000.5, 2001.0],
            perm_values=[100.0, 200.0, 300.0],
            kh_values=[50.0, 120.0, 80.0],
        )
        row = summarize_well(_make_header(), curves)
        # Should use the LAS-provided kh_mDm, not compute from perm
        assert row["kh_sum"] == pytest.approx(250.0, abs=0.01)
        assert row["kh_avg"] == pytest.approx(250.0 / 3, abs=0.01)
        assert row["kh_min"] == pytest.approx(50.0, abs=0.01)
        assert row["kh_max"] == pytest.approx(120.0, abs=0.01)

    def test_kh_none_when_no_perm(self):
        curves = pd.DataFrame(
            {"porosity_effective": [0.2, 0.21]},
            index=pd.Index([2000.0, 2000.5], name="depth_m"),
        )
        row = summarize_well(_make_header(), curves)
        assert row["kh_sum"] is None
        assert row["kh_avg"] is None

    def test_kh_none_with_single_depth(self):
        curves = _make_curves(depths=[2000.0], perm_values=[100.0])
        row = summarize_well(_make_header(), curves)
        # Only 1 depth point — can't compute step_m
        assert row["kh_sum"] is None

    def test_kh_from_perm_uses_only_pay_flag_rows(self):
        curves = pd.DataFrame(
            {
                "permeability_mD": [100.0, 200.0, 300.0, 400.0],
                "pay_flag": [1, 0, 1, 0],
            },
            index=pd.Index([2000.0, 2000.5, 2001.0, 2001.5], name="depth_m"),
        )
        row = summarize_well(_make_header(), curves)
        # step_m = 0.5, pay rows are perm 100 and 300 => kh 50 and 150
        assert row["kh_sum"] == pytest.approx(200.0, abs=0.01)
        assert row["kh_avg"] == pytest.approx(100.0, abs=0.01)
        assert row["kh_min"] == pytest.approx(50.0, abs=0.01)
        assert row["kh_max"] == pytest.approx(150.0, abs=0.01)


class TestSummarizeWellEffectiveLength:
    def test_effective_length_uses_pay_flag_rows(self):
        curves = pd.DataFrame(
            {
                "permeability_mD": [100.0, 150.0, 120.0, 130.0],
                "pay_flag": [1, 0, 1, 0],
            },
            index=pd.Index([2000.0, 2000.5, 2001.0, 2001.5], name="depth_m"),
        )
        row = summarize_well(_make_header(), curves)
        # step_m = 0.5, pay rows = 2 => effective length = 1.0 m
        assert row["effective_well_length_m"] == pytest.approx(1.0, abs=0.01)

    def test_effective_length_zero_when_pay_flag_has_no_ones(self):
        curves = pd.DataFrame(
            {
                "permeability_mD": [100.0, 150.0, 120.0],
                "pay_flag": [0, 0, 0],
            },
            index=pd.Index([2000.0, 2000.5, 2001.0], name="depth_m"),
        )
        row = summarize_well(_make_header(), curves)
        assert row["effective_well_length_m"] == pytest.approx(0.0, abs=0.01)

    def test_effective_length_falls_back_when_no_pay_flag(self):
        curves = pd.DataFrame(
            {
                "permeability_mD": [100.0, 150.0, 120.0, 130.0],
            },
            index=pd.Index([2000.0, 2000.5, 2001.0, 2001.5], name="depth_m"),
        )
        row = summarize_well(_make_header(), curves)
        # step_m = 0.5, rows = 4 => effective length = 2.0 m
        assert row["effective_well_length_m"] == pytest.approx(2.0, abs=0.01)


class TestSummarizeWellPetrophysics:
    def test_petrophysics_stats_use_only_pay_flag_rows(self):
        curves = pd.DataFrame(
            {
                "permeability_mD": [100.0, 200.0, 300.0, 400.0],
                "porosity_effective": [0.10, 0.20, 0.30, 0.40],
                "porosity_total": [0.15, 0.25, 0.35, 0.45],
                "water_saturation": [0.60, 0.50, 0.40, 0.30],
                "pay_flag": [1, 0, 1, 0],
            },
            index=pd.Index([2000.0, 2000.5, 2001.0, 2001.5], name="depth_m"),
        )
        row = summarize_well(_make_header(), curves)

        # Only pay rows (idx 0 and 2) should be used
        assert row["perm_avg"] == pytest.approx(200.0, abs=0.01)
        assert row["perm_min"] == pytest.approx(100.0, abs=0.01)
        assert row["perm_max"] == pytest.approx(300.0, abs=0.01)

        assert row["poro_eff_avg"] == pytest.approx(0.20, abs=0.0001)
        assert row["poro_eff_min"] == pytest.approx(0.10, abs=0.0001)
        assert row["poro_eff_max"] == pytest.approx(0.30, abs=0.0001)

        assert row["poro_total_avg"] == pytest.approx(0.25, abs=0.0001)
        assert row["poro_total_min"] == pytest.approx(0.15, abs=0.0001)
        assert row["poro_total_max"] == pytest.approx(0.35, abs=0.0001)

        assert row["water_sat_avg"] == pytest.approx(0.50, abs=0.0001)
        assert row["water_sat_min"] == pytest.approx(0.40, abs=0.0001)
        assert row["water_sat_max"] == pytest.approx(0.60, abs=0.0001)
