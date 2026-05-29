import numpy as np
import pandas as pd
import pytest

from norwell.select.score_analogues import score_analogues, DEFAULT_WEIGHTS


def make_metadata(rows: list) -> pd.DataFrame:
    """Build a minimal metadata DataFrame from a list of dicts."""
    return pd.DataFrame(rows)


WELLS = [
    {
        "well_name": "WELL-A",
        "status": "PRODUCING",
        "perm_avg": 10.0,
        "poro_eff_avg": 0.15,
        "water_sat_avg": 0.30,
        "effective_well_length_m": 1000.0,
        "reservoir_formation": "Garn Formation",
        "depositional_environment": "Braided delta",
    },
    {
        "well_name": "WELL-B",
        "status": "PRODUCING",
        "perm_avg": 100.0,
        "poro_eff_avg": 0.20,
        "water_sat_avg": 0.15,
        "effective_well_length_m": 2000.0,
        "reservoir_formation": "Garn Formation",
        "depositional_environment": "Braided delta",
    },
    {
        "well_name": "WELL-C",
        "status": "INJECTING",
        "perm_avg": 50.0,
        "poro_eff_avg": 0.18,
        "water_sat_avg": 0.20,
        "effective_well_length_m": 1500.0,
        "reservoir_formation": "Garn Formation",
        "depositional_environment": "Braided delta",
    },
]


class TestScoreAnalogues:
    def test_returns_dataframe_with_score_and_rank(self):
        md = make_metadata(WELLS)
        target = {"perm_avg": 90.0, "water_sat_avg": 0.15}
        result = score_analogues(target, md)
        assert "similarity_score" in result.columns
        assert "rank" in result.columns

    def test_injectors_excluded_by_default(self):
        md = make_metadata(WELLS)
        target = {"perm_avg": 50.0}
        result = score_analogues(target, md, exclude_injectors=True)
        assert "WELL-C" not in result["well_name"].values

    def test_injectors_included_when_flag_off(self):
        md = make_metadata(WELLS)
        target = {"perm_avg": 50.0}
        result = score_analogues(target, md, exclude_injectors=False)
        assert "WELL-C" in result["well_name"].values

    def test_scores_are_between_0_and_1(self):
        md = make_metadata(WELLS)
        target = {"perm_avg": 50.0, "water_sat_avg": 0.20}
        result = score_analogues(target, md)
        assert (result["similarity_score"].dropna() >= 0).all()
        assert (result["similarity_score"].dropna() <= 1).all()

    def test_rank_1_has_highest_score(self):
        md = make_metadata(WELLS)
        target = {"perm_avg": 95.0, "water_sat_avg": 0.15}
        result = score_analogues(target, md)
        top = result[result["rank"] == 1].iloc[0]
        assert top["similarity_score"] == result["similarity_score"].max()

    def test_exact_perm_match_scores_higher(self):
        # Target exactly matches WELL-B perm — WELL-B should rank above WELL-A
        md = make_metadata(WELLS)
        target = {"perm_avg": 100.0}
        result = score_analogues(target, md)
        rank_b = result.loc[result["well_name"] == "WELL-B", "rank"].iloc[0]
        rank_a = result.loc[result["well_name"] == "WELL-A", "rank"].iloc[0]
        assert rank_b < rank_a

    def test_categorical_match_boosts_score(self):
        # Add a well with a different formation — should rank lower
        wells_extra = WELLS[:2] + [{
            "well_name": "WELL-D",
            "status": "PRODUCING",
            "perm_avg": 100.0,   # same perm as WELL-B
            "poro_eff_avg": 0.20,
            "water_sat_avg": 0.15,
            "effective_well_length_m": 2000.0,
            "reservoir_formation": "Other Formation",
            "depositional_environment": "Fluvial",
        }]
        md = make_metadata(wells_extra)
        target = {
            "perm_avg": 100.0,
            "reservoir_formation": "Garn Formation",
        }
        result = score_analogues(target, md)
        rank_b = result.loc[result["well_name"] == "WELL-B", "rank"].iloc[0]
        rank_d = result.loc[result["well_name"] == "WELL-D", "rank"].iloc[0]
        assert rank_b < rank_d   # Garn match should score higher

    def test_missing_target_parameter_is_skipped(self):
        # Omitting water_sat_avg from target should not raise or give NaN scores
        md = make_metadata(WELLS)
        target = {"perm_avg": 50.0}
        result = score_analogues(target, md)
        assert result["similarity_score"].notna().all()

    def test_empty_pool_after_injector_filter_returns_empty(self):
        only_injectors = [dict(w, status="INJECTING") for w in WELLS]
        md = make_metadata(only_injectors)
        result = score_analogues({"perm_avg": 50.0}, md, exclude_injectors=True)
        assert len(result) == 0

    def test_custom_weights_change_ranking(self):
        # With poro weighted exclusively, WELL-B (poro=0.20) should rank above
        # WELL-A (poro=0.15) when target poro is 0.20
        md = make_metadata(WELLS)
        target = {"poro_eff_avg": 0.20}
        weights = {"poro_eff_avg": 1.0}
        result = score_analogues(target, md, weights=weights)
        rank_b = result.loc[result["well_name"] == "WELL-B", "rank"].iloc[0]
        rank_a = result.loc[result["well_name"] == "WELL-A", "rank"].iloc[0]
        assert rank_b < rank_a
