"""
Tests for join_sodir — focussed on the _normalise_well_name helper and the
two-step matching logic in join_wellbore_info.
"""
import pandas as pd
import pytest

from norwell.normalize.join_sodir import (
    _normalise_well_name,
    join_field_producing_date_and_age,
    join_wellbore_info,
)


class TestNormaliseWellName:
    @pytest.mark.parametrize("raw, expected", [
        # SODIR-style names — strip trailing suffix
        ("6406/2-R-1 H",   "6406/2-R-1"),
        ("6406/2-R-1 AH",  "6406/2-R-1"),
        ("6406/2-R-1 T2H", "6406/2-R-1"),
        ("6406/2-R-1 HT2", "6406/2-R-1"),
        ("6506/11-P-2 H",  "6506/11-P-2"),
        # LAS-style names — country prefix and underscore suffix
        ("NO_6506/11-P-1_H", "6506/11-P-1"),
        ("NO_6406/2-R-3_H",  "6406/2-R-3"),
        # Names that need no change
        ("6406/2-R-1",     "6406/2-R-1"),
        ("6506/11-P-2",    "6506/11-P-2"),
        # Maria-style (already includes H but as part of a longer name)
        ("6406/3-G-1 H",   "6406/3-G-1"),
    ])
    def test_normalisation(self, raw, expected):
        assert _normalise_well_name(raw) == expected


class TestJoinWellboreInfoFuzzy:
    """join_wellbore_info should match Kristin wells via the normalised fallback."""

    @pytest.fixture
    def sodir(self):
        return pd.DataFrame({
            "wlbWellboreName": ["6406/2-R-1 H", "6406/2-R-2 H", "6506/11-P-2 H"],
            "wlbTotalDepth": [5927.0, 5882.0, 4543.0],
            "wlbFinalVerticalDepth": [5850.0, 5000.0, 3600.0],
            "wlbMainArea": ["NORWEGIAN SEA", "NORWEGIAN SEA", "NORWEGIAN SEA"],
            "wlbNpdidWellbore": [101, 102, 103],
            "wlbPurpose": ["PRODUCTION", "PRODUCTION", "PRODUCTION"],
            "wlbStatus":  ["PRODUCING",  "PRODUCING",  "PRODUCING"],
            "wlbContent": ["GAS/CONDENSATE"] * 3,
        })

    def test_exact_match_still_works(self, sodir):
        rows = [{"well_name": "6406/2-R-1 H", "well_md_m": 6000.0}]
        result = join_wellbore_info(rows, sodir)
        assert result[0]["npdid"] == 101
        assert result[0]["well_md_m"] == 5927.0
        assert result[0]["main_area"] == "NORWEGIAN SEA"

    def test_fuzzy_match_without_H_suffix(self, sodir):
        # LAS header gives "6406/2-R-1" (no " H") — should still match
        rows = [{"well_name": "6406/2-R-1", "well_md_m": 6000.0}]
        result = join_wellbore_info(rows, sodir)
        assert result[0]["npdid"] == 101
        assert result[0]["status"] == "PRODUCING"
        assert result[0]["well_md_m"] == 5927.0
        assert result[0]["main_area"] == "NORWEGIAN SEA"
        assert result[0]["orientation"] == "vertical"

    def test_fuzzy_match_with_country_prefix(self, sodir):
        # LAS WELL mnemonic includes "NO_" prefix and "_H" suffix
        rows = [{"well_name": "NO_6506/11-P-2_H", "well_md_m": 5000.0}]
        result = join_wellbore_info(rows, sodir)
        assert result[0]["npdid"] == 103
        assert result[0]["well_md_m"] == 4543.0
        assert result[0]["main_area"] == "NORWEGIAN SEA"
        assert result[0]["orientation"] == "horizontal"

    def test_orientation_deviated_boundary_at_0_2(self, sodir):
        rows = [{"well_name": "6406/2-R-2 H", "well_md_m": 5900.0}]
        result = join_wellbore_info(rows, sodir)
        assert result[0]["orientation"] == "deviated"

    def test_orientation_deviated_boundary_at_0_02(self):
        sodir = pd.DataFrame({
            "wlbWellboreName": ["1000/1-A-1 H"],
            "wlbTotalDepth": [1000.0],
            "wlbFinalVerticalDepth": [980.0],
            "wlbMainArea": ["NORWEGIAN SEA"],
            "wlbNpdidWellbore": [201],
            "wlbPurpose": ["PRODUCTION"],
            "wlbStatus": ["PRODUCING"],
            "wlbContent": ["OIL"],
        })
        rows = [{"well_name": "1000/1-A-1 H"}]
        result = join_wellbore_info(rows, sodir)
        assert result[0]["orientation"] == "deviated"

    def test_no_match_leaves_row_unchanged(self, sodir):
        rows = [{"well_name": "9999/1-X-1"}]
        result = join_wellbore_info(rows, sodir)
        assert result[0].get("npdid") is None
        assert result[0].get("main_area") is None


class TestJoinFieldProducingDateAndAge:
    def test_sets_field_producing_date_and_age_bucket(self):
        rows = [
            {
                "field": "maria",
                "production_start": "2018-01",
            }
        ]
        field_status = pd.DataFrame(
            {
                "fldName": ["MARIA", "MARIA"],
                "fldStatusFromDate": ["01.01.2015", "01.01.2020"],
                "fldStatusToDate": ["31.12.2019", ""],
                "fldStatus": ["Producing", "Producing"],
            }
        )

        out = join_field_producing_date_and_age(rows, field_status)

        assert out[0]["field_producing_date"] == "2015-01-01"
        assert out[0]["field_age_relative_year"] == 3

    def test_less_than_one_year_maps_to_zero(self):
        rows = [
            {
                "field": "kristin",
                "production_start": "2004-06",
            }
        ]
        field_status = pd.DataFrame(
            {
                "fldName": ["KRISTIN"],
                "fldStatusFromDate": ["15.01.2004"],
                "fldStatusToDate": [""],
                "fldStatus": ["Producing"],
            }
        )

        out = join_field_producing_date_and_age(rows, field_status)

        assert out[0]["field_producing_date"] == "2004-01-15"
        assert out[0]["field_age_relative_year"] == 0

    def test_missing_production_start_keeps_age_empty(self):
        rows = [
            {
                "field": "maria",
                "production_start": None,
            }
        ]
        field_status = pd.DataFrame(
            {
                "fldName": ["MARIA"],
                "fldStatusFromDate": ["01.01.2015"],
                "fldStatusToDate": [""],
                "fldStatus": ["Producing"],
            }
        )

        out = join_field_producing_date_and_age(rows, field_status)

        assert out[0]["field_producing_date"] == "2015-01-01"
        assert out[0]["field_age_relative_year"] is None
