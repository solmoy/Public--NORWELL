import pandas as pd
import pytest

from norwell.normalize.join_production import join_production_status


def make_production(rows: list) -> pd.DataFrame:
    """Build a production DataFrame from a list of (well_name, year, month, oil, gas) tuples."""
    return pd.DataFrame(rows, columns=["name", "year", "month", "oil", "gas"])


def make_rows(well_names: list) -> list:
    return [{"well_name": n, "status": None, "notes": None} for n in well_names]


class TestJoinProductionStatus:
    def test_producing_well_gets_status_and_dates(self):
        prod = make_production([
            ("WELL-A", 2020, 1, 1000, 50000),
            ("WELL-A", 2020, 2, 1500, 60000),
        ])
        rows = make_rows(["WELL-A"])
        result = join_production_status(rows, prod)
        row = result[0]
        assert row["status"] == "PRODUCING"
        assert row["production_start"] == "2020-01"
        assert row["production_end"] == "ongoing"   # last date == dataset max
        assert row["cumulative_oil_sm3"] == 2500
        assert row["cumulative_gas_sm3"] == 110000

    def test_well_without_oil_is_injector(self):
        prod = make_production([
            ("WELL-B", 2020, 1, 0, 0),
            ("WELL-B", 2020, 2, 0, 0),
        ])
        rows = make_rows(["WELL-B"])
        result = join_production_status(rows, prod)
        row = result[0]
        assert row["status"] == "INJECTING"
        assert row["production_start"] is None
        assert row["production_end"] is None
        assert row["cumulative_oil_sm3"] == 0

    def test_production_end_is_date_not_ongoing_when_stopped(self):
        prod = make_production([
            ("WELL-A", 2020, 1, 1000, 0),
            ("WELL-A", 2020, 2,    0, 0),   # stopped producing
            ("WELL-B", 2020, 3, 1000, 0),   # WELL-B still producing at dataset end
        ])
        rows = make_rows(["WELL-A", "WELL-B"])
        result = join_production_status(rows, prod)
        a = next(r for r in result if r["well_name"] == "WELL-A")
        b = next(r for r in result if r["well_name"] == "WELL-B")
        assert a["production_end"] == "2020-01"   # stopped before dataset end
        assert b["production_end"] == "ongoing"   # last date == dataset max

    def test_sodir_status_mismatch_adds_note(self):
        prod = make_production([("WELL-A", 2020, 1, 1000, 0)])
        rows = [{"well_name": "WELL-A", "status": "INJECTING", "notes": None}]
        result = join_production_status(rows, prod)
        row = result[0]
        assert "overridden" in row["notes"].lower()
        assert row["status"] == "PRODUCING"

    def test_well_not_in_production_data_is_unchanged(self):
        prod = make_production([("WELL-A", 2020, 1, 1000, 0)])
        rows = [{"well_name": "WELL-Z", "status": "PRODUCING", "notes": None}]
        result = join_production_status(rows, prod)
        row = result[0]
        assert row["status"] == "PRODUCING"
        assert row.get("production_start") is None

    def test_cumulative_gas_is_zero_when_no_gas(self):
        prod = make_production([("WELL-A", 2020, 1, 500, 0)])
        rows = make_rows(["WELL-A"])
        result = join_production_status(rows, prod)
        assert result[0]["cumulative_gas_sm3"] == 0
