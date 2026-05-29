import pandas as pd

from norwell.normalize.join_llm import join_llm_metadata


def test_join_llm_metadata_overwrites_master_fields_with_canonical_mapping():
    rows = [
        {
            "well_name": "6706/12-C-1 H",
            "reservoir_formation": "Old Fm",
            "well_completion_type": "Old Completion",
        },
        {
            "well_name": "6706/12-E-1 H",
            "reservoir_formation": None,
            "well_completion_type": None,
        },
        {
            "well_name": "6707/10-D-1 H",
            "reservoir_formation": None,
            "well_completion_type": None,
        },
    ]

    llm_metadata = pd.DataFrame(
        {
            "well_name": ["6706/12-C-1 HT2", "6706/12-E-1 HT3", "6707/10-D-1 H"],
            "formation": ["Nise Fm", "Nise Fm", "Nise Fm"],
            "completion_type": [
                "Screen / Gravel Pack",
                "Gravel-packed Screen Completion",
                "2-zone Gravel-pack Screen Completion",
            ],
        }
    )

    well_overrides = pd.DataFrame(
        {
            "well_name": ["6706/12-C-1 HT2", "6706/12-E-1 HT3"],
            "canonical_name": ["6706/12-C-1 H", "6706/12-E-1 H"],
        }
    )

    out = join_llm_metadata(rows, llm_metadata, well_overrides)

    assert out[0]["reservoir_formation"] == "Nise Fm"
    assert out[0]["well_completion_type"] == "Screen / Gravel Pack"
    assert out[1]["reservoir_formation"] == "Nise Fm"
    assert out[1]["well_completion_type"] == "Gravel-packed Screen Completion"
    assert out[2]["reservoir_formation"] == "Nise Fm"
    assert out[2]["well_completion_type"] == "2-zone Gravel-pack Screen Completion"


def test_join_llm_metadata_ignores_unmatched_wells():
    rows = [{"well_name": "6707/10-D-4 H", "reservoir_formation": None, "well_completion_type": None}]
    llm_metadata = pd.DataFrame(
        {
            "well_name": ["9999/1-X-1 H"],
            "formation": ["Unknown Fm"],
            "completion_type": ["Unknown Completion"],
        }
    )

    out = join_llm_metadata(rows, llm_metadata, pd.DataFrame())

    assert out[0]["reservoir_formation"] is None
    assert out[0]["well_completion_type"] is None
