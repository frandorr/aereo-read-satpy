from datetime import datetime
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock

import geopandas as gpd
from aereo.extract_satpy.config import (
    create_metadata_from_row,
    resolve_config,
)
from aereo.interfaces.core import AereoProfile, ExtractionTask, GridConfig
from pandera.typing.geopandas import GeoDataFrame
from shapely.geometry import Point


def _make_task(profile: AereoProfile, grid_config: GridConfig | None = None) -> ExtractionTask:
    df = gpd.GeoDataFrame(
        {
            "id": ["asset1"],
            "collection": ["VJ202IMG"],
            "start_time": ["2023-01-01T00:00:00"],
            "end_time": ["2023-01-01T00:01:00"],
            "href": ["https://example.com/file.nc"],
        },
        geometry=[Point(0, 0)],
    )
    return ExtractionTask(
        assets=cast(GeoDataFrame, df),
        profile=profile,
        uri=str(Path("/tmp/test_output")),
        grid_cells=[],
        grid_config=grid_config or GridConfig(target_grid_dist=10_000),
    )


def test_resolve_config_defaults():
    task = _make_task(AereoProfile(name="test", resolution=1000.0, collections={"VJ202IMG": ["I01"]}))
    config = resolve_config(task, {})
    assert config.variables == ["I01"]
    assert config.resampling == "nearest"
    assert config.padding == 0
    assert config.calibration == "counts"


def test_resolve_config_profile_downloader_wins():
    mock_downloader = MagicMock()
    profile = AereoProfile(
        name="test",
        resolution=1000.0,
        collections={"VJ202IMG": ["I01"]},
        downloader=mock_downloader,
    )
    task = _make_task(profile)
    config = resolve_config(task, {"downloader": MagicMock()})
    assert config.downloader is mock_downloader


def test_resolve_config_extract_params_fallback():
    profile = AereoProfile(name="test", resolution=1000.0, collections={"VJ202IMG": ["I01"]})
    task = _make_task(profile)
    config = resolve_config(task, {"resampling": "bilinear", "calibration": "radiance"})
    assert config.resampling == "bilinear"
    assert config.calibration == "radiance"


def test_resolve_config_predictor_and_zlevel():
    profile = AereoProfile(name="test", resolution=1000.0, collections={"VJ202IMG": ["I01"]})
    task = _make_task(profile)
    config = resolve_config(task, {"predictor": 2, "zlevel": 9})
    assert config.predictor == 2
    assert config.zlevel == 9


def test_resolve_config_predictor_zlevel_defaults():
    profile = AereoProfile(name="test", resolution=1000.0, collections={"VJ202IMG": ["I01"]})
    task = _make_task(profile)
    config = resolve_config(task, {})
    assert config.predictor is None
    assert config.zlevel == 1


def test_create_metadata_from_row():
    row = {
        "granule_id": "g1",
        "href": "https://example.com/f.nc",
        "start_time": datetime(2023, 1, 1),
        "end_time": datetime(2023, 1, 2),
        "collection": "VJ202IMG",
    }
    task = _make_task(AereoProfile(name="test", resolution=1000.0))
    meta = create_metadata_from_row(row, {"calibration": "radiance"}, task, dataset_name="I01")
    assert meta.dataset_name == "I01"
    assert meta.calibration == "radiance"
