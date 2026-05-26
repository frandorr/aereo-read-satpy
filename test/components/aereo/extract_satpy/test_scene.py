from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock, patch

import geopandas as gpd
import numpy as np
import pytest
import xarray as xr
from aereo.extract_satpy.config import (
    SatpyConfig,
    resolve_config,
)
from aereo.extract_satpy.scene import (
    _crop_swath_to_cells,
    _resolve_predictor,
    build_scene,
    process_cells,
)
from aereo.interfaces.core import AereoProfile, ExtractionTask, GridConfig
from odc.geo.geobox import GeoBox
from pandera.typing.geopandas import GeoDataFrame
from shapely.geometry import Point, Polygon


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


def _make_task_with_grid_cells(
    profile: AereoProfile,
    grid_cells: list[Any],
    task_context: dict[str, Any] | None = None,
    grid_config: GridConfig | None = None,
) -> ExtractionTask:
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
        grid_cells=grid_cells,
        grid_config=grid_config or GridConfig(target_grid_dist=10_000),
        task_context=task_context or {},
    )


def _make_real_da(value: int, name: str) -> xr.DataArray:
    """Create a small real DataArray for testing band stacking."""
    return xr.DataArray(
        np.full((2, 2), value, dtype=np.float32),
        dims=["y", "x"],
        coords={"y": [0, 1], "x": [0, 1]},
        name=name,
    )


# ---------------------------------------------------------------------------
# build_scene
# ---------------------------------------------------------------------------


@patch("aereo.extract_satpy.scene.Scene")
def test_build_scene_loads_and_validates(mock_scene_cls: MagicMock) -> None:
    mock_scene = MagicMock()
    mock_scene.available_dataset_names.return_value = ["I01"]
    mock_scene_cls.return_value = mock_scene

    config = SatpyConfig(
        variables=["I01"],
        joined_collection="VJ202IMG",
        reader="viirs_l1b",
        resampling="nearest",
        padding=0,
        margin=0.0,
        calibration="radiance",
        cache_dir=None,
        downloader=None,
        s3_client=None,
        http_session=None,
        conform_to_shape=None,
    )

    scene = build_scene(["/tmp/f.nc"], config)

    mock_scene_cls.assert_called_once_with(filenames=["/tmp/f.nc"], reader="viirs_l1b")
    mock_scene.load.assert_called_once_with(["I01"], calibration="radiance")
    assert scene is mock_scene


@patch("aereo.extract_satpy.scene.Scene")
def test_build_scene_auto_detects_reader(mock_scene_cls: MagicMock) -> None:
    mock_scene = MagicMock()
    mock_scene.available_dataset_names.return_value = ["I01"]
    mock_scene_cls.return_value = mock_scene

    config = SatpyConfig(
        variables=["I01"],
        joined_collection="VJ202IMG",
        reader=None,
        resampling="nearest",
        padding=0,
        margin=0.0,
        calibration="counts",
        cache_dir=None,
        downloader=None,
        s3_client=None,
        http_session=None,
        conform_to_shape=None,
    )

    build_scene(["/tmp/f.nc"], config)

    mock_scene_cls.assert_called_once_with(filenames=["/tmp/f.nc"])


@patch("aereo.extract_satpy.scene.Scene")
def test_build_scene_raises_on_missing_variable(mock_scene_cls: MagicMock) -> None:
    mock_scene = MagicMock()
    mock_scene.available_dataset_names.return_value = ["I02"]
    mock_scene_cls.return_value = mock_scene

    config = SatpyConfig(
        variables=["I01"],
        joined_collection="VJ202IMG",
        reader="viirs_l1b",
        resampling="nearest",
        padding=0,
        margin=0.0,
        calibration="counts",
        cache_dir=None,
        downloader=None,
        s3_client=None,
        http_session=None,
        conform_to_shape=None,
    )

    with pytest.raises(ValueError, match="Requested dataset I01 not available"):
        build_scene(["/tmp/f.nc"], config)


# ---------------------------------------------------------------------------
# process_cells
# ---------------------------------------------------------------------------


@patch("aereo.extract_satpy.scene.Scene")
@patch("aereo.extract_satpy.scene.load_area_from_string")
def test_process_cells_returns_artifacts(mock_load_area: MagicMock, mock_scene_cls: MagicMock, tmp_path: Path) -> None:
    mock_scene = MagicMock()
    mock_scene.available_dataset_names.return_value = ["I01"]
    mock_scene_cls.return_value = mock_scene

    mock_resampled = MagicMock()
    mock_resampled.__getitem__.return_value = _make_real_da(1, "I01")
    mock_scene.resample.return_value = mock_resampled
    mock_load_area.return_value = MagicMock()

    mock_gc = MagicMock()
    mock_gc.area_def.return_value = GeoBox.from_bbox((0, 0, 1000, 1000), "EPSG:32633", resolution=100)
    mock_gc.area_name.return_value = "test_area"
    mock_gc.utm_crs = "EPSG:32633"
    mock_gc.id.return_value = "cell_1"
    mock_gc.D = 10000
    mock_gc.utm_footprint = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    mock_gc.geom = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])

    profile = AereoProfile(
        name="test",
        resolution=1000.0,
        collections={"VJ202IMG": ["I01"]},
    )
    task = _make_task_with_grid_cells(profile, [mock_gc])
    config = resolve_config(task, {})

    with patch("aereo.extract_satpy.scene.build_eoids_path", return_value=tmp_path / "out.tif"):
        artifacts = process_cells(mock_scene, task, config)

    assert len(artifacts) == 1
    from aereo.extract_satpy.config import ExtractionArtifact

    assert isinstance(artifacts[0], ExtractionArtifact)


@patch("aereo.extract_satpy.scene.Scene")
@patch("aereo.extract_satpy.scene.load_area_from_string")
def test_process_cells_skips_existing_file(
    mock_load_area: MagicMock, mock_scene_cls: MagicMock, tmp_path: Path
) -> None:
    """When the output raster already exists, process_cells should skip writing
    and return an artifact referencing the existing file."""
    mock_scene = MagicMock()
    mock_scene.available_dataset_names.return_value = ["I01"]
    mock_scene_cls.return_value = mock_scene

    mock_resampled = MagicMock()
    mock_resampled.__getitem__.return_value = _make_real_da(1, "I01")
    mock_scene.resample.return_value = mock_resampled
    mock_load_area.return_value = MagicMock()

    mock_gc = MagicMock()
    mock_gc.area_def.return_value = GeoBox.from_bbox((0, 0, 1000, 1000), "EPSG:32633", resolution=100)
    mock_gc.area_name.return_value = "test_area"
    mock_gc.utm_crs = "EPSG:32633"
    mock_gc.id.return_value = "cell_1"
    mock_gc.D = 10000
    mock_gc.utm_footprint = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    mock_gc.geom = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])

    profile = AereoProfile(
        name="test",
        resolution=1000.0,
        collections={"VJ202IMG": ["I01"]},
    )
    task = _make_task_with_grid_cells(profile, [mock_gc])
    config = resolve_config(task, {})

    existing_path = tmp_path / "out.tif"
    existing_path.write_text("already exists")

    with patch("aereo.extract_satpy.scene.build_eoids_path", return_value=existing_path):
        with patch("aereo.extract_satpy.scene.xr.concat") as mock_concat:
            artifacts = process_cells(mock_scene, task, config)
            mock_concat.assert_not_called()

    assert len(artifacts) == 1


@patch("aereo.extract_satpy.scene.Scene")
def test_process_cells_empty_grid_cells(mock_scene_cls: MagicMock) -> None:
    """When no grid cells are present, process_cells returns an empty list."""
    mock_scene = MagicMock()
    mock_scene.available_dataset_names.return_value = ["I01"]
    mock_scene_cls.return_value = mock_scene

    profile = AereoProfile(
        name="test",
        resolution=1000.0,
        collections={"VJ202IMG": ["I01"]},
    )
    task = _make_task(profile)
    config = resolve_config(task, {})

    artifacts = process_cells(mock_scene, task, config)

    assert artifacts == []


# ---------------------------------------------------------------------------
# _crop_swath_to_cells
# ---------------------------------------------------------------------------


def _make_mock_extraction_task(grid_cells: list[Any]) -> MagicMock:
    task = MagicMock()
    task.grid_cells = grid_cells
    task.profile.padding = 0
    task.profile.conform_to = None
    task.grid_config.target_grid_margin = 0.0
    return task


def _make_mock_meta(resolution: float = 1000.0) -> MagicMock:
    meta = MagicMock()
    meta.resolution = resolution
    return meta


def test_crop_swath_detects_swath_definition() -> None:
    """When the scene is on a SwathDefinition, datasets are cropped."""
    from pyresample.geometry import SwathDefinition

    lons = xr.DataArray(np.linspace(-10, 10, 100).reshape(10, 10), dims=("y", "x"))
    lats = xr.DataArray(np.linspace(30, 50, 100).reshape(10, 10), dims=("y", "x"))
    swath = SwathDefinition(lons=lons, lats=lats)

    ds = xr.DataArray(np.zeros((10, 10)), dims=("y", "x"), attrs={"area": swath})
    scn = MagicMock()
    scn.__getitem__ = lambda self, k: ds
    scn.keys.return_value = ["I01"]
    scn.values.return_value = [ds]

    mock_gc = MagicMock()
    mock_gc.area_def.return_value = GeoBox.from_bbox((-5, 35, 5, 45), "EPSG:4326", resolution=0.1)

    task = _make_mock_extraction_task([mock_gc])
    meta = _make_mock_meta()

    _crop_swath_to_cells(scn, ["I01"], task, meta)

    assert scn.__setitem__.called
    call_args = scn.__setitem__.call_args
    assert call_args[0][0] == "I01"
    cropped_ds = call_args[0][1]
    assert isinstance(cropped_ds.attrs["area"], SwathDefinition)
    assert cropped_ds.shape == cropped_ds.attrs["area"].lons.shape


def test_crop_swath_skips_area_definition() -> None:
    """When the scene is on an AreaDefinition, no cropping occurs."""
    from pyresample.geometry import AreaDefinition

    area = AreaDefinition(
        "test",
        "test",
        "test",
        {"proj": "latlong", "datum": "WGS84"},
        10,
        10,
        (-10, 30, 10, 50),
    )
    ds = xr.DataArray(np.zeros((10, 10)), dims=("y", "x"), attrs={"area": area})
    scn = MagicMock()
    scn.__getitem__ = lambda self, k: ds
    scn.keys.return_value = ["C01"]
    scn.values.return_value = [ds]

    mock_gc = MagicMock()
    mock_gc.area_def.return_value = GeoBox.from_bbox((0, 0, 1000, 1000), "EPSG:32633", resolution=100)

    task = _make_mock_extraction_task([mock_gc])
    meta = _make_mock_meta()

    _crop_swath_to_cells(scn, ["C01"], task, meta)

    scn.__setitem__.assert_not_called()


def test_crop_swath_falls_back_on_antimeridian() -> None:
    """If cell union spans antimeridian, pre-crop is skipped with a warning."""
    from pyresample.geometry import SwathDefinition

    lons = xr.DataArray(np.linspace(-10, 10, 100).reshape(10, 10), dims=("y", "x"))
    lats = xr.DataArray(np.linspace(30, 50, 100).reshape(10, 10), dims=("y", "x"))
    swath = SwathDefinition(lons=lons, lats=lats)

    ds = xr.DataArray(np.zeros((10, 10)), dims=("y", "x"), attrs={"area": swath})
    scn = MagicMock()
    scn.__getitem__ = lambda self, k: ds
    scn.keys.return_value = ["I01"]
    scn.values.return_value = [ds]

    mock_gc = MagicMock()
    mock_gc.area_def.return_value = GeoBox.from_bbox((0, 0, 1000, 1000), "EPSG:32633", resolution=100)

    task = _make_mock_extraction_task([mock_gc])
    meta = _make_mock_meta()

    with patch("aereo.extract_satpy.scene.logger") as mock_logger:
        with patch("aereo.extract_satpy.scene.shapely.ops.unary_union") as mock_union:
            mock_union.return_value.bounds = (170, -10, -170, 10)
            _crop_swath_to_cells(scn, ["I01"], task, meta)

    mock_logger.warning.assert_called_once()
    assert "swath_crop_antimeridian_skip" in mock_logger.warning.call_args[0][0]
    scn.__setitem__.assert_not_called()


def test_crop_swath_falls_back_on_zero_overlap() -> None:
    """If cells do not overlap swath, pre-crop is skipped with a warning."""
    from pyresample.geometry import SwathDefinition

    lons = xr.DataArray(np.linspace(-10, 10, 100).reshape(10, 10), dims=("y", "x"))
    lats = xr.DataArray(np.linspace(30, 50, 100).reshape(10, 10), dims=("y", "x"))
    swath = SwathDefinition(lons=lons, lats=lats)

    ds = xr.DataArray(np.zeros((10, 10)), dims=("y", "x"), attrs={"area": swath})
    scn = MagicMock()
    scn.__getitem__ = lambda self, k: ds
    scn.keys.return_value = ["I01"]
    scn.values.return_value = [ds]

    mock_gc = MagicMock()
    # Cell far from the swath (swath is at lat 30-50, lon -10 to 10)
    mock_gc.area_def.return_value = GeoBox.from_bbox((100, 60, 110, 70), "EPSG:4326", resolution=0.1)

    task = _make_mock_extraction_task([mock_gc])
    meta = _make_mock_meta()

    with patch("aereo.extract_satpy.scene.logger") as mock_logger:
        _crop_swath_to_cells(scn, ["I01"], task, meta)

    mock_logger.warning.assert_called_once()
    assert "swath_crop_no_overlap" in mock_logger.warning.call_args[0][0]
    scn.__setitem__.assert_not_called()


def test_crop_swath_skips_shape_mismatch() -> None:
    """Datasets whose trailing 2D shape does not match geolocation are left untouched."""
    from pyresample.geometry import SwathDefinition

    lons = xr.DataArray(np.linspace(-10, 10, 100).reshape(10, 10), dims=("y", "x"))
    lats = xr.DataArray(np.linspace(30, 50, 100).reshape(10, 10), dims=("y", "x"))
    swath = SwathDefinition(lons=lons, lats=lats)

    ds_match = xr.DataArray(np.zeros((10, 10)), dims=("y", "x"), attrs={"area": swath})
    ds_mismatch = xr.DataArray(np.zeros((5, 5)), dims=("y", "x"), attrs={"area": swath})

    scn = MagicMock()
    scn.__getitem__ = lambda self, k: ds_match
    scn.keys.return_value = ["I01", "I02"]
    scn.values.return_value = [ds_match, ds_mismatch]

    mock_gc = MagicMock()
    mock_gc.area_def.return_value = GeoBox.from_bbox((-5, 35, 5, 45), "EPSG:4326", resolution=0.1)

    task = _make_mock_extraction_task([mock_gc])
    meta = _make_mock_meta()

    _crop_swath_to_cells(scn, ["I01"], task, meta)

    # Only I01 should have been set; I02 skipped due to shape mismatch
    assert scn.__setitem__.call_count == 1
    assert scn.__setitem__.call_args[0][0] == "I01"


# ---------------------------------------------------------------------------
# _resolve_predictor
# ---------------------------------------------------------------------------


def test_resolve_predictor_explicit_config_wins():
    """When the user supplies an explicit predictor, it is returned unchanged."""
    config = SatpyConfig(
        variables=["I01"],
        joined_collection="VJ202IMG",
        reader=None,
        resampling="nearest",
        padding=0,
        margin=0.0,
        calibration="counts",
        cache_dir=None,
        downloader=None,
        s3_client=None,
        http_session=None,
        conform_to_shape=None,
        predictor=2,
    )
    assert _resolve_predictor(config, np.dtype("float32")) == 2
    assert _resolve_predictor(config, np.dtype("bool")) == 2
    assert _resolve_predictor(config, np.dtype("int16")) == 2


def test_resolve_predictor_float_defaults_to_three():
    """Floating-point dtypes get predictor=3 when no explicit value is set."""
    config = SatpyConfig(
        variables=["I01"],
        joined_collection="VJ202IMG",
        reader=None,
        resampling="nearest",
        padding=0,
        margin=0.0,
        calibration="counts",
        cache_dir=None,
        downloader=None,
        s3_client=None,
        http_session=None,
        conform_to_shape=None,
    )
    assert _resolve_predictor(config, np.dtype("float32")) == 3
    assert _resolve_predictor(config, np.dtype("float64")) == 3


def test_resolve_predictor_non_float_defaults_to_one():
    """Integer and boolean dtypes get predictor=1 when no explicit value is set."""
    config = SatpyConfig(
        variables=["I01"],
        joined_collection="VJ202IMG",
        reader=None,
        resampling="nearest",
        padding=0,
        margin=0.0,
        calibration="counts",
        cache_dir=None,
        downloader=None,
        s3_client=None,
        http_session=None,
        conform_to_shape=None,
    )
    assert _resolve_predictor(config, np.dtype("int16")) == 1
    assert _resolve_predictor(config, np.dtype("uint8")) == 1
    assert _resolve_predictor(config, np.dtype("bool")) == 1
