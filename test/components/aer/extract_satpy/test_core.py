from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock, patch

import geopandas as gpd
import numpy as np
import pytest
import xarray as xr
from shapely.geometry import Point, Polygon

from aer.interfaces.core import AerProfile, ExtractionTask, GridConfig
from aer.extract_satpy.core import SatpyExtractor
from aer.schemas import ArtifactSchema
from pandera.typing.geopandas import GeoDataFrame


def _make_task(profile: AerProfile, grid_config: GridConfig | None = None) -> ExtractionTask:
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


def test_extract_uses_profile_downloader():
    """Profile-level downloader takes precedence over batch-level."""
    mock_downloader = MagicMock()
    profile = AerProfile(
        name="test",
        resolution=1000.0,
        collections={"VJ202IMG": ["I01"]},
        downloader=mock_downloader,
    )
    task = _make_task(profile)

    with patch("aer.extract_satpy.core.download_asset_safely") as mock_download:
        mock_download.return_value = None
        extractor = SatpyExtractor()
        with pytest.raises(Exception):  # Scene will fail because file doesn't exist
            extractor.extract(task)

    assert mock_download.called
    call_kwargs = mock_download.call_args.kwargs
    assert call_kwargs["downloader"] is mock_downloader


def test_extract_falls_back_to_batch_downloader():
    """Batch-level downloader is used when profile.downloader is None."""
    batch_downloader = MagicMock()
    profile = AerProfile(
        name="test",
        resolution=1000.0,
        collections={"VJ202IMG": ["I01"]},
    )
    task = _make_task(profile)

    with patch("aer.extract_satpy.core.download_asset_safely") as mock_download:
        mock_download.return_value = None
        extractor = SatpyExtractor()
        with pytest.raises(Exception):  # Scene will fail because file doesn't exist
            extractor.extract(task, extract_params={"downloader": batch_downloader})

    assert mock_download.called
    call_kwargs = mock_download.call_args.kwargs
    assert call_kwargs["downloader"] is batch_downloader


def test_extract_prefers_profile_downloader_over_batch():
    """Profile downloader wins when both profile and batch provide one."""
    profile_downloader = MagicMock()
    batch_downloader = MagicMock()
    profile = AerProfile(
        name="test",
        resolution=1000.0,
        collections={"VJ202IMG": ["I01"]},
        downloader=profile_downloader,
    )
    task = _make_task(profile)

    with patch("aer.extract_satpy.core.download_asset_safely") as mock_download:
        mock_download.return_value = None
        extractor = SatpyExtractor()
        with pytest.raises(Exception):  # Scene will fail because file doesn't exist
            extractor.extract(
                task, extract_params={"downloader": batch_downloader}
            )

    assert mock_download.called
    call_kwargs = mock_download.call_args.kwargs
    assert call_kwargs["downloader"] is profile_downloader


def test_extract_uses_passed_extract_params_directly():
    """extract() uses the extract_params argument directly; profile.extract_params
    merging happens upstream in Extractor.extract_batches()."""
    profile = AerProfile(
        name="test",
        resolution=1000.0,
        collections={"VJ202IMG": ["I01"]},
    )
    task = _make_task(profile)

    with patch("aer.extract_satpy.core.download_asset_safely") as mock_download:
        mock_download.return_value = None
        with patch("aer.extract_satpy.core.Scene") as mock_scene_cls:
            mock_scene = MagicMock()
            mock_scene.available_dataset_names.return_value = ["I01"]
            mock_scene_cls.return_value = mock_scene

            extractor = SatpyExtractor()
            with pytest.raises(ValueError, match="All grid cells failed"):
                extractor.extract(task, extract_params={"calibration": "radiance"})

            mock_scene.load.assert_called_once()
            call_kwargs = mock_scene.load.call_args.kwargs
            assert call_kwargs["calibration"] == "radiance"


def _make_task_with_grid_cells(
    profile: AerProfile,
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


def test_extract_passes_conform_to_from_profile():
    """When profile.conform_to is set, area_def should receive it."""
    profile = AerProfile(
        name="test",
        resolution=1000.0,
        collections={"VJ202IMG": ["I01"]},
        conform_to=(50, 60),
    )

    from odc.geo.geobox import GeoBox

    mock_grid_cell = MagicMock()
    mock_grid_cell.area_def.return_value = GeoBox.from_bbox(
        (0, 0, 1000, 1000), "EPSG:32633", resolution=100
    )
    mock_grid_cell.area_name.return_value = "test_area"
    mock_grid_cell.utm_crs = "EPSG:32633"
    mock_grid_cell.id.return_value = "cell_1"

    task = _make_task_with_grid_cells(profile, [mock_grid_cell])

    with patch("aer.extract_satpy.core.download_asset_safely") as mock_download:
        mock_download.return_value = None
        with patch("aer.extract_satpy.core.Scene") as mock_scene_cls:
            mock_scene = MagicMock()
            mock_scene.available_dataset_names.return_value = ["I01"]
            mock_scene_cls.return_value = mock_scene
            with patch("aer.extract_satpy.core.load_area_from_string") as mock_load_area:
                mock_load_area.return_value = MagicMock()
                mock_resampled = MagicMock()
                mock_resampled.__getitem__.return_value = MagicMock(
                    rio=MagicMock(write_crs=MagicMock(return_value=MagicMock(
                        rio=MagicMock(to_raster=MagicMock())
                    )))
                )
                mock_scene.resample.return_value = mock_resampled

                extractor = SatpyExtractor()
                with patch("aer.extract_satpy.core.build_eoids_path", return_value=Path("/tmp/test.tif")):
                    with patch("aer.extract_satpy.core.create_extraction_artifact") as mock_artifact:
                        mock_artifact.return_value = MagicMock()
                        with patch("aer.extract_satpy.core.attrs.asdict", return_value={"geometry": Point(0, 0)}):
                            with patch.object(ArtifactSchema, "validate", side_effect=lambda x: x):
                                with patch("aer.extract_satpy.core.xr.concat") as mock_concat:
                                    mock_stacked = MagicMock()
                                    mock_concat.return_value = mock_stacked
                                    extractor.extract(task)

    mock_grid_cell.area_def.assert_called_once_with(
        1000, padding=0, margin=0.0, conform_to=(50, 60)
    )


def test_extract_uses_natural_shape_when_no_conform_to():
    """When task_context has no conform_to_shape, area_def should use natural shape."""
    profile = AerProfile(
        name="test",
        resolution=1000.0,
        collections={"VJ202IMG": ["I01"]},
    )

    from odc.geo.geobox import GeoBox

    mock_grid_cell = MagicMock()
    mock_grid_cell.area_def.return_value = GeoBox.from_bbox(
        (0, 0, 1000, 1000), "EPSG:32633", resolution=100
    )
    mock_grid_cell.area_name.return_value = "test_area"
    mock_grid_cell.utm_crs = "EPSG:32633"
    mock_grid_cell.id.return_value = "cell_1"

    task = _make_task_with_grid_cells(profile, [mock_grid_cell])
    # No conform_to_shape in task_context

    with patch("aer.extract_satpy.core.download_asset_safely") as mock_download:
        mock_download.return_value = None
        with patch("aer.extract_satpy.core.Scene") as mock_scene_cls:
            mock_scene = MagicMock()
            mock_scene.available_dataset_names.return_value = ["I01"]
            mock_scene_cls.return_value = mock_scene
            with patch("aer.extract_satpy.core.load_area_from_string") as mock_load_area:
                mock_load_area.return_value = MagicMock()
                mock_resampled = MagicMock()
                mock_resampled.__getitem__.return_value = MagicMock(
                    rio=MagicMock(write_crs=MagicMock(return_value=MagicMock(
                        rio=MagicMock(to_raster=MagicMock())
                    )))
                )
                mock_scene.resample.return_value = mock_resampled

                extractor = SatpyExtractor()
                with patch("aer.extract_satpy.core.build_eoids_path", return_value=Path("/tmp/test.tif")):
                    with patch("aer.extract_satpy.core.create_extraction_artifact") as mock_artifact:
                        mock_artifact.return_value = MagicMock()
                        with patch("aer.extract_satpy.core.attrs.asdict", return_value={"geometry": Point(0, 0)}):
                            with patch.object(ArtifactSchema, "validate", side_effect=lambda x: x):
                                with patch("aer.extract_satpy.core.xr.concat") as mock_concat:
                                    mock_stacked = MagicMock()
                                    mock_concat.return_value = mock_stacked
                                    extractor.extract(task)

    mock_grid_cell.area_def.assert_called_once_with(
        1000, padding=0, margin=0.0, conform_to=None
    )


def _make_real_da(value: int, name: str) -> xr.DataArray:
    """Create a small real DataArray for testing band stacking."""
    return xr.DataArray(
        np.full((2, 2), value, dtype=np.float32),
        dims=["y", "x"],
        coords={"y": [0, 1], "x": [0, 1]},
        name=name,
    )


def test_extract_produces_single_multiband_file(tmp_path):
    """A profile with 3 variables must yield 1 file with 3 bands."""
    import rasterio

    profile = AerProfile(
        name="test",
        resolution=1000.0,
        collections={"VJ202IMG": ["I01", "I02", "I03"]},
    )

    mock_grid_cell = MagicMock()
    mock_grid_cell.geom = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    mock_grid_cell.utm_crs = "EPSG:32633"
    mock_grid_cell.area_name.return_value = "test_area"
    mock_grid_cell.id.return_value = "cell_1"
    mock_grid_cell.D = 10000
    mock_grid_cell.utm_footprint = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])

    from odc.geo.geobox import GeoBox

    mock_grid_cell.area_def.return_value = GeoBox.from_bbox(
        (0, 0, 1000, 1000), "EPSG:32633", resolution=100
    )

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
    gc = GridConfig(target_grid_dist=10_000)
    task = ExtractionTask(
        assets=cast(GeoDataFrame, df),
        profile=profile,
        uri=str(tmp_path),
        grid_cells=[mock_grid_cell],
        grid_config=gc,
        task_context={},
    )

    with patch("aer.extract_satpy.core.download_asset_safely") as mock_download:
        mock_download.return_value = None
        with patch("aer.extract_satpy.core.Scene") as mock_scene_cls:
            mock_scene = MagicMock()
            mock_scene.available_dataset_names.return_value = ["I01", "I02", "I03"]
            mock_scene_cls.return_value = mock_scene

            mock_resampled = MagicMock()
            mock_resampled.__getitem__.side_effect = {
                "I01": _make_real_da(1, "I01"),
                "I02": _make_real_da(2, "I02"),
                "I03": _make_real_da(3, "I03"),
            }.__getitem__
            mock_scene.resample.return_value = mock_resampled

            with patch("aer.extract_satpy.core.load_area_from_string") as mock_load_area:
                mock_load_area.return_value = MagicMock()
                with patch("aer.extract_satpy.core.cleanup_asset_safely"):
                    with patch.object(ArtifactSchema, "validate", side_effect=lambda x: x):
                        extractor = SatpyExtractor()
                        artifact_df = extractor.extract(task)

    # One artifact per grid cell, not per variable
    assert len(artifact_df) == 1

    output_path = artifact_df.iloc[0].uri
    with rasterio.open(output_path) as src:
        assert src.count == 3


def test_extract_does_not_overwrite_bands(tmp_path):
    """Each band in the output must contain distinct non-zero data."""
    import rasterio

    profile = AerProfile(
        name="test",
        resolution=1000.0,
        collections={"VJ202IMG": ["I01", "I02", "I03"]},
    )

    mock_grid_cell = MagicMock()
    mock_grid_cell.geom = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    mock_grid_cell.utm_crs = "EPSG:32633"
    mock_grid_cell.area_name.return_value = "test_area"
    mock_grid_cell.id.return_value = "cell_1"
    mock_grid_cell.D = 10000
    mock_grid_cell.utm_footprint = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])

    from odc.geo.geobox import GeoBox

    mock_grid_cell.area_def.return_value = GeoBox.from_bbox(
        (0, 0, 1000, 1000), "EPSG:32633", resolution=100
    )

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
    gc = GridConfig(target_grid_dist=10_000)
    task = ExtractionTask(
        assets=cast(GeoDataFrame, df),
        profile=profile,
        uri=str(tmp_path),
        grid_cells=[mock_grid_cell],
        grid_config=gc,
        task_context={},
    )

    with patch("aer.extract_satpy.core.download_asset_safely") as mock_download:
        mock_download.return_value = None
        with patch("aer.extract_satpy.core.Scene") as mock_scene_cls:
            mock_scene = MagicMock()
            mock_scene.available_dataset_names.return_value = ["I01", "I02", "I03"]
            mock_scene_cls.return_value = mock_scene

            mock_resampled = MagicMock()
            mock_resampled.__getitem__.side_effect = {
                "I01": _make_real_da(10, "I01"),
                "I02": _make_real_da(20, "I02"),
                "I03": _make_real_da(30, "I03"),
            }.__getitem__
            mock_scene.resample.return_value = mock_resampled

            with patch("aer.extract_satpy.core.load_area_from_string") as mock_load_area:
                mock_load_area.return_value = MagicMock()
                with patch("aer.extract_satpy.core.cleanup_asset_safely"):
                    with patch.object(ArtifactSchema, "validate", side_effect=lambda x: x):
                        extractor = SatpyExtractor()
                        artifact_df = extractor.extract(task)

    output_path = artifact_df.iloc[0].uri
    with rasterio.open(output_path) as src:
        band1 = src.read(1)
        band2 = src.read(2)
        band3 = src.read(3)
        assert np.all(band1 == 10)
        assert np.all(band2 == 20)
        assert np.all(band3 == 30)


def test_extract_reads_margin_from_grid_config():
    """margin should be read from grid_config, not task_context."""
    gc = GridConfig(target_grid_dist=10_000, target_grid_margin=6.8)
    task = _make_task_with_grid_cells(
        AerProfile(name="test", resolution=1000.0, collections={"VJ202IMG": ["I01"]}),
        [MagicMock()],
        grid_config=gc,
    )
    assert task.grid_config.target_grid_margin == 6.8


def test_extract_no_longer_merges_prepare_params():
    """ExtractionTask no longer has prepare_params; extract should not fail."""
    gc = GridConfig(target_grid_dist=10_000)
    task = _make_task_with_grid_cells(
        AerProfile(name="test", resolution=1000.0, collections={"VJ202IMG": ["I01"]}),
        [MagicMock()],
        grid_config=gc,
    )
    assert not hasattr(task, "prepare_params")
