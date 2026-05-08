from pathlib import Path
from typing import cast
from unittest.mock import MagicMock, patch

import geopandas as gpd
import pytest
from shapely.geometry import Point

from aer.interfaces.core import AerProfile, ExtractionTask
from aer.extract_satpy.core import SatpyExtractor
from pandera.typing.geopandas import GeoDataFrame


def _make_task(profile: AerProfile) -> ExtractionTask:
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
    )


def test_extract_uses_profile_downloader():
    """Profile-level downloader takes precedence over batch-level."""
    mock_downloader = MagicMock()
    profile = AerProfile(
        name="test",
        resolution=1000.0,
        collections=["VJ202IMG"],
        collection_variables_map={"VJ202IMG": ["I01"]},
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
        collections=["VJ202IMG"],
        collection_variables_map={"VJ202IMG": ["I01"]},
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
        collections=["VJ202IMG"],
        collection_variables_map={"VJ202IMG": ["I01"]},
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
        collections=["VJ202IMG"],
        collection_variables_map={"VJ202IMG": ["I01"]},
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
