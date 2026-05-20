from pathlib import Path
from typing import cast
from unittest.mock import MagicMock, patch

import geopandas as gpd
import pytest
from shapely.geometry import Point

from aer.interfaces.core import AerProfile, ExtractionTask, GridConfig
from aer.extract_satpy.config import resolve_config
from aer.extract_satpy.io import cleanup_assets, download_assets, extract_archives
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


def _make_task_with_https(profile: AerProfile) -> ExtractionTask:
    df = gpd.GeoDataFrame(
        {
            "id": ["asset1"],
            "collection": ["VJ202IMG"],
            "start_time": ["2023-01-01T00:00:00"],
            "end_time": ["2023-01-01T00:01:00"],
            "href": ["s3://bucket/file.nc"],
            "https_url": ["https://example.com/file.nc"],
        },
        geometry=[Point(0, 0)],
    )
    return ExtractionTask(
        assets=cast(GeoDataFrame, df),
        profile=profile,
        uri=str(Path("/tmp/test_output")),
        grid_cells=[],
        grid_config=GridConfig(target_grid_dist=10_000),
    )


@patch("aer.extract_satpy.io.download_asset_safely")
def test_download_assets_uses_https_for_custom_downloader(mock_download: MagicMock) -> None:
    mock_downloader = MagicMock()
    profile = AerProfile(
        name="test",
        resolution=1000.0,
        collections={"VJ202IMG": ["I01"]},
        downloader=mock_downloader,
    )
    task = _make_task_with_https(profile)
    config = resolve_config(task, {})

    paths = download_assets(task, config)

    assert mock_download.called
    call_kwargs = mock_download.call_args.kwargs
    assert call_kwargs["href"].startswith("https")
    assert paths == [str(call_kwargs["local_path"])]


@patch("aer.extract_satpy.io.download_asset_safely")
def test_download_assets_uses_s3_when_no_custom_downloader(mock_download: MagicMock) -> None:
    profile = AerProfile(
        name="test",
        resolution=1000.0,
        collections={"VJ202IMG": ["I01"]},
    )
    task = _make_task_with_https(profile)
    config = resolve_config(task, {})

    paths = download_assets(task, config)

    assert mock_download.called
    call_kwargs = mock_download.call_args.kwargs
    assert call_kwargs["href"].startswith("s3")
    assert paths == [str(call_kwargs["local_path"])]


@patch("aer.extract_satpy.io.download_asset_safely")
def test_download_assets_passes_clients_and_downloader(mock_download: MagicMock) -> None:
    mock_downloader = MagicMock()
    mock_s3 = MagicMock()
    mock_http = MagicMock()
    profile = AerProfile(
        name="test",
        resolution=1000.0,
        collections={"VJ202IMG": ["I01"]},
        downloader=mock_downloader,
    )
    task = _make_task(profile)
    config = resolve_config(
        task, {"s3_client": mock_s3, "http_session": mock_http}
    )

    download_assets(task, config)

    call_kwargs = mock_download.call_args.kwargs
    assert call_kwargs["downloader"] is mock_downloader
    assert call_kwargs["s3_client"] is mock_s3
    assert call_kwargs["http_session"] is mock_http


@patch("aer.extract_satpy.io.zipfile.ZipFile")
def test_extract_archives_expands_zip_with_sen3(mock_zip_cls: MagicMock, tmp_path: Path) -> None:
    zip_path = tmp_path / "test.zip"
    zip_path.write_text("dummy")

    extract_dir = tmp_path / "test"
    extract_dir.mkdir()
    sen3_dir = extract_dir / "foo.SEN3"
    sen3_dir.mkdir()
    # Use a real radiance filename that the allowlist recognises
    nc_file = sen3_dir / "Oa08_radiance.nc"
    nc_file.write_text("fake nc")

    # Make ZipFile context manager a no-op; we simulate extraction above
    mock_zip_cls.return_value.__enter__ = MagicMock(return_value=MagicMock())
    mock_zip_cls.return_value.__exit__ = MagicMock(return_value=False)

    result = extract_archives([str(zip_path)])

    assert len(result) == 1
    assert result[0].endswith("_radiance.nc")


def test_extract_archives_passes_through_non_zip() -> None:
    paths = ["/tmp/file.nc", "/tmp/file2.tif"]
    result = extract_archives(paths)
    assert result == paths


def test_extract_archives_skips_unrecognised_files(tmp_path: Path) -> None:
    """Only files matching the satpy reader allowlist should be included.

    Sentinel-3 .SEN3 dirs contain *_unc.nc, removed_pixels.nc,
    time_coordinates.nc, etc. that satpy cannot load.
    """
    zip_path = tmp_path / "test.zip"
    zip_path.write_text("dummy")

    extract_dir = tmp_path / "test"
    extract_dir.mkdir()
    sen3_dir = extract_dir / "foo.SEN3"
    sen3_dir.mkdir()
    # Recognised by allowlist
    (sen3_dir / "Oa08_radiance.nc").write_text("fake nc")
    (sen3_dir / "geo_coordinates.nc").write_text("fake geo")
    # NOT recognised — should be filtered out
    (sen3_dir / "Oa08_radiance_unc.nc").write_text("fake unc")
    (sen3_dir / "removed_pixels.nc").write_text("fake")
    (sen3_dir / "time_coordinates.nc").write_text("fake")
    (sen3_dir / "tie_geo_coordinates.nc").write_text("fake")

    with patch("aer.extract_satpy.io.zipfile.ZipFile"):
        result = extract_archives([str(zip_path)])

    basenames = {Path(r).name for r in result}
    assert basenames == {"Oa08_radiance.nc", "geo_coordinates.nc"}
    assert len(result) == 2


def test_extract_archives_mixed_zip_and_non_zip(tmp_path: Path) -> None:
    zip_path = tmp_path / "test.zip"
    zip_path.write_text("dummy")
    nc_path = tmp_path / "file.nc"
    nc_path.write_text("fake nc")

    # Pre-create the extract dir (no .SEN3 inside) so zip fallback path is exercised
    extract_dir = tmp_path / "test"
    extract_dir.mkdir()

    # No .SEN3 dir inside, so zip falls back to original path
    with patch("aer.extract_satpy.io.zipfile.ZipFile"):
        result = extract_archives([str(zip_path), str(nc_path)])

    assert len(result) == 2
    assert result[0] == str(zip_path)
    assert result[1] == str(nc_path)


def _make_task_with_context(
    profile: AerProfile,
    task_context: dict[str, object],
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
        grid_cells=[],
        grid_config=grid_config or GridConfig(target_grid_dist=10_000),
        task_context=task_context,
    )


@patch("aer.extract_satpy.io.cleanup_asset_safely")
def test_cleanup_assets_passes_chunk_context(mock_cleanup: MagicMock) -> None:
    profile = AerProfile(
        name="test",
        resolution=1000.0,
        collections={"VJ202IMG": ["I01"]},
    )
    task = _make_task_with_context(profile, {"chunk_id": 3, "total_chunks": 10})

    cleanup_assets(["/tmp/file1.nc", "/tmp/file2.nc"], task)

    assert mock_cleanup.call_count == 2
    first_call = mock_cleanup.call_args_list[0]
    assert first_call.kwargs["local_path"] == Path("/tmp/file1.nc")
    assert first_call.kwargs["chunk_id"] == 3
    assert first_call.kwargs["total_chunks"] == 10
