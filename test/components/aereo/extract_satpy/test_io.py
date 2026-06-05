"""Tests for IO helpers."""

from __future__ import annotations

from pathlib import Path
from typing import cast
from unittest.mock import MagicMock, patch

import geopandas as gpd
from shapely.geometry import Point

from aereo.extract_satpy.io import cleanup_assets, download_assets, extract_archives
from aereo.interfaces import ExtractionTask, GridConfig
from pandera.typing.geopandas import GeoDataFrame


def _make_task(
    *,
    hrefs: list[str] | None = None,
    https_urls: list[str] | None = None,
    uri: str = "/tmp/test_output",
    task_context: dict | None = None,
) -> ExtractionTask:
    hrefs = hrefs or ["https://example.com/file.nc"]
    df = gpd.GeoDataFrame(
        {
            "id": [f"asset{i}" for i in range(len(hrefs))],
            "collection": ["VJ202IMG"] * len(hrefs),
            "start_time": ["2023-01-01T00:00:00"] * len(hrefs),
            "end_time": ["2023-01-01T00:01:00"] * len(hrefs),
            "href": hrefs,
        },
        geometry=[Point(0, 0)] * len(hrefs),
    )
    if https_urls:
        df["https_url"] = https_urls

    return ExtractionTask(
        assets=cast(GeoDataFrame, df),
        pipeline=[],
        uri=uri,
        grid_cells=[],
        grid_config=GridConfig(target_grid_dist=10_000),
        task_context=task_context or {},
    )


@patch("aereo.extract_satpy.io.download_assets_safely")
def test_download_assets_uses_https_for_custom_downloader(mock_download: MagicMock) -> None:
    mock_downloader = MagicMock()
    task = _make_task(
        hrefs=["s3://bucket/file.nc"],
        https_urls=["https://example.com/file.nc"],
    )

    paths = download_assets(task, downloader=mock_downloader)

    assert mock_download.called
    call_kwargs = mock_download.call_args.kwargs
    assert call_kwargs["hrefs"][0].startswith("https")
    assert paths == [str(call_kwargs["local_paths"][0])]


@patch("aereo.extract_satpy.io.download_assets_safely")
def test_download_assets_uses_s3_when_no_custom_downloader(mock_download: MagicMock) -> None:
    task = _make_task(
        hrefs=["s3://bucket/file.nc"],
        https_urls=["https://example.com/file.nc"],
    )

    paths = download_assets(task)

    assert mock_download.called
    call_kwargs = mock_download.call_args.kwargs
    assert call_kwargs["hrefs"][0].startswith("s3")
    assert paths == [str(call_kwargs["local_paths"][0])]


@patch("aereo.extract_satpy.io.extract_asset_safely")
def test_extract_archives_expands_zip_with_sen3(mock_extract: MagicMock, tmp_path: Path) -> None:
    zip_path = tmp_path / "test.zip"
    zip_path.write_text("dummy")

    extract_dir = tmp_path / "test"
    extract_dir.mkdir()
    sen3_dir = extract_dir / "foo.SEN3"
    sen3_dir.mkdir()
    nc_file = sen3_dir / "Oa08_radiance.nc"
    nc_file.write_text("fake nc")

    result = extract_archives([str(zip_path)])

    mock_extract.assert_called_once_with(zip_path, extract_dir)
    assert len(result) == 1
    assert result[0].endswith("_radiance.nc")


def test_extract_archives_passes_through_non_zip() -> None:
    paths = ["/tmp/file.nc", "/tmp/file2.tif"]
    result = extract_archives(paths)
    assert result == paths


@patch("aereo.extract_satpy.io.extract_asset_safely")
def test_extract_archives_skips_unrecognised_files(mock_extract: MagicMock, tmp_path: Path) -> None:
    zip_path = tmp_path / "test.zip"
    zip_path.write_text("dummy")

    extract_dir = tmp_path / "test"
    extract_dir.mkdir()
    sen3_dir = extract_dir / "foo.SEN3"
    sen3_dir.mkdir()
    (sen3_dir / "Oa08_radiance.nc").write_text("fake nc")
    (sen3_dir / "geo_coordinates.nc").write_text("fake geo")
    (sen3_dir / "Oa08_radiance_unc.nc").write_text("fake unc")
    (sen3_dir / "removed_pixels.nc").write_text("fake")
    (sen3_dir / "time_coordinates.nc").write_text("fake")
    (sen3_dir / "tie_geo_coordinates.nc").write_text("fake")

    result = extract_archives([str(zip_path)])

    basenames = {Path(r).name for r in result}
    assert basenames == {"Oa08_radiance.nc", "geo_coordinates.nc"}
    assert len(result) == 2


@patch("aereo.extract_satpy.io.extract_asset_safely")
def test_extract_archives_mixed_zip_and_non_zip(mock_extract: MagicMock, tmp_path: Path) -> None:
    zip_path = tmp_path / "test.zip"
    zip_path.write_text("dummy")
    nc_path = tmp_path / "file.nc"
    nc_path.write_text("fake nc")

    extract_dir = tmp_path / "test"
    extract_dir.mkdir()

    result = extract_archives([str(zip_path), str(nc_path)])

    assert len(result) == 2
    assert result[0] == str(zip_path)
    assert result[1] == str(nc_path)


@patch("aereo.extract_satpy.io.cleanup_asset_safely")
def test_cleanup_assets_passes_chunk_context(mock_cleanup: MagicMock) -> None:
    task = _make_task(task_context={"chunk_id": 3, "total_chunks": 10})

    cleanup_assets(["/tmp/file1.nc", "/tmp/file2.nc"], task)

    assert mock_cleanup.call_count == 2
    first_call = mock_cleanup.call_args_list[0]
    assert first_call.kwargs["local_path"] == Path("/tmp/file1.nc")
    assert first_call.kwargs["chunk_id"] == 3
    assert first_call.kwargs["total_chunks"] == 10
