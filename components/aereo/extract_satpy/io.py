from __future__ import annotations

from pathlib import Path
from typing import Any

from aereo.asset_downloader import (
    cleanup_asset_safely,
    download_asset_safely,
    extract_asset_safely,
)
from aereo.interfaces import ExtractionTask
from structlog import get_logger

from .config import SatpyConfig, create_metadata_from_row

logger = get_logger()


def download_assets(task: ExtractionTask, config: SatpyConfig) -> list[str]:
    """Download every file referenced in *task* and return local paths.

    When a custom *downloader* is configured, HTTPS URLs are preferred over S3
    so that the downloader receives a scheme it can handle.
    """
    # Minimal params needed by ``create_metadata_from_row`` for the download
    # phase (calibration and dataset_name do not affect path resolution).
    params: dict[str, Any] = {
        "dataset_name": config.variables[0] if config.variables else "unknown",
        "calibration": config.calibration,
    }

    local_paths: list[str] = []
    for _, row in task.assets.iterrows():
        meta_row = create_metadata_from_row(
            row, params, task, collection=config.joined_collection
        )
        href = meta_row.href
        if config.downloader is not None:
            https_url = row.get("https_url")
            if https_url:
                href = https_url

        download_asset_safely(
            href=href,
            local_path=meta_row.local_path,
            s3_client=config.s3_client,
            http_session=config.http_session,
            downloader=config.downloader,
        )
        local_paths.append(str(meta_row.local_path))
        logger.debug(
            "file_downloaded",
            local_path=str(meta_row.local_path),
            engine="pyresample",
        )

    return local_paths


def _allowed_sen3_file(path: Path) -> bool:
    """Return True for NetCDF files that satpy's OLCI reader can load."""
    name = path.name
    if name.endswith("_unc.nc"):
        return False
    if name in {
        "removed_pixels.nc",
        "time_coordinates.nc",
        "tie_geo_coordinates.nc",
    }:
        return False
    return True


def extract_archives(local_paths: list[str]) -> list[str]:
    """Expand ZIP archives (e.g. Sentinel-3 ``.SEN3`` products) and return scene-ready paths.

    Uses :func:`extract_asset_safely` so that concurrent workers never
    partially overwrite the same extraction directory.

    Non-ZIP paths are returned unchanged.
    """
    scene_paths: list[str] = []
    for p in local_paths:
        path = Path(p)
        if path.suffix == ".zip":
            extract_dir = path.parent / path.stem
            extract_asset_safely(path, extract_dir)

            sen3_dirs = [
                d
                for d in extract_dir.iterdir()
                if d.is_dir() and d.suffix == ".SEN3"
            ]
            if sen3_dirs:
                # Exclude uncertainty and ancillary files that satpy's OLCI
                # reader tries to load as datasets but cannot handle.
                nc_files = [
                    f for f in sen3_dirs[0].glob("*.nc") if _allowed_sen3_file(f)
                ]
                scene_paths.extend(str(f) for f in nc_files)
            else:
                scene_paths.append(str(p))
        else:
            scene_paths.append(str(p))
    return scene_paths


def cleanup_assets(local_paths: list[str], task: ExtractionTask) -> None:
    """Remove downloaded assets, respecting chunked-task context."""
    for local_path in local_paths:
        cleanup_asset_safely(
            local_path=Path(local_path),
            chunk_id=task.task_context.get("chunk_id"),
            total_chunks=task.task_context.get("total_chunks", 1),
        )
