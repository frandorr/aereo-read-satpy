from __future__ import annotations

from pathlib import Path
from aereo.asset_downloader import (
    cleanup_asset_safely,
    download_assets_safely,
    extract_asset_safely,
)
from aereo.interfaces import ExtractionTask
from structlog import get_logger

from .config import SatpyConfig, build_meta_params, create_metadata_from_row

logger = get_logger()


def download_assets(task: ExtractionTask, config: SatpyConfig) -> list[str]:
    """Download every file referenced in *task* and return local paths.

    When a custom *downloader* is configured, HTTPS URLs are preferred over S3
    so that the downloader receives a scheme it can handle.

    Args:
        task: The extraction task containing asset references.
        config: Resolved Satpy configuration.

    Returns:
        List of local filesystem paths to the downloaded assets.
    """
    # Minimal params needed by ``create_metadata_from_row`` for the download
    # phase (calibration and dataset_name do not affect path resolution).
    params = build_meta_params(config)

    hrefs: list[str] = []
    local_paths: list[Path] = []
    for _, row in task.assets.iterrows():
        meta_row = create_metadata_from_row(
            row, params, task, collection=config.joined_collection
        )
        href = meta_row.href
        if config.downloader is not None:
            https_url = row.get("https_url")
            if https_url:
                href = https_url

        hrefs.append(href)
        local_paths.append(meta_row.local_path)

    download_assets_safely(
        hrefs=hrefs,
        local_paths=local_paths,
        downloader=config.downloader,
        max_workers=config.download_workers,
    )

    for lp in local_paths:
        logger.debug(
            "file_downloaded",
            local_path=str(lp),
            engine="pyresample",
        )

    return [str(lp) for lp in local_paths]


_SEN3_EXCLUDED_SUFFIX = "_unc.nc"
_SEN3_EXCLUDED_FILES = frozenset({
    "removed_pixels.nc",
    "time_coordinates.nc",
    "tie_geo_coordinates.nc",
})


def _allowed_sen3_file(path: Path) -> bool:
    """Return True for NetCDF files that satpy's OLCI reader can load."""
    name = path.name
    if name.endswith(_SEN3_EXCLUDED_SUFFIX):
        return False
    if name in _SEN3_EXCLUDED_FILES:
        return False
    return True


def extract_archives(local_paths: list[str]) -> list[str]:
    """Expand ZIP archives (e.g. Sentinel-3 ``.SEN3`` products) and return scene-ready paths.

    Uses :func:`extract_asset_safely` so that concurrent workers never
    partially overwrite the same extraction directory.

    Non-ZIP paths are returned unchanged.

    Args:
        local_paths: List of local file paths (may include ``.zip`` files).

    Returns:
        List of scene-ready file paths with archives expanded.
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
    """Remove downloaded assets, respecting chunked-task context.

    Args:
        local_paths: List of local file paths to clean up.
        task: The extraction task (used to read ``chunk_id`` / ``total_chunks``).
    """
    for local_path in local_paths:
        cleanup_asset_safely(
            local_path=Path(local_path),
            chunk_id=task.task_context.get("chunk_id"),
            total_chunks=task.task_context.get("total_chunks", 1),
        )
