from __future__ import annotations

import gc
from typing import Any

import xarray as xr
from aereo.interfaces import ExtractionTask, Reader, infer_dataset_time_bounds
from satpy.scene import Scene
from structlog import get_logger

from .io import cleanup_assets, download_assets, extract_archives

logger = get_logger()

READER_MAP: dict[str, str] = {
    "S3OLCI": "olci_l1b",
    "S3SLSTR": "slstr_l1b",
    "VJ202IMG": "viirs_l1b",
    "VNP02IMG": "viirs_l1b",
}


def _resolve_reader(collection: str | None, reader: str | None) -> str | None:
    """Resolve satpy reader from explicit param or collection mapping.

    Args:
        collection: Collection name (e.g. ``"S3OLCI"``).
        reader: Explicit satpy reader name (e.g. ``"olci_l1b"``).

    Returns:
        The resolved reader name, or ``None`` for auto-detection.
    """
    if reader is not None:
        return reader
    if collection is not None:
        return READER_MAP.get(collection)
    return None


class ReadSatpy(Reader):
    """Satpy-based Reader plugin for AEREO.

    Reads raw satellite data using Satpy and returns it as an
    :class:`~aereo.interfaces.AereoDataset` (``xarray.Dataset``) in the
    native CRS.  Resampling, reprojection, and file writing are handled
    by separate pipeline stages.
    """

    reader: str | None = None
    calibration: str = "counts"
    variables: list[str] | None = None
    cache_dir: str | None = None
    downloader: Any | None = None
    download_workers: int | None = None

    def __call__(self, task: ExtractionTask) -> xr.Dataset:
        """Read data for the given task.

        Args:
            task: The extraction task containing assets to read.

        Returns:
            ``xr.Dataset`` containing the loaded data variables with
            inferred temporal bounds.

        Raises:
            ValueError: If a requested variable is not available in the
                downloaded assets.
        """
        local_paths = download_assets(
            task,
            downloader=self.downloader,
            download_workers=self.download_workers,
        )
        scene_paths = extract_archives(local_paths)

        reader = self.reader
        if reader is None and not task.assets.empty:
            collection = task.assets["collection"].iloc[0]
            reader = _resolve_reader(collection, None)

        try:
            ds = self._read_scene(scene_paths, reader=reader)
        finally:
            cleanup_assets(local_paths, task)

        ds = infer_dataset_time_bounds(ds)
        return ds

    def _read_scene(
        self,
        scene_paths: list[str],
        *,
        reader: str | None = None,
    ) -> xr.Dataset:
        """Build a satpy Scene from *scene_paths* and return as ``xr.Dataset``."""
        if reader:
            scn = Scene(filenames=scene_paths, reader=reader)
        else:
            scn = Scene(filenames=scene_paths)

        variables = self.variables
        if variables is None:
            variables = list(scn.available_dataset_names())

        available = set(scn.available_dataset_names())
        missing = [var for var in variables if var not in available]
        if missing:
            raise ValueError(
                f"Requested datasets not available in {scene_paths}: {missing}. "
                f"Available datasets: {available}"
            )

        scn.load(variables, calibration=self.calibration)

        data_vars: dict[str, xr.DataArray] = {}
        for var in variables:
            data_vars[var] = scn[var]

        ds = xr.Dataset(data_vars)

        scn.unload()
        del scn
        gc.collect()

        return ds
