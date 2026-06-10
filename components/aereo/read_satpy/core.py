from __future__ import annotations

from typing import Any

import xarray as xr
from aereo.interfaces import ExtractionTask, Reader, infer_dataset_time_bounds
from aereo.asset_downloader import download_task_assets, DownloaderCallable, extract_archives
from satpy.scene import Scene
from structlog import get_logger


logger = get_logger()


class ReadSatpy(Reader):
    """Satpy-based Reader plugin for AEREO.

    Reads raw satellite data using Satpy and returns it as an
    :class:`~aereo.interfaces.AereoDataset` (``xarray.Dataset``) in the
    native CRS.  Resampling, reprojection, and file writing are handled
    by separate pipeline stages.

    Args:
        reader: Satpy reader to use (e.g. ``"olci_l1b"``).
        reader_kwargs: Keyword arguments to pass to the reader (default: ``None``).
        wishlist: List of dataset names to load from the scene (default: ``None``).
        calibration: Calibration mode to use (default: ``"*"``).
        resolution: Resolution to use (default: ``"*"``).
        polarization: Polarization to use (default: ``"*"``).
        level: Level to use (default: ``"*"``).
        modifiers: Modifiers to use (default: ``"*"``).
        generate: Whether to generate the datasets (default: ``True``).
        unload: Whether to unload the datasets after loading (default: ``True``).
        downloader: Optional custom downloader callable (default: ``None``).
        download_workers: Max threads for concurrent asset downloads (default: ``1``).
        output_datasets: List of dataset names to return (default: ``None``).

    """

    reader: str | None = None
    reader_kwargs: dict[str, Any] | None = None
    wishlist: list[str] | None = None
    calibration: str = "*"
    resolution: str = "*"
    polarization: str = "*"
    level: str = "*"
    modifiers: str = "*"
    generate: bool = True
    unload: bool = True
    downloader: DownloaderCallable | None = None
    download_workers: int = 1
    output_datasets: list[str] | None = None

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
        local_paths = download_task_assets(
            task,
            downloader=self.downloader,
            download_workers=self.download_workers,
        )
        scene_paths = extract_archives(local_paths)

        try:
            scn = Scene(filenames=scene_paths, reader=self.reader, reader_kwargs=self.reader_kwargs)
        except ValueError as exc:
            msg = str(exc)
            if "No supported files found" in msg and "cannot find module" in msg:
                # Satpy raises this when a reader dependency (e.g. netCDF4,
                # pyhdf, h5netcdf) is missing.  Parse the missing module from
                # the nested error message so the user gets a clear hint.
                import re

                match = re.search(r"No module named ['\"]([^'\"]+)['\"]", msg)
                missing = match.group(1) if match else "a required dependency"
                raise RuntimeError(
                    f"Satpy reader '{self.reader}' requires {missing} which is not "
                    f"installed.  Install it (e.g. 'pip install {missing}') and try again."
                ) from exc
            raise

        scn.load(
            self.wishlist,
            calibration=self.calibration,
            resolution=self.resolution,
            polarization=self.polarization,
            level=self.level,
            modifiers=self.modifiers,
            generate=self.generate,
        )

        if not scn.available_dataset_names():
            raise ValueError(
                f"Satpy loaded zero datasets from {scene_paths} with reader "
                f"'{self.reader}'.  Check that the files match the reader and that "
                f"the requested calibration ('{self.calibration}') / wishlist "
                f"({self.wishlist}) are supported by this data product."
            )

        ds = scn.to_xarray_dataset(datasets=self.output_datasets)

        ds = infer_dataset_time_bounds(ds)
        return ds
