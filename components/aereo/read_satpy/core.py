from __future__ import annotations

from typing import Any

import numpy as np
import shapely.ops
import xarray as xr
from aereo.interfaces import ExtractionTask, Reader, infer_dataset_time_bounds
from aereo.asset_downloader import download_task_assets, DownloaderCallable, extract_archives
from pyresample.geometry import AreaDefinition, SwathDefinition
from satpy.scene import Scene
from structlog import get_logger


logger = get_logger()


class ReadSatpy(Reader):
    """Satpy-based Reader plugin for AEREO.

    Reads raw satellite data using Satpy and returns it as an
    :class:`~aereo.interfaces.AereoDataset` (``xarray.Dataset``) in the
    native CRS.  Resampling, reprojection, and file writing are handled
    by separate pipeline stages.

    When the loaded data are on a ``SwathDefinition`` (e.g. VIIRS swath
    data) or a high-resolution ``AreaDefinition`` (e.g. GOES ABI full
    disk), the reader crops them to the bounding box of the task's
    patches before returning the dataset.  This avoids loading or
    resampling the entire scene when only a small patch is needed.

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

        # Crop data to the task's patch bounds before converting to
        # dataset.  This avoids loading the entire global swath into memory.
        self._crop_to_cells(scn, task)

        ds = scn.to_xarray_dataset(datasets=self.output_datasets)

        ds = infer_dataset_time_bounds(ds)
        return ds

    def _crop_to_cells(self, scn: Scene, task: ExtractionTask) -> None:
        """Crop all loaded datasets to the bounding box of the task's patches.

        Applies to both ``SwathDefinition`` and ``AreaDefinition``
        geometries.  The crop is performed once per task, before
        converting to an ``xr.Dataset``.

        Returns:
            None. The scene is modified in-place.
        """
        # Use only datasets that Satpy actually loaded, not every dataset
        # known to the reader. available_dataset_names() returns the latter
        # and may include bands (e.g. I01) that were not requested.
        variables = list(scn.keys())
        if not variables:
            return

        sample_ds = scn[variables[0]]
        area = sample_ds.attrs.get("area")
        if not isinstance(area, (SwathDefinition, AreaDefinition)):
            return

        # Collect WGS84 extents from all patches.
        extents = []
        for patch in task.patches:
            geom = patch.cell_geometry
            if geom is not None:
                extents.append(geom)

        if not extents:
            return

        union = shapely.ops.unary_union(extents)
        bounds = union.bounds  # (min_lon, min_lat, max_lon, max_lat)

        if bounds[0] > bounds[2]:
            logger.warning("crop_antimeridian_skip", bounds=bounds)
            return

        # Build the cropped area definition.
        if isinstance(area, SwathDefinition):
            lats = area.lats
            lons = area.lons
            row_mask = (lats >= bounds[1]) & (lats <= bounds[3])
            col_mask = (lons >= bounds[0]) & (lons <= bounds[2])

            rows = np.where(np.asarray(row_mask.any(axis=1)))[0]
            cols = np.where(np.asarray(col_mask.any(axis=0)))[0]

            if rows.size == 0 or cols.size == 0:
                logger.warning("crop_no_overlap", bounds=bounds)
                return

            row_slice = slice(int(rows[0]), int(rows[-1]) + 1)
            col_slice = slice(int(cols[0]), int(cols[-1]) + 1)

            cropped_lons = lons[row_slice, col_slice]
            cropped_lats = lats[row_slice, col_slice]
            cropped_area: SwathDefinition | AreaDefinition = SwathDefinition(
                lons=cropped_lons, lats=cropped_lats
            )
        else:
            crop_result = self._crop_indices_for_area_definition(area, bounds)
            if crop_result is None:
                logger.warning("crop_no_overlap", bounds=bounds)
                return
            row_slice, col_slice = crop_result
            cropped_area = area[row_slice, col_slice]

        # Iterate over loaded datasets only. Scene does not have .items(),
        # so we index by each loaded key to guarantee keys and values match.
        for ds_id in variables:
            ds = scn[ds_id]
            if ds.shape[-2:] != area.shape:
                continue
            # Use ellipsis so the slice targets the trailing (y, x)
            # dimensions regardless of whether the array is 2-D or has
            # leading dims.
            cropped_ds = ds[..., row_slice, col_slice]
            cropped_ds.attrs["area"] = cropped_area
            scn[ds_id] = cropped_ds

    def _crop_indices_for_area_definition(
        self, area: AreaDefinition, bounds: tuple[float, float, float, float]
    ) -> tuple[slice, slice] | None:
        """Return row/column slices that cover *bounds* inside *area*.

        Unlike the SwathDefinition path, this avoids calling
        ``area.get_lonlats()`` on the full grid, which can allocate many
        gigabytes for high-resolution geostationary full-disk scenes.
        Instead, it samples the WGS84 bounding box and converts lon/lat
        points to array indices using the area's projection.

        Args:
            area: The gridded area definition to crop.
            bounds: ``(min_lon, min_lat, max_lon, max_lat)`` of the patch
                union.

        Returns:
            A ``(row_slice, col_slice)`` tuple, or ``None`` if none of the
            sampled points project into the area.
        """
        min_lon, min_lat, max_lon, max_lat = bounds

        # Sample the bounding box with a small grid.  This handles patches
        # whose corners fall outside the visible disk (e.g. geostationary
        # edges) as long as some interior points are visible.
        lons = np.linspace(min_lon, max_lon, 5)
        lats = np.linspace(min_lat, max_lat, 5)
        lon_grid, lat_grid = np.meshgrid(lons, lats)

        # get_array_indices_from_lonlat returns (cols, rows).
        cols, rows = area.get_array_indices_from_lonlat(
            lon_grid.ravel(), lat_grid.ravel()
        )

        valid_cols = np.ma.compressed(cols)
        valid_rows = np.ma.compressed(rows)

        if valid_cols.size == 0 or valid_rows.size == 0:
            return None

        # Add a modest margin so the patch is fully contained.  Use at
        # least 10 pixels or 2% of the smaller dimension.
        margin = max(10, int(min(area.shape) * 0.02))

        c0 = max(0, int(valid_cols.min()) - margin)
        c1 = min(area.shape[1] - 1, int(valid_cols.max()) + margin)
        r0 = max(0, int(valid_rows.min()) - margin)
        r1 = min(area.shape[0] - 1, int(valid_rows.max()) + margin)

        return slice(r0, r1 + 1), slice(c0, c1 + 1)

        
