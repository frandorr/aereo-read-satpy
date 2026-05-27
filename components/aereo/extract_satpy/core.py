import gc
from collections.abc import Mapping
from typing import Any, Sequence, cast

import attrs
import geopandas as gpd
from aereo.interfaces import ExtractionTask, Extractor, PluginParam
from aereo.schemas import ArtifactSchema
from pandera.typing.geopandas import GeoDataFrame
from structlog import get_logger

from .config import resolve_config
from .io import cleanup_assets, download_assets, extract_archives
from .scene import build_scene, process_cells

logger = get_logger()


class SatpyExtractor(Extractor):
    """Generic extractor plugin using Satpy."""

    supported_collections: Sequence[str] = []

    # Meta-level parameters forwarded to the download / IO layer.
    optional_params = [
        PluginParam(name="downloader", type="str", description="Custom downloader import path or callable"),
        PluginParam(name="cache_dir", type="path", description="Local directory for cached downloads"),
        PluginParam(name="reader", type="str", description="Satpy reader name"),
        PluginParam(name="resampler", type="str", description="Resampler name", default="nearest"),
        PluginParam(
            name="calibration",
            type="str",
            description="Calibration name",
            default="counts",
            choices=["counts", "reflectance", "radiance", "brightness_temperature"],
        ),
        PluginParam(name="delay_writes", type="bool", description="Delay writes to disk", default=False),
        PluginParam(name="predictor", type="str", description="Compression predictor", default=None),
        PluginParam(name="zlevel", type="int", description="Compression level", default=1),
        PluginParam(name="download_workers", type="int", description="Max threads for concurrent asset downloads", default=None),
    ]

    def extract(
        self,
        extraction_task: ExtractionTask,
        extract_params: Mapping[str, Any] | None = None,
    ) -> GeoDataFrame[ArtifactSchema]:
        """Extract using satpy Scene.resample() with pyresample AreaDefinitions.

        Memory management: the Scene, resampled scenes, and DataArrays are
        explicitly deleted after use.  ``gc.collect()`` is called at key
        points to ensure dask graphs and xarray circular references are
        reclaimed promptly — this is critical when running under process-based
        backends because each worker process runs many tasks sequentially.

        Swath-based scenes (e.g. VIIRS, MODIS, Sentinel-3 OLCI/SLSTR) are
        automatically pre-cropped to the bounding box of the task's grid-cell
        union before the per-cell ``resample()`` loop. This avoids redundant
        full-swath projection for every cell. Gridded scenes (e.g. GOES ABI)
        are unaffected. Pre-crop is skipped when the cell union spans the
        antimeridian or does not overlap the swath.

        Args:
            extraction_task: The task containing assets and grid cells to extract.
            extract_params: Meta-level or tool-level parameters (e.g.
                ``downloader``, ``cache_dir``).
                Domain-specific configuration such as ``padding``,
                ``resampling``, ``calibration``, ``reader``, and ``satellite``
                should be defined on ``extraction_task.profile``.

        Returns:
            GeoDataFrame containing references to extracted artifacts.
        """
        config = resolve_config(extraction_task, dict(extract_params or {}))
        local_paths = download_assets(extraction_task, config)
        scene_paths = extract_archives(local_paths)

        scene = build_scene(scene_paths, config)
        try:
            artifacts = process_cells(scene, extraction_task, config)
        finally:
            scene.unload()
            del scene
            gc.collect()

        cleanup_assets(local_paths, extraction_task)

        if not artifacts:
            raise ValueError(f"All grid cells failed for granule: {config.joined_collection}")

        gdf = gpd.GeoDataFrame([attrs.asdict(a) for a in artifacts], geometry="geometry")
        return cast(GeoDataFrame[ArtifactSchema], ArtifactSchema.validate(gdf))

    @staticmethod
    def _get_grid_cells(extraction_task: ExtractionTask) -> Sequence[Any]:
        """Return the grid cells for a task.

        Prefer ``extraction_task.grid_cells`` (set by :meth:`prepare_for_extraction`)
        so that engines use the exact, pre-computed subset of cells.

        Args:
            extraction_task: The task whose grid cells should be retrieved.

        Returns:
            Sequence of grid-cell objects.
        """
        if hasattr(extraction_task, "grid_cells") and extraction_task.grid_cells:
            return extraction_task.grid_cells
        return extraction_task.task_context.get("grid_cells", [])
