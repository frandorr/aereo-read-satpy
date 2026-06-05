from __future__ import annotations

import warnings

from satpy.scene import Scene

# Suppress RuntimeWarnings emitted by dask worker threads when computing
# trigonometric projections over NaN/space pixels (e.g. sin/cos on invalid
# values at the edges of the satellite disk). These are benign and expected —
# they result from out-of-Earth-disk pixels in geostationary imagery.
# `catch_warnings()` context managers cannot suppress these because dask
# workers run in separate threads that don't inherit thread-local warning filters.
warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning,
    message="invalid value encountered in.*",
)
# Suppress noisy xarray chunk-alignment warnings emitted by satpy's NetCDF
# reader (e.g. "The specified chunks separate the stored chunks along
# dimension ...").  These are benign — satpy uses its own chunking strategy
# and rechunks internally — but they flood the console during VIIRS reads.
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message="The specified chunks separate the stored chunks along dimension.*",
)
# Suppress xarray "Duplicate dimension names" warnings triggered by
# Sentinel-3 OLCI instrument_data.nc files that contain variables with
# dims=('bands', 'bands').  The data loads correctly despite the warning.
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message="Duplicate dimension names present.*",
)

# Suppress satpy's "Can't load ancillary dataset" log messages.
# These fire when OLCI radiance files reference *_unc.nc uncertainty
# datasets via the CF ``ancillary_variables`` attribute, but the unc
# files are intentionally excluded.  The warning is emitted through
# Python ``logging``, not ``warnings``, so a log filter is required.
import logging as _logging  # noqa: E402


class _AncillaryFilter(_logging.Filter):
    """Drop 'Can't load ancillary dataset' records from satpy reader."""

    def filter(self, record: _logging.LogRecord) -> bool:  # noqa: A003
        return "Can't load ancillary dataset" not in record.getMessage()


_logging.getLogger("satpy.readers.core.yaml_reader").addFilter(_AncillaryFilter())


def build_scene(
    paths: list[str],
    *,
    reader: str | None = None,
    variables: list[str] | None = None,
    calibration: str = "counts",
) -> Scene:
    """Initialise a satpy :class:`Scene`, validate variables, and load datasets.

    Args:
        paths: List of scene-ready file paths.
        reader: Satpy reader name (``None`` for auto-detection).
        variables: List of dataset variables to load. If ``None``, all
            available datasets are loaded.
        calibration: Satpy calibration mode.

    Returns:
        A satpy Scene with the requested datasets loaded.

    Raises:
        ValueError: If any requested variable is not available in the provided files.
    """
    if reader:
        scn = Scene(filenames=paths, reader=reader)
    else:
        scn = Scene(filenames=paths)

    if variables is None:
        variables = list(scn.available_dataset_names())

    available_datasets = set(scn.available_dataset_names())
    for var in variables:
        if var not in available_datasets:
            raise ValueError(
                f"Requested dataset {var} not available in {paths}. "
                f"Available datasets: {available_datasets}"
            )

    scn.load(variables, calibration=calibration)
    return scn
