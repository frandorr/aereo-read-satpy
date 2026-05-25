"""aereo-extract-satpy plugin.

This package provides the SatpyExtractor for the AER ecosystem.  The
codebase is organised into four focused modules:

* `core`      – SatpyExtractor class and the thin `extract()` orchestrator.
* `config`    – `SatpyConfig` dataclass and `resolve_config()`.
* `io`        – Download, archive extraction, and cleanup helpers.
* `scene`     – Scene building, swath cropping, and per-cell processing.

Only `SatpyExtractor` is re-exported at the package level.
"""

from .core import SatpyExtractor

__all__ = ["SatpyExtractor"]
