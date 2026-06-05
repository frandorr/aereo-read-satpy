"""aereo-extract-satpy plugin.

This package provides the :class:`ReadSatpy` Reader for the AEREO
framework.  The codebase is organised into focused modules:

* `core` – :class:`ReadSatpy` Reader implementation.
* `io`   – Download, archive extraction, and cleanup helpers.
* `scene` – Scene building and variable validation helpers.
"""

from .core import ReadSatpy

__all__ = ["ReadSatpy"]
