"""Event displays for water-Cherenkov detectors.

Layers, each usable without the ones above it:

* ``watchmal_display.geometry`` / ``detectors`` — PMT geometry and the tube_id base.
* ``watchmal_display.io`` — readers that turn a file into :class:`~watchmal_display.event.Event`.
* ``watchmal_display.plotly3d`` / ``mpl`` — notebook and static figures.
* ``watchmal_display.qt`` — the interactive viewer (``watchmal-display FILE``).
"""

from .event import Event, PmtMap, SubEvent
from .geometry import Geometry

__all__ = ["Event", "Geometry", "PmtMap", "SubEvent", "open_file"]
__version__ = "0.1.0"


def open_file(*args, **kwargs):
    """Open an event file with the right reader; see :func:`watchmal_display.io.open_file`."""
    from .io import open_file as _open
    return _open(*args, **kwargs)
