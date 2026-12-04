"""The interactive viewer (PyQt6 + pyqtgraph). Needs the ``gui`` extra."""

try:
    import pyqtgraph  # noqa: F401
    from PyQt6 import QtCore  # noqa: F401
except ImportError as err:      # pragma: no cover - exercised only without the extra
    raise ImportError(f"the viewer needs PyQt6 and pyqtgraph ({err}): "
                      f"pip install 'watchmal-event-display[gui]'") from err
