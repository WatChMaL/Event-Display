"""The interactive viewer (PyQt6 + pyqtgraph). Needs the ``gui`` extra."""

try:
    from PyQt6 import QtGui  # noqa: F401  (QtCore alone loads without the GUI system libraries)
    import pyqtgraph  # noqa: F401
except ModuleNotFoundError as err:      # pragma: no cover - exercised only without the extra
    raise ImportError(f"the viewer needs PyQt6 and pyqtgraph ({err}): "
                      f"pip install 'watchmal-event-display[gui]'") from err
except ImportError as err:              # pragma: no cover - installed, but not loadable here
    raise ImportError(
        f"PyQt6 is installed but cannot load here ({err}). The machine or container lacks the "
        f"system libraries Qt needs (libxkbcommon, libEGL, libfontconfig, libxcb-*): run the "
        f"viewer where they exist, or use the headless readers and watchmal_display.mpl / "
        f".plotly3d.") from err
