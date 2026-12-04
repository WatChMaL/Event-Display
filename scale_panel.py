"""
Static strip above the info panel: fixed charge scale.

  ┌ Échelle charge ──────────────────┐
  │ [✓] fixe   max [ 30.0 p.e. ]     │
  │ PMT saturés                    4 │
  └──────────────────────────────────┘

While unchecked, the field is greyed out and follows the current event's maximum, so
checking the box starts from the event on screen.
"""

from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import QLocale, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox, QDoubleSpinBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget,
)

from .info_panel import _section_label
from .theme import C_CHARGE


class ScalePanel(QWidget):

    changed = pyqtSignal()   # the scale to draw with is not the same any more

    def __init__(self, parent=None, show_title: bool = True):
        super().__init__(parent)
        self._event_max = 0.1

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        if show_title:   # the side menu wraps it in its own collapsible header instead
            root.addWidget(_section_label("Échelle charge"))

        controls = QHBoxLayout()
        controls.setContentsMargins(8, 6, 8, 2)
        controls.setSpacing(8)
        self.checkbox = QCheckBox("fixe")
        self.checkbox.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.spin = QDoubleSpinBox()
        # Dot decimals like the rest of the UI: a French locale reads "25.5" as 255.
        self.spin.setLocale(QLocale.c())
        self.spin.setRange(0.1, 1e6)
        self.spin.setDecimals(1)
        self.spin.setSuffix(" p.e.")
        self.spin.setKeyboardTracking(False)   # redraw once, not at every digit
        self.spin.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.spin.setFixedWidth(110)
        self.spin.setEnabled(False)
        controls.addWidget(self.checkbox)
        controls.addStretch()
        controls.addWidget(QLabel("max"))
        controls.addWidget(self.spin)
        root.addLayout(controls)

        counts = QHBoxLayout()
        counts.setContentsMargins(8, 2, 8, 6)
        name = QLabel("PMT saturés")
        name.setStyleSheet("color:#6b7280;")
        self.count_label = QLabel("—")
        self.count_label.setStyleSheet(f"color:{C_CHARGE};")
        counts.addWidget(name)
        counts.addStretch()
        counts.addWidget(self.count_label)
        root.addLayout(counts)

        self.checkbox.toggled.connect(self._on_toggled)
        self.spin.valueChanged.connect(lambda _: self.changed.emit())
        # Give the focus back after Enter, so that ← / → navigate events again.
        self.spin.editingFinished.connect(self.spin.clearFocus)

    def fixed_max(self) -> Optional[float]:
        """The fixed maximum in p.e., or None when the scale is automatic."""
        return self.spin.value() if self.checkbox.isChecked() else None

    def set_event_max(self, value: float) -> None:
        self._event_max = value
        if not self.checkbox.isChecked():
            self._show_event_max()

    def set_saturated(self, n: Optional[int]) -> None:
        self.count_label.setText("—" if n is None else str(n))

    def toggle(self) -> None:
        self.checkbox.toggle()

    def _show_event_max(self) -> None:
        self.spin.blockSignals(True)
        self.spin.setValue(self._event_max)
        self.spin.blockSignals(False)

    def _on_toggled(self, on: bool) -> None:
        self.spin.setEnabled(on)
        if not on:
            self._show_event_max()
        self.changed.emit()
