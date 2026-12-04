"""
Fixed charge scale:

  [✓] fixed   max [ 30.0 p.e. ]
  saturated PMTs                 4

While unchecked, the field is greyed out and follows the current event's maximum, so checking
the box starts from the event on screen.
"""

from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import QLocale, Qt, pyqtSignal
from PyQt6.QtWidgets import QCheckBox, QDoubleSpinBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget


class ScalePanel(QWidget):

    changed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._event_max = 0.1
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 6, 8, 6)
        controls = QHBoxLayout()
        self.checkbox = QCheckBox("fixed")
        self.checkbox.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.spin = QDoubleSpinBox()
        self.spin.setLocale(QLocale.c())          # a French locale reads "25.5" as 255
        self.spin.setRange(0.1, 1e6)
        self.spin.setDecimals(1)
        self.spin.setSuffix(" p.e.")
        self.spin.setKeyboardTracking(False)       # redraw once, not at every digit
        self.spin.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.spin.setFixedWidth(110)
        self.spin.setEnabled(False)
        controls.addWidget(self.checkbox)
        controls.addStretch()
        controls.addWidget(QLabel("max"))
        controls.addWidget(self.spin)
        root.addLayout(controls)
        counts = QHBoxLayout()
        name = QLabel("saturated PMTs")
        name.setObjectName("muted")
        self.count_label = QLabel("—")
        self.count_label.setObjectName("accent-charge")
        counts.addWidget(name)
        counts.addStretch()
        counts.addWidget(self.count_label)
        root.addLayout(counts)
        self.checkbox.toggled.connect(self._on_toggled)
        self.spin.valueChanged.connect(lambda _: self.changed.emit())
        self.spin.editingFinished.connect(self.spin.clearFocus)   # ← / → navigate again

    def fixed_max(self) -> Optional[float]:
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
