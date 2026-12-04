"""Small widgets of the right-hand menu: collapsible sections, toggle buttons, button grids."""

from __future__ import annotations

from typing import Callable

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QGridLayout, QHBoxLayout, QLabel, QPushButton, QSizePolicy,
                             QToolButton, QVBoxLayout, QWidget)


class Collapsible(QWidget):
    """A header bar (title + −/+ button) above a body widget."""

    def __init__(self, title: str, body: QWidget, expanded: bool = True, stretch: bool = False,
                 parent=None) -> None:
        super().__init__(parent)
        self.body, self.stretch = body, stretch
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        bar = QWidget()
        bar.setObjectName("sectionBar")
        bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        h = QHBoxLayout(bar)
        h.setContentsMargins(0, 0, 6, 0)
        self.title = QLabel(title)
        self.title.setObjectName("sectionTitle")
        self._btn = QToolButton()
        self._btn.setAutoRaise(True)
        self._btn.setFixedSize(20, 20)
        self._btn.clicked.connect(self.toggle)
        h.addWidget(self.title, 1)
        h.addWidget(self._btn)
        lay.addWidget(bar)
        lay.addWidget(body, 1 if stretch else 0)
        self.set_expanded(expanded)

    def set_title(self, text: str) -> None:
        self.title.setText(text)

    def set_expanded(self, on: bool) -> None:
        self.body.setVisible(on)
        self._btn.setText("−" if on else "+")
        self.setSizePolicy(QSizePolicy.Policy.Preferred,
                           QSizePolicy.Policy.Expanding if (on and self.stretch)
                           else QSizePolicy.Policy.Maximum)

    def is_expanded(self) -> bool:
        return self.body.isVisible()

    def toggle(self) -> None:
        self.set_expanded(not self.body.isVisible())


def toggle(text: str, slot: Callable | None = None, checked: bool = False, tip: str = "") -> QPushButton:
    """A checkable button; the style sheet shows its state (no ✓/✗ text, no inline colour)."""
    b = QPushButton(text)
    b.setCheckable(True)
    b.setChecked(checked)
    if tip:
        b.setToolTip(tip)
    if slot is not None:
        b.clicked.connect(lambda _=False: slot())
    return b


def button(text: str, slot: Callable | None = None, tip: str = "") -> QPushButton:
    b = QPushButton(text)
    if tip:
        b.setToolTip(tip)
    if slot is not None:
        b.clicked.connect(lambda _=False: slot())
    return b


def button_grid(buttons: list, ncol: int = 3) -> QWidget:
    w = QWidget()
    g = QGridLayout(w)
    g.setContentsMargins(6, 6, 6, 6)
    g.setHorizontalSpacing(4)
    g.setVerticalSpacing(4)
    for i, b in enumerate(buttons):
        g.addWidget(b, i // ncol, i % ncol)
    return w
