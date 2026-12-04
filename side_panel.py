"""
Collapsible sections for the right-hand menu.

``Collapsible(title, body)``: a header bar (title + a small −/+ button) above a body widget;
clicking the button hides or shows the body, the header stays. The right menu stacks them
(Display, Tools, Panels, Charge scale, Event info, Topology, Primaries, PMT).
"""

from __future__ import annotations

from PyQt6.QtWidgets import (
    QGridLayout, QHBoxLayout, QLabel, QSizePolicy, QToolButton, QVBoxLayout, QWidget,
)

HEADER_QSS = ("color:#e8ecf4; font-weight:bold; font-size:12px; padding:6px 0 6px 8px;"
              "background:#13161d;")
BAR_QSS = "background:#13161d; border-bottom:1px solid #252a36;"


class Collapsible(QWidget):
    """Header with a −/+ toggle above a body widget."""

    def __init__(self, title: str, body: QWidget, expanded: bool = True,
                 stretch: bool = False, parent=None) -> None:
        super().__init__(parent)
        self.body = body
        self.stretch = stretch
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        bar = QWidget()
        bar.setStyleSheet(BAR_QSS)
        h = QHBoxLayout(bar)
        h.setContentsMargins(0, 0, 6, 0)
        h.setSpacing(0)
        self.title = QLabel(title)
        self.title.setStyleSheet(HEADER_QSS)
        self._btn = QToolButton()
        self._btn.setAutoRaise(True)
        self._btn.setFixedSize(20, 20)
        self._btn.setStyleSheet("color:#9ca3af; font-weight:bold; border:none;")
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
        self._btn.setToolTip("Collapse" if on else "Expand")
        # a collapsed section must not take the vertical space its body would have had
        self.setSizePolicy(QSizePolicy.Policy.Preferred,
                           QSizePolicy.Policy.Expanding if (on and self.stretch)
                           else QSizePolicy.Policy.Maximum)

    def is_expanded(self) -> bool:
        return self.body.isVisible()

    def toggle(self) -> None:
        self.set_expanded(not self.body.isVisible())


def button_grid(buttons: list, ncol: int = 3) -> QWidget:
    """A small grid of buttons (the options of one menu section)."""
    w = QWidget()
    g = QGridLayout(w)
    g.setContentsMargins(6, 6, 6, 6)
    g.setHorizontalSpacing(4)
    g.setVerticalSpacing(4)
    for i, b in enumerate(buttons):
        g.addWidget(b, i // ncol, i % ncol)
    return w
