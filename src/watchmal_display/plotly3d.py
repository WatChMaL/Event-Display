"""Interactive 3D figure of one event for notebooks (plotly; needs the ``plotly`` extra).

Port of ``analysis/plotting_3d.py`` (A. Atta, WatChMaL fork PR #13). Changes from the original:

* one function; the prediction overlay (``plot_true_vs_predicted``, a 90 % copy) is the
  ``pred=`` argument;
* the tank is sized from the geometry (it was hard-coded to HK, 3240 x 3290 cm);
* PMT positions come through the event's geometry rows, so the tube_id base is handled by the
  reader (the original indexed ``position[hit_pmt]``, silently assuming 0-based ids);
* any reader's :class:`~watchmal_display.event.Event` works, not only ``LoadData``.

>>> from watchmal_display import Geometry, open_file
>>> from watchmal_display.plotly3d import plot_event_3d
>>> geom = Geometry.load("hyperk_20inch_pmts.npz")
>>> reader = open_file("events.h5", geom)
>>> fig = plot_event_3d(reader.load_event(2), geom, quantity="time")
>>> fig.show()
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from . import particles
from .event import Event
from .geometry import Geometry
from .overlay import overlay_from_meta


def plot_event_3d(event: Event, geometry: Geometry, quantity: str = "charge",
                  pred: Optional[dict] = None, show_tank: bool = True, show_unhit: bool = False,
                  colorscale: str = "plasma", marker_size: float = 2.0, title: str | None = None):
    """Hit PMTs coloured by ``quantity`` (charge | time | map:<name>), true vertex and
    directions, optionally ``pred = {"vertex": (3,), "direction": (3,)}`` in green.

    Returns a ``plotly.graph_objects.Figure`` (not shown).
    """
    import plotly.graph_objects as go

    rows = event.hit_rows()
    pos = geometry.positions[rows]
    if quantity == "charge":
        values, label = event.charge[rows], "charge [p.e.]"
    elif quantity == "time":
        values, label = event.time[rows], "time [ns]"
    elif quantity.startswith("map:"):
        m = event.maps[quantity[4:]]
        values, label = m.values[rows], m.label
    else:
        raise ValueError(f"unknown quantity {quantity!r}")

    fig = go.Figure()
    if show_unhit:
        unhit = np.setdiff1d(geometry.tube_ids, rows)
        u = geometry.positions[unhit]
        fig.add_trace(go.Scatter3d(x=u[:, 0], y=u[:, 1], z=u[:, 2], mode="markers", name="unhit",
                                   marker=dict(color="lightgrey", size=marker_size * 0.6, opacity=0.2)))
    fig.add_trace(go.Scatter3d(x=pos[:, 0], y=pos[:, 1], z=pos[:, 2], mode="markers", name="hits",
                               marker=dict(color=values, colorscale=colorscale, size=marker_size,
                                           colorbar=dict(title=label))))

    ov = overlay_from_meta(event.meta)
    if ov.vertex is not None:
        v = ov.vertex
        fig.add_trace(go.Scatter3d(x=[v[0]], y=[v[1]], z=[v[2]], mode="markers", name="true vertex",
                                   marker=dict(color="red", size=6)))
    for a in ov.arrows:
        e = a.end
        color = particles.color_hex(a.pdg, dark=False) if a.kind == "primary" else "black"
        fig.add_trace(go.Scatter3d(x=[a.start[0], e[0]], y=[a.start[1], e[1]], z=[a.start[2], e[2]],
                                   mode="lines", name=f"true {a.kind}",
                                   line=dict(color=color, width=5,
                                             dash="dash" if a.kind == "neutrino" else "solid")))
    if pred is not None:
        pv = np.asarray(pred["vertex"], float)
        fig.add_trace(go.Scatter3d(x=[pv[0]], y=[pv[1]], z=[pv[2]], mode="markers",
                                   name="predicted vertex", marker=dict(color="green", size=6)))
        if pred.get("direction") is not None:
            d = np.asarray(pred["direction"], float)
            e = pv + 400.0 * d / np.linalg.norm(d)
            fig.add_trace(go.Scatter3d(x=[pv[0], e[0]], y=[pv[1], e[1]], z=[pv[2], e[2]], mode="lines",
                                       name="predicted direction", line=dict(color="green", width=5)))
    if show_tank:
        theta, z = np.meshgrid(np.linspace(0, 2 * np.pi, 120),
                               np.linspace(geometry.z_min, geometry.z_max, 40))
        fig.add_surface(x=geometry.radius * np.cos(theta), y=geometry.radius * np.sin(theta), z=z,
                        surfacecolor=np.ones_like(z), colorscale=[[0, "lightgrey"], [1, "lightgrey"]],
                        showscale=False, opacity=0.2, name="tank", hoverinfo="skip")
    fig.update_layout(margin=dict(l=0, r=0, b=0, t=30 if title else 0), title=title,
                      scene=dict(aspectmode="data"),
                      legend=dict(x=0.01, y=0.98, xanchor="left", yanchor="top",
                                  bgcolor="rgba(255,255,255,0.6)"))   # clear of the colour bar
    return fig
