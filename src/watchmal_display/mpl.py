"""Static matplotlib figures (papers, talks; needs the ``mpl`` extra).

``plot_event_2d`` / ``plot_event_3d`` are N. Prouse's functions from WatChMaL
``analysis/event_display/event_display.py`` (array API kept), with two bugs fixed:

* ``color_norm=colors.LogNorm()`` was a default argument, evaluated once: matplotlib autoscales
  that shared instance on the first call, so every later figure reused the first one's range.
  The default is now ``None`` → a fresh ``LogNorm()`` per call.
* ``pmt_data[pmt_data == 0] = np.nan`` wrote into the caller's array; the data is copied.

:func:`plot_event` draws an :class:`~watchmal_display.event.Event` with either.
"""

from __future__ import annotations

import copy
from contextlib import nullcontext

import numpy as np


def _prepared(pmt_data, show_zero):
    data = np.array(pmt_data, dtype=float, copy=True)
    if not show_zero:
        data[data == 0] = np.nan
    return data


def plot_event_2d(pmt_data, data_coordinates, pmt_coordinates, fig_width=None, title=None, style=None,
                  color_label=None, color_map=None, color_norm=None, show_zero=False, pmt_radius=0.48):
    """2D event display: ``pmt_data`` at ``data_coordinates`` (N, 2), a circle at every
    ``pmt_coordinates``. Returns (fig, ax)."""
    import matplotlib
    import matplotlib.colors as colors
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Circle

    data = _prepared(pmt_data, show_zero)
    color_map = copy.copy(plt.get_cmap(color_map or "plasma"))
    color_norm = colors.LogNorm() if color_norm is None else color_norm
    dark = style == "dark_background"
    edge_color = "0.35" if dark else "0.85"
    color_map.set_bad(color="black" if dark else "white")
    pmt_coordinates = np.asarray(pmt_coordinates)
    ranges = np.ptp(pmt_coordinates, axis=0)
    fig_width = fig_width or matplotlib.rcParams["figure.figsize"][0]
    scale = fig_width / 20
    circles = [Circle((x, y), radius=pmt_radius) for x, y in pmt_coordinates]
    with plt.style.context(style) if style else nullcontext():
        fig, ax = plt.subplots(figsize=(20 * scale, 16 * scale * ranges[1] / ranges[0]))
        ax.set_aspect(1)
        ax.add_collection(PatchCollection(circles, facecolor="none", linewidths=scale, edgecolors=edge_color))
        pts = ax.scatter(data_coordinates[:, 0], data_coordinates[:, 1], c=data.ravel(),
                         s=7 * scale * scale, cmap=color_map, norm=color_norm)
        pad = pmt_radius + 1                      # whole edge circles, not cut at their centres
        lo, hi = pmt_coordinates.min(axis=0) - pad, pmt_coordinates.max(axis=0) + pad
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.xaxis.set_visible(False)
        ax.yaxis.set_visible(False)
        fig.colorbar(pts, ax=ax, pad=0, label=color_label)
    if title is not None:
        ax.set_title(title)
    return fig, ax


def plot_event_3d(pmt_data, data_coordinates, unhit_pmt_coordinates=None, fig_size=None, zoom=1.4,
                  title=None, style=None, color_label=None, color_map=None, color_norm=None,
                  show_zero=False, vertical_axis="z", view_azimuth=-90, view_elevation=30):
    """3D event display: ``pmt_data`` at ``data_coordinates`` (N, 3). Returns (fig, ax).

    ``vertical_axis`` defaults to ``"z"``, the tank axis of the geometry NPZs (it was ``"y"``
    upstream, the WatChMaL dataset convention); the default azimuth is -90 (documented -120
    upstream, but the code used -90).
    """
    import matplotlib.colors as colors
    import matplotlib.pyplot as plt

    data = _prepared(pmt_data, show_zero)
    color_map = copy.copy(plt.get_cmap(color_map or "plasma"))
    color_norm = colors.LogNorm() if color_norm is None else color_norm
    unhit_color = "0.7" if style == "dark_background" else "0.6"
    color_map.set_bad(color=unhit_color)
    with plt.style.context(style) if style else nullcontext():
        fig, ax = plt.subplots(figsize=fig_size, subplot_kw={"projection": "3d"})
        ax.view_init(elev=view_elevation, azim=view_azimuth, vertical_axis=vertical_axis)
        scale = np.min(fig.get_size_inches() / [15, 12])
        size = 7 * zoom * zoom * scale * scale
        lo, hi = data_coordinates.min(axis=0), data_coordinates.max(axis=0)
        if unhit_pmt_coordinates is not None:
            ax.scatter3D(*unhit_pmt_coordinates.T, c=unhit_color, marker="o", s=size, alpha=0.1)
            lo = np.minimum(lo, unhit_pmt_coordinates.min(axis=0))
            hi = np.maximum(hi, unhit_pmt_coordinates.max(axis=0))
        hits = ax.scatter(*data_coordinates.T, c=data, marker="o", s=size, alpha=0.8, cmap=color_map,
                          norm=color_norm)
        lo, hi = lo / zoom, hi / zoom
        ax.set_xlim3d(lo[0], hi[0])
        ax.set_ylim3d(lo[1], hi[1])
        ax.set_zlim3d(lo[2], hi[2])
        fig.colorbar(hits, ax=ax, pad=0, label=color_label)
        ax.set_axis_off()
        fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    if title is not None:
        ax.set_title(title)
    return fig, ax


def plot_event(event, geometry, quantity: str = "charge", projection: str = "unrolled", **kwargs):
    """Static figure of an Event: ``projection`` = unrolled | cnn | 3d. Unhit PMTs are drawn as
    empty circles (2D) or faint points (3D). Extra kwargs go to the function used."""
    tube_ids = geometry.tube_ids
    if quantity == "charge":
        values, label = event.charge[tube_ids], "charge [p.e.]"
    elif quantity == "time":
        values = np.where(event.charge[tube_ids] > 0, event.time[tube_ids], 0.0)
        label = "time [ns]"
        kwargs.setdefault("color_norm", __import__("matplotlib.colors").colors.Normalize())
    else:
        m = event.maps[quantity[4:]]
        values, label = np.nan_to_num(m.values[tube_ids]), m.label
    kwargs.setdefault("color_label", label)
    if projection == "3d":
        hit = values != 0
        return plot_event_3d(values[hit], geometry.positions[tube_ids][hit],
                             unhit_pmt_coordinates=geometry.positions[tube_ids][~hit], **kwargs)
    xy = geometry.positions_2d(projection)[tube_ids]
    if projection == "unrolled":
        # positions in cm: circles sized from the sensor radius
        kwargs.setdefault("pmt_radius", geometry.sensor_radius)
    return plot_event_2d(values, xy, xy, **kwargs)
