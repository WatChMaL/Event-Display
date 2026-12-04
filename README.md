# WatChMaL Event Display

Event displays for water-Cherenkov detectors (Super-K, Hyper-K FD, WCTE), in one package:

| what | for | entry point |
|---|---|---|
| Qt viewer: 2D unrolled / CNN-image projection, 3D, free multi-panel | browsing files | `watchmal-display FILE -g GEOM.npz` |
| multi-ring panels: whole event, true particles, reco rings | segmentation studies | same viewer, opens on segmented files |
| interactive 3D figure, truth + prediction overlay | notebooks | `watchmal_display.plotly3d.plot_event_3d` |
| static 2D / 3D figures | papers, talks | `watchmal_display.mpl.plot_event_2d/3d`, `plot_event` |

## Install

From the repository root, in the environment you will run it from (the `watchmal-display`
command and `python -m watchmal_display` exist only after this step):

```bash
pip install -e ".[gui]"          # viewer (PyQt6, pyqtgraph, PyOpenGL)
pip install -e ".[all]"          # + plotly, matplotlib, uproot (SKDETSIM ROOT), pytest
pip install -e . --no-deps       # an env that already has the dependencies (e.g. conda `visu`)
```

Without installing, `PYTHONPATH=src python -m watchmal_display ...` works from the root too.
In a container, see [docs/run_in_ml_image.md](docs/run_in_ml_image.md) (`ml_image.sif`:
readers and figures run, the Qt viewer does not).

The core (`numpy`, `h5py`) has no GUI dependency: readers and figures work headless.

## Viewer

File names below are placeholders: give your own event file, geometry NPZ and, for the CNN
projection, the mapping NPZ of the same detector.

```bash
watchmal-display events.h5 -g hyperk_20inch_pmts.npz
watchmal-display seg_b0000.h5 -g HK_geo_dump.npz --mapping HK_mapping.npz --truth wcsim_src_b0000.h5
watchmal-display flat.h5 -g geom.npz --idxs splits.npz --idxs-set test_idxs
python -m watchmal_display --help
```

Formats are detected from the file (`--format` to force one):

| format | layout |
|---|---|
| `hierarchical` | `event_<i>/{tube_ids, pmt_charge, pmt_time, ...}` (GhostHunter, SK `.hy` conversions) |
| `flat` | WatChMaL `hit_pmt` / `event_hits_index` + per-event `labels`, `energies`, `positions`, `angles` |
| `segmented` | `event_<i>/ring_<k>/{tube_ids, ...}`, `layout="event/ring"` (multi-ring segmentation) |
| `skdetsim` | SKDETSIM ROOT tree (`root` extra) |

Keys: `←/→` or `P/N` event · `C/T` charge/time · `L` log · `F` fixed charge scale · `V` vertex
and directions · `W` 3D · `M` free panels · `R` rings · `1-4` rings view (all / true / reco /
custom) · `Z` reset zoom · `I` projection · `X` axes · `U` unhit PMTs · `G` colour map · `D` theme · `H` menu ·
`Space` animate hit times · `Esc` clear the PMT selection. Click a PMT for its values; double-click
a ring panel to show it alone.

## What the readers guarantee

* **The tube_id base is resolved, never assumed.** SK files are 0-based, HK and WCTE 1-based,
  every geometry NPZ 1-based. Order: `--tube-id-base`, the `tube_id_base` attribute, the legacy
  `format="watchmal_flat"` attribute, the format's own convention (WatChMaL flat `hit_pmt` is
  0-based) checked against the data, a scan of the data — and an error when none decides.
  A wrong base is silent otherwise: every hit drawn one PMT off.
* **The `angles` zenith axis is resolved** (flat files): `--zenith-axis`, the
  `angles_zenith_axis` attribute, the axis measured against `particle_dir_*`, then z, printed
  as an assumption. HKFD Dec2025 files measure the zenith about y.
* **Multi-hit PMTs**: the earliest hit is drawn (its time and its charge); rings and true
  particles sum their charge per PMT.
* **True particles** of a segmented event come from the WCSim file it was made from
  (`--truth`), each digitized hit shared between primaries by photon count — WCSim's own
  per-hit label is the first photon's only (14 % of hits mix primaries, 42 % of the charge).
  A truth file not holding ≥ 99 % of the ring hits is refused for that event, loudly.

Everything a reader resolves is printed with a `[component]` prefix.

## Python API

```python
from watchmal_display import Geometry, open_file
geom = Geometry.load("hyperk_20inch_pmts.npz")          # mapping="...npz" adds the CNN projection
reader = open_file("events.h5", geom)                    # any format
ev = reader.load_event(3)                                # Event: dense per-PMT charge / time + meta
ev.charge[ev.hit_rows()]                                 # rows = 1-based geometry tube_ids

from watchmal_display.plotly3d import plot_event_3d
plot_event_3d(ev, geom, quantity="time", pred={"vertex": v, "direction": d}).show()

from watchmal_display.mpl import plot_event
fig, ax = plot_event(ev, geom, projection="unrolled")   # or "cnn", "3d"
```

### Extension hook: per-PMT maps

Analyses outside the core (fit predictions, network attention…) add per-PMT quantities through
*map providers*: a callable `provider(event_group, ctx) -> {name: PmtMap}` registered under the
entry-point group `watchmal_display.map_providers`. The viewer lists every map next to charge
and time. The core registers none; the fiTQun-Fisher and VaT-attention maps live on the
`advanced` branch.

## Tests

```bash
QT_QPA_PLATFORM=offscreen python -m pytest                       # synthetic files only
WATCHMAL_DISPLAY_DATA=/path/to/mc_prods WATCHMAL_DISPLAY_GEOM=/path/to/geom \
    QT_QPA_PLATFORM=offscreen python -m pytest -m realdata       # production files, opt-in
```

## Provenance

This package merges four displays:

* **A. Atta** — `analysis/load_h5_data.py` + `plotting_3d.py` (WatChMaL fork PR #13): the flat
  reader and the plotly figure. Fixed on the way: 0-based ids assumed, hard-coded HK tank,
  `.squeeze()` on one-event files, eager loading, hard-coded zenith axis.
* **N. Prouse** — `analysis/event_display/event_display.py` (WatChMaL master): the matplotlib
  figures. Fixed: a shared `LogNorm()` default argument (every figure reused the first one's
  range) and an in-place write of NaN into the caller's array.
* **Multi-ring segmentation display** — `analysis/seg_display.py` + `load_seg_h5_data.py`
  (WatChMaL fork PR #15): the ring panels and the WCSim photon split, made lazy and stateless.
* **SK event display** (E. Le Blévec, `thesis-RSA-code/EventDisplay`): the Qt viewer, tube_id
  base resolution, SKDETSIM reader. Its fiTQun / VaT views are on the `advanced` branch.
  Its previous README is kept in `docs/legacy_README_sk_display.md`.
