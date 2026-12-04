# WatChMaL Event Display

Event displays for water-Cherenkov detectors (Super-K, Hyper-K FD, WCTE)

| Event display type | for | entry point |
|---|---|---|
| Qt viewer: 2D unrolled / CNN-image projection, 3D, free multi-panel | browsing files | `watchmal-display FILE -g GEOM.npz` |
| multi-ring panels: whole event, true particles, reco rings | segmentation studies | same viewer, opens on segmented files |
| interactive 3D figure, truth + prediction overlay | notebooks | `watchmal_display.plotly3d.plot_event_3d` |
| static 2D / 3D figures | papers, talks | `watchmal_display.mpl.plot_event_2d/3d`, `plot_event` |

## Screenshots

HK FD (19,746 PMTs). Single ring: event 26 of a WatChMaL flat file, a μ⁻ with E_tot = 887 MeV.
Multi ring: event 0 of a segmented batch with its WCSim truth.

**Single ring, 2D: the CNN input image** (`--mapping`), one pixel per PMT

![single ring, 2D CNN projection](docs/images/single_ring_2d_cnn.png)

**Single ring, 3D** (`W`), unhit PMTs hidden (`U`), true vertex and direction overlaid (`V`)

![single ring, 3D view](docs/images/single_ring_3d.png)

**Single ring, free panels** (`M`): one quantity per panel, here charge and hit time on the
unrolled cylinder

![single ring, charge and time panels](docs/images/single_ring_panels.png)

**Single ring, plotly 3D for notebooks** (`plotly3d.plot_event_3d`, A. Atta): an interactive
HTML figure; a prediction can be overlaid with `pred={"vertex": ..., "direction": ...}`

![single ring, plotly 3D figure](docs/images/single_ring_plotly3d.png)

**Multi ring, all panels** (`R`, view `1`): whole WCSim event, then each true particle above
the reco ring matched to it, on one colour scale (log(1 + q))

![multi ring, all panels](docs/images/multi_ring_all_panels.png)

## Install

From the repository root, in the environment you will run it from (the `watchmal-display`
command and `python -m watchmal_display` exist only after this step):

```bash
pip install -e ".[gui]"          # viewer (PyQt6, pyqtgraph, PyOpenGL)
pip install -e ".[all]"          # + plotly, matplotlib, uproot (SKDETSIM ROOT), pytest
pip install -e . --no-deps       # for an env that already has the dependencies
```

Without installing, `PYTHONPATH=src python -m watchmal_display ...` works from the root too.
In a container, see [docs/run_in_ml_image.md](docs/run_in_ml_image.md) (`ml_image.sif`:
readers and figures run, the Qt viewer does not).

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
| `hierarchical` | `event_<i>/{tube_ids, pmt_charge, pmt_time, ...}`|
| `flat` | WatChMaL `hit_pmt` / `event_hits_index` + per-event `labels`, `energies`, `positions`, `angles` |
| `segmented` | `event_<i>/ring_<k>/{tube_ids, ...}`, `layout="event/ring"` (multi-ring segmentation) |
| `skdetsim` | SKDETSIM ROOT tree (`root` extra) |

Keys: `←/→` or `P/N` event · `C/T` charge/time · `L` log · `F` fixed charge scale · `V` vertex
and directions · `W` 3D · `M` free panels · `R` rings · `1-4` rings view (all / true / reco /
custom) · `Z` reset zoom · `I` projection · `X` axes · `U` unhit PMTs · `G` colour map · `D` theme · `H` menu ·
`Space` animate hit times · `Esc` clear the PMT selection. Click a PMT for its values; double-click
a ring panel to show it alone.

## What the readers guarantee

* **The tube_id base is never assumed.** SK files are **0-based**, HK and WCTE **1-based**,
  every geometry NPZ 1-based. Order: `--tube-id-base`, the `tube_id_base` attribute, (careful : 
  the WatChMaL flat `hit_pmt` is 0-based) checked against the data, a scan of the data — and an error when none decides.
  /!\ Caution :  A wrong base will probably be a silent error
* **The `angles` zenith axis is resolved** (flat files only): `--zenith-axis`, the
  `angles_zenith_axis` attribute, the axis measured against `particle_dir_*`, then z, printed
  as an assumption.
* **Multi-hit PMTs**: the earliest hit is drawn (its time and its charge); rings and true
  particles sum their charge per PMT.
* **True particles** of a segmented event come from the WCSim file it was made from
  (`--truth`), each digitized hit shared between primaries by photon count — WCSim's own
  per-hit label is the first photon's only.

(Note : everything a reader resolves is printed with a `[component]` prefix in the log)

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

## Tests

```bash
QT_QPA_PLATFORM=offscreen python -m pytest                       # synthetic files only
WATCHMAL_DISPLAY_DATA=/path/to/mc_prods WATCHMAL_DISPLAY_GEOM=/path/to/geom \
    QT_QPA_PLATFORM=offscreen python -m pytest -m realdata       # production files, opt-in
```

## Provenance

This package merges four displays:

* **A. Atta** — `analysis/load_h5_data.py` + `plotting_3d.py` (WatChMaL fork PR #13): the flat
  reader and the plotly figure. (Fixed on the way: 0-based ids assumed, hard-coded HK tank,
  `.squeeze()` on one-event files, eager loading, hard-coded zenith axis.)
* **N. Prouse** — `analysis/event_display/event_display.py` (WatChMaL master): the matplotlib
  figures. Fixed: a shared `LogNorm()` default argument (every figure reused the first one's
  range) and an in-place write of NaN into the caller's array.
* **Multi-ring segmentation display** — `analysis/seg_display.py` + `load_seg_h5_data.py`
  (WatChMaL fork PR #15): the ring panels and the WCSim photon split, made lazy and stateless.
* **SK event display** (E. Le Blévec, private repo): the Qt viewer, tube_id
  base resolution, SKDETSIM reader.


  ## Debug
  If you need the access to  small samples of a specific type of display you can contact Erwan at leblevec@llr.in2p3.fr
