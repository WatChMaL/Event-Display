# Running in `ml_image.sif` (M. Elbaz)

Verified on 2026-12-04, commit `b01a1b1`, on Fir (login node, Apptainer 1.4.5).

## The image

| | |
|---|---|
| cc | `/sps/t2k/melbaz/env/ml_image.sif` |
| Fir | `~/scratch/containers/ml_image.sif` (copy, same size: 11 209 711 616 B) |
| Python | 3.10.14 |
| present | numpy 1.26.4, h5py 3.15.1, matplotlib 3.10.7, plotly 6.3.1 |
| absent | pytest, PyQt6, pyqtgraph, PyOpenGL, uproot, awkward |

## What runs

| component | status |
|---|---|
| readers (hierarchical, flat, segmented + WCSim truth) | yes, no addition needed |
| `plotly3d`, `mpl` figures | yes, no addition needed |
| SKDETSIM ROOT reader | needs `uproot`, `awkward` (not tested) |
| Qt viewer | **no** |

The Qt viewer cannot start in this image, with or without a display: PyQt6 installs, but its
GUI module fails to load `libxkbcommon.so.0`, a system library absent from the image. Using
the viewer requires adding that library (and the usual Qt runtime libraries) to the image, or
running outside the container.

## Usage

```bash
module load apptainer/1.4.5          # Fir only; on cc apptainer is on the PATH
IMG=~/scratch/containers/ml_image.sif # cc: /sps/t2k/melbaz/env/ml_image.sif
cd Event-Display
apptainer exec --cleanenv --env PYTHONPATH=$PWD/src $IMG python my_script.py
```

`--cleanenv` is required on Fir: otherwise the host's CA-bundle path leaks into the container
and `pip` fails (`Could not find a suitable TLS CA certificate bundle`).

Minimal script, headless:

```python
from watchmal_display import Geometry, open_file
from watchmal_display.mpl import plot_event
geom = Geometry.load("HK_geo_dump.npz", mapping="HK_mapping.npz")
reader = open_file("seg_b0000.h5", geom, truth_path="wcsim_src_b0000.h5")
ev = reader.load_event(2)
for s in ev.sub_events:
    print(s.key, f"{s.charge.sum():.1f} p.e.")
fig, ax = plot_event(ev, geom, projection="cnn")
fig.savefig("event2_cnn.png")
```

Each reader prints what it resolved (tube_id base, layout, zenith axis) with a `[component]`
prefix; read these lines before trusting a figure.

## Tests

pytest is not in the image. Install it into a separate directory, outside the image:

```bash
apptainer exec --cleanenv $IMG python -m pip install --target $DEPS pytest
apptainer exec --cleanenv \
    --env PYTHONPATH=$PWD/src:$DEPS,WATCHMAL_DISPLAY_DATA=$DATA,WATCHMAL_DISPLAY_GEOM=$DATA/geom \
    $IMG python -m pytest -q -rs
```

If `pip` also pulls a newer numpy into `$DEPS` (pyqtgraph does), move it out of `$DEPS`:
otherwise it shadows the image's numpy 1.26 and the test no longer tests the image.

Result at `b01a1b1`: **88 passed, 14 skipped**. The skips are 6 Qt tests (`libxkbcommon.so.0`
missing, reason printed) and 8 real-data tests whose files were not copied to Fir. On event 2 of
`seg_b0000.h5`, the image reproduces the local (macOS, numpy 2.4) values exactly: whole event
25 614 p.e., dark noise 347 p.e.
