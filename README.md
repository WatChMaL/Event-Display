# SK Event Display

Interactive 2D/3D event display for **SKDETSIM ROOT** output and **GhostHunter HDF5**
files. PMTs are shown on an unfolded cylinder (barrel + top/bottom caps).

## Quick start

```bash
conda run -n visu python -m event_display PATH/TO/FILE [options]
```

The input format is auto-detected from the extension (`.root` → SKDETSIM,
`.h5`/`.hdf5` → GhostHunter); override with `--format`.

**Options**

| Flag | Default | Description |
|------|---------|-------------|
| `--format {auto,skdetsim,ghosthunter}` | `auto` | Input format (auto-detect from extension) |
| `--tree TREE` | `data` | TTree name inside the ROOT file (SKDETSIM only) |
| `--pmt-source {skam,sktqz}` | `skam` | PMT hit branch set to use (SKDETSIM only) |
| `--pmt-geo PATH` | per-format | Path to the PMT geometry file |
| `--event N` | `0` | First event to display |

The default geometry depends on the format: `../geom/pmt_geom.npz` for SKDETSIM,
`../../geom/sk_pmt_geom_dump_from_neut.npz` for GhostHunter.

**Examples**

```bash
# SKDETSIM ROOT
conda run -n visu python -m event_display \
  dat2root/custom_fcred/fcred_2500_neut5.6.4_QE_buffer_and_skam.root \
  --pmt-source skam

# GhostHunter HDF5 (format + geometry auto-selected)
conda run -n visu python -m event_display path/to/ghosthunter_events.h5
```

## Features

**Navigation**
- Prev / Next buttons or `←` / `→` arrow keys (also `P` / `N`)
- Jump to any event with the spin-box and Go button

**Display modes**
- **Charge** — PMT colour encodes collected charge (p.e.), viridis scale
- **Time** — PMT colour encodes first-hit time (ns), hit PMTs only
- **Log scale** — toggleable log₁ + scale for charge or time

**Overlays**
- **Vertex** — orange star marking the primary vertex projected onto the barrel surface, with a teal arrow showing the particle direction

**Animation**
- Press **Run event** (or `Space`) to animate PMT hits in time order
  - Frames advance through quantiles of the hit-time distribution
  - Hit PMTs light up progressively; unhit ones are greyed out
  - Controls are locked during playback; press **Stop** or `Space` to abort

**Histograms** (charge / time distributions of the current event)
- `Q hist` / `T hist` toggle the charge (p.e.) and time (ns) histograms of the hit
  PMTs, drawn SK-style as unfilled step outlines
- They live in a **detachable bottom dock** (hidden by default): drag it out to a
  floating window, or back into place
- `Q log-y` switches the **charge** histogram to a log y-axis (time stays linear)
- Updates automatically as you navigate events

**PMT inspection**
- Click any hit PMT to show its tube ID, charge, time, and 3D position in the right panel
- Click on the background (or press `Esc`) to dismiss

**Info panel** (right side)
- Event stats: hit PMTs, digitised hits, energy, dwall, towall, trigger time
- Particle info: PDG species, vertex, direction, stop position

**Theme**
- Toggle between dark and light mode with the `☀ Light mode` button

## Keyboard shortcuts

| Key | Action |
|-----|--------|
| `←` / `→` | Previous / next event |
| `P` / `N` | Previous / next event |
| `C` | Charge mode |
| `T` | Time mode |
| `L` | Toggle log scale |
| `V` | Toggle vertex overlay |
| `Space` | Start / stop animation |
| `Esc` | Clear PMT selection |

## PMT geometry file

The geometry (`pmt_geom.npz`) must contain three arrays:

| Key | Shape | Description |
|-----|-------|-------------|
| `tube_id` | (N,) int | 1-based tube IDs |
| `position` | (N, 3) float | x, y, z in cm |
| `direction` | (N, 3) float | inward-pointing unit vectors |

The cylinder radius and height are inferred automatically from the PMT positions.

## ROOT file requirements

The TTree must contain the following branches for the selected `--pmt-source`:

**skam** (default): `tube_ids`, `pmt_charge`, `pmt_time`  
**sktqz**: `sktqz_pmt_id`, `sktqz_pmt_charge`, `sktqz_pmt_time`

Scalar branches loaded when present: `vertex_x/y/z`, `particle_dir_x/y/z`,
`particle_start_x/y/z`, `particle_stop_x/y/z`, `energy`, `particle_pdg`,
`event_type`, `n_digi_hits`, `trigger_time`, `dwall`, `towall`, `nhits`.

## GhostHunter HDF5 requirements

One HDF5 group per event (`event_0`, `event_1`, …); events are indexed by the
integer suffix, so lexical listing order (`event_0, event_1, event_10, …`) does
not matter. Each group holds:

- **Per-hit arrays** (length `n_digi_hits`): `tube_ids`, `pmt_charge`, `pmt_time`.
  `tube_ids` index into the geometry NPZ (same 1-based ID space as SKDETSIM).
- **Per-event scalars** read when present: `energy`, `dwall`, `towall`,
  `event_type`, `n_digi_hits`, `trigger_time`, `vertex_{x,y,z}`,
  `particle_dir_{x,y,z}`, `particle_start_{x,y,z}`, `particle_stop_{x,y,z}`.

Missing scalars (e.g. `dwall`/`towall`) degrade gracefully — the corresponding
info-panel rows are simply hidden. The `ghosthunter_hierarchical_v1` schema is
also supported: per-event truth is taken from the first primary
(`primary_vertex_*`, `primary_direction_*`, `primary_pdg`,
`primary_initial_energy`, `t0`).

Reuses the same display, info panel, animation and 2D/3D views as the ROOT path —
only the reader differs (`reader_hdf5.py`).
