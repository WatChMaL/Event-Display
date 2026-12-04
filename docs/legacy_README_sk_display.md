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
- **Fixed charge scale** — the « Échelle charge » strip above *Event Info*: tick `fixe`
  (or press `F`) to draw every event from 0 to the same `max` p.e., in 2D, 3D and during
  the animation. The field starts from the displayed event's maximum and is editable;
  PMTs above it take the top colour and are counted (« PMT saturés »). Time mode is
  unaffected

**Overlays**
- **Vertex** — orange star marking the primary vertex projected onto the barrel surface, with a teal arrow showing the particle direction

**Animation**
- Press **Run event** (or `Space`) to animate PMT hits in time order
  - Frames advance through quantiles of the hit-time distribution
  - Hit PMTs light up progressively; unhit ones are greyed out
  - Controls are locked during playback; press **Stop** or `Space` to abort

**VaT CLS attention** (GhostHunter files carrying `vat_<task>_attn`, written by
`ghost_hunter/gh_scripts/vat_attention_display.py`)
- `Attn L1` … `Attn L4` (keys `1`–`4`): per PMT, the CLS → hit attention of transformer
  block *l*, averaged over the heads and expressed **relative to uniform** (1 = 1/n_hits;
  a PMT hit several times gets the sum of its tokens). Unhit PMTs are not tokens (hit-only
  model) and stay dark.
- `Net: p / dir / vtx` (key `A`): which network's attention is shown.
- `Log` switches to log10(ratio); the colour range is the event's 1st–99th percentile
  (linear: [0, p99]), values outside are clipped.
- The particle panel shows the VaT predictions next to the truth; a PMT click lists its
  attention ratio in the 4 layers for every network.
- Files: `mc_prods/fir_prod_v1_ring_evolution/{e-,mu-}_ring_evolution_100_vat.h5`
  (100 events each, one per 15 MeV/c bin of the test set, central vertex).

**Side-by-side panels** (`Multi`, key `M`)
- The centre is split into compact 2D panels of the same event: a short title, a horizontal
  colour bar on top, then the map. The content of each panel (Charge, Time,
  `Attn <net> · L<n>` for every network and layer in the file) is chosen in the menu section
  **Panels (Multi)**, with `+ panel` / `− panel` (1 to 6; one row up to 3, then two rows).
- One panel is **active** (title marked ▶, the last one at start; click a panel to make it
  active). The Display buttons `Charge`, `Time`, `Attn L1`–`L4` (keys C, T, 1–4) set the
  content of the active panel; `Net` (key A) switches every attention panel to the next
  network, keeping each panel's layer. The buttons always show the active panel's content.
- Zoom and pan are synchronised; Log, axes, fixed charge scale, theme, vertex overlay and the
  clicked PMT apply to every panel. The animation stays in the single view.

**Right-hand menu** (hide / show with `Menu` in the top bar or `H`)
- Every option is there, in collapsible sections (−/+ in each header): **Display** (Charge,
  Time, Log, Attn L1–L4, Net, Axes, Unhit, Cmap), **Tools** (Run event, Vertex, 3D view, Multi, PMT
  source, Q hist, T hist, Q log-y, theme), **Panels (Multi)**, **Échelle charge**, then
  Event Info, Topology, Primaries and the clicked PMT.
- `Axes` (key `X`) shows / hides the z and unwrapped φ·R axes.
- `Cmap` (key `G`) cycles the colour map: viridis, plasma, inferno, magma, cividis, turbo,
  fire (CET-L3); 2D, 3D and every Multi panel. The fiTQun Δ μ−e map keeps its diverging map.
- `Unhit` (key `U`) shows / hides the PMTs without a hit (2D, 3D and every Multi panel; they
  stay clickable). No effect on the fiTQun maps, which colour every PMT fiTQun considers.

**fiTQun per-PMT maps** (files carrying `fq_*`, written by `../fq_pmtdump/attach_fqpd.py` from a
patched fiTQun 1R fit — no in-gate fit, no total-charge term — so that Σ over PMTs = the fit's −ln L)
- Drawn on **every PMT fiTQun considers, hit or not** (no hit mask); PMTs fiTQun ignores
  (missing, bad channel, hit in the µs before the window) stay grey.
- `fq μ pred` (key `5`): predicted charge, true-particle hypothesis.
- `fq −lnL` (`6`): −ln L of the PMT (charge or no-hit term + time term), true-particle hypothesis.
- `fq Δ μ−e` (`7`): −ln L(μ) − (−ln L(e)), diverging scale, > 0 favours e; its sum is the e/μ PID.
- `fq Fisher` (`8`): (∂ℓ_i/∂θ)² at the best fit for the `Net` parameter (p; dir = θ and φ·sin θ;
  vtx = x, y, z), divided by its mean over the PMTs. Central differences of the dumped ℓ_i.
- Log: log10 for μ and Fisher, sign·log10(1+|v|) for the −ln L maps. In Multi, the same maps
  (−ln L e and μ, Fisher p / dir / vtx) are panel contents; `Net` switches the Fisher panels too.
- Clicking a PMT lists its fiTQun values; the particle box shows the dumped fiTQun fit.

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
| `F` | Toggle fixed charge scale |
| `V` | Toggle vertex overlay |
| `Space` | Start / stop animation |
| `Esc` | Clear PMT selection |
| `5` … `8` | fiTQun maps: μ pred, −ln L, Δ μ−e, Fisher |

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
