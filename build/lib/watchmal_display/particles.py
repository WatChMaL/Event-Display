"""One table of particle names, symbols, masses and drawing colours, keyed by PDG code.

Before the merge there were four (``PDG_SYMBOL`` in the SK display's theme, ``PDG_NAMES`` and
``PDG_SYMBOLS`` in the segmentation display, ``PDG_TO_WATCHMAL`` in ``load_h5_data``).
"""

from __future__ import annotations

import colorsys

import numpy as np

# pdg: (symbol, ascii name, mass MeV/c^2, RGBA 0-1 on a dark background)
_TABLE: dict[int, tuple[str, str, float, tuple]] = {
    11: ("e⁻", "e-", 0.511, (0.35, 1.00, 0.35, 0.90)),
    -11: ("e⁺", "e+", 0.511, (0.60, 1.00, 0.40, 0.90)),
    13: ("μ⁻", "mu-", 105.658, (1.00, 0.35, 0.35, 0.90)),
    -13: ("μ⁺", "mu+", 105.658, (1.00, 0.55, 0.35, 0.90)),
    22: ("γ", "gamma", 0.0, (1.00, 1.00, 0.30, 0.90)),
    111: ("π⁰", "pi0", 134.977, (0.65, 0.35, 1.00, 0.90)),
    211: ("π⁺", "pi+", 139.570, (0.35, 0.65, 1.00, 0.90)),
    -211: ("π⁻", "pi-", 139.570, (0.35, 0.85, 1.00, 0.90)),
    2212: ("p", "p", 938.272, (0.18, 0.83, 0.75, 0.90)),
    2112: ("n", "n", 939.565, (1.00, 0.70, 0.35, 0.90)),
    321: ("K⁺", "K+", 493.677, (0.90, 0.40, 0.90, 0.90)),
    -321: ("K⁻", "K-", 493.677, (0.70, 0.30, 0.90, 0.90)),
    12: ("νₑ", "nu_e", 0.0, (0.85, 0.85, 0.85, 0.80)),
    -12: ("ν̄ₑ", "anti-nu_e", 0.0, (0.85, 0.85, 0.85, 0.80)),
    14: ("νμ", "nu_mu", 0.0, (0.85, 0.85, 0.85, 0.80)),
    -14: ("ν̄μ", "anti-nu_mu", 0.0, (0.85, 0.85, 0.85, 0.80)),
}
_DEFAULT_COLOR = (0.85, 0.85, 0.85, 0.80)

# WatChMaL class labels <-> PDG (labels 0-3 of the WatChMaL flat files)
WATCHMAL_TO_PDG = {0: 22, 1: 11, 2: 13, 3: 111}
PDG_TO_WATCHMAL = {22: 0, 11: 1, -11: 1, 13: 2, -13: 2, 111: 3}

NEUT_MODES: dict[int, str] = {
    1: "CCQE", 2: "CC MEC", 11: "CC 1π⁺", 12: "CC 1π⁰", 13: "CC 1π⁻", 16: "CC coh-π",
    21: "CC multi-π", 22: "CC η", 23: "CC K", 26: "CC DIS", 31: "NC 1π⁰", 32: "NC 1π⁺",
    33: "NC 1π⁻", 34: "NC η", 36: "NC coh-π", 41: "NC multi-π", 46: "NC DIS",
    51: "NC el(p)", 52: "NC el(n)",
}


def symbol(pdg: int) -> str:
    """Unicode symbol (μ⁻), or ``PDG <code>`` for an unknown particle."""
    row = _TABLE.get(int(pdg))
    return row[0] if row else f"PDG {int(pdg)}"


def name(pdg: int) -> str:
    """ASCII name (mu-), or the code itself."""
    row = _TABLE.get(int(pdg))
    return row[1] if row else str(int(pdg))


def mass(pdg: int) -> float:
    """Rest mass in MeV/c^2, NaN when unknown."""
    row = _TABLE.get(int(pdg))
    return row[2] if row else float("nan")


def color(pdg: int, dark: bool = True) -> tuple:
    """RGBA (0-1). On a light background: same hue, darker and more saturated."""
    row = _TABLE.get(int(pdg))
    rgba = row[3] if row else _DEFAULT_COLOR
    if dark:
        return rgba
    r, g, b, a = rgba
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    r, g, b = colorsys.hls_to_rgb(h, min(l, 0.42), min(1.0, s * 1.1 + 0.1))
    return (r, g, b, max(a, 0.95))


def color_hex(pdg: int, dark: bool = True) -> str:
    r, g, b, _ = color(pdg, dark)
    return f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"


def to_pdg(labels) -> np.ndarray:
    """PDG codes from either WatChMaL labels 0-3 or PDG codes (files store one or the other).

    A file whose labels are all in {0, 1, 2, 3} is read as WatChMaL labels. Anything else must be
    a known PDG code; an unknown value raises instead of being mislabelled.
    """
    labels = np.asarray(labels).astype(int)
    if labels.size == 0:
        return labels
    if np.isin(labels, list(WATCHMAL_TO_PDG)).all():
        return np.vectorize(WATCHMAL_TO_PDG.get, otypes=[int])(labels)
    unknown = np.setdiff1d(np.unique(labels), list(_TABLE))
    if unknown.size:
        raise ValueError(f"labels are neither WatChMaL 0-3 nor known PDG codes: {unknown.tolist()}")
    return labels


def neut_mode_name(mode: int) -> str:
    m = abs(int(mode))
    return NEUT_MODES.get(m, f"mode {m}")
