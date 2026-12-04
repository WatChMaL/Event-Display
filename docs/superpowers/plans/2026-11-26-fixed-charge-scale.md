# Échelle de charge fixée — plan d'implémentation

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans. Exécution en session (pas de sous-agent).

**Goal:** une échelle de charge 0–max constante entre évènements, pilotée par un bandeau au-dessus d'« Event Info ».

**Architecture:** la logique d'échelle est un module pur `scale.py` ; les vues 2D et 3D reçoivent `set_charge_max` ; `ScalePanel` porte les contrôles ; `MainWindow` relie.

**Tech Stack:** PyQt6, pyqtgraph, numpy, pytest (env conda `visu`).

**Spec:** `docs/superpowers/specs/2026-11-26-fixed-charge-scale-design.md`

## Global Constraints

- Décochée au lancement ; raccourci `F` ; libellés : « Échelle charge », « fixe », « max », « p.e. », « PMT saturés », « — ».
- Mode temps et histogrammes inchangés.
- Branche `fixed-charge-scale` ; ni push, ni commit sans accord.
- Tests : depuis `sk4_fq_mc_data`, `QT_QPA_PLATFORM=offscreen conda run -n visu python -m pytest event_display/tests -q`.
- Échec préexistant avant tout changement : `test_real_files_resolve_to_the_right_base_with_no_hit_lost[...sk_pgun_ccan_e-...]`.

## Review Focus

- Évènement sans aucun PMT touché : pas d'erreur, bornes finies.
- Passage en mode temps avec l'échelle fixée : temps en auto, compteur « — ».
- Bascule log avec l'échelle fixée : bornes `log1p(0)`–`log1p(max)`.
- Saisie dans le champ puis ← / → : le champ rend le focus, les flèches changent d'évènement.
- Décocher puis changer d'évènement : le champ suit de nouveau le max courant.

---

### Task 1: logique d'échelle

**Files:** Create `scale.py` ; Test `tests/test_charge_scale.py`

**Interfaces — Produces:**
- `color_limits(values: np.ndarray, fixed_max: float | None, log: bool) -> tuple[float, float]` (bornes en espace affiché, `hi > lo`)
- `n_saturated(values: np.ndarray, fixed_max: float) -> int` (strictement au-dessus)
- `suggested_max(values: np.ndarray) -> float` (max arrondi au dixième supérieur, au moins 0.1)

- [ ] Tests : fixé → `(0, 10)` quel que soit le contenu, y compris vide ; log → `(0, log1p(10))` ; auto → (min, max) du contenu, `(0, 1)` si vide, `hi > lo` si valeurs égales ; `n_saturated([1,10,10.5], 10) == 1` ; `suggested_max([12.84]) == 12.9`, `suggested_max([73.3]) == 73.3` (float32 inclus), `suggested_max([]) == 0.1`.
- [ ] Les voir échouer, implémenter, les voir passer.

### Task 2: vues 2D et 3D

**Files:** Modify `display.py`, `display_3d.py` ; Test `tests/test_charge_scale.py`

**Interfaces — Consumes:** Task 1. **Produces:** `set_charge_max(vmax: float | None) -> None` sur `EventDisplayWidget` et `EventDisplay3DWidget` (effet au rendu suivant ; ignoré en mode temps).

- [ ] Tests (géométrie SK réelle, skip si absente) : avec max 10, un PMT à 5 p.e. a la même couleur dans deux évènements de max différents, égale à `viridis(0.5)` ; 50 p.e. → `viridis(1.0)` ; barre de couleur 2D à `(0, 10)` ; même chose pour la 3D et pour `set_event_at_time` ; en mode temps les couleurs sont identiques avec et sans max fixé.
- [ ] Échec, implémentation (un seul point de calcul des bornes par vue, `color_limits` + clip 0–1), succès.

### Task 3: bandeau et câblage

**Files:** Create `scale_panel.py` ; Modify `main_window.py`, `README.md` ; Test `tests/test_charge_scale.py`

**Interfaces — Produces:** `ScalePanel(QWidget)` avec signal `changed`, attributs `checkbox`, `spin`, `count_label`, méthodes `fixed_max() -> float | None`, `set_event_max(float)`, `set_saturated(int | None)`.

- [ ] Tests (fenêtre avec lecteur factice) : au lancement décoché, champ grisé = max de l'évènement 0 ; cocher puis évènement 1 → champ et barre inchangés ; compteur = nombre de PMT > max, « — » en mode temps ou décoché ; décocher → champ = max courant ; `F` bascule ; après Entrée le champ n'a plus le focus ; bandeau placé au-dessus de l'`InfoPanel`.
- [ ] Échec, implémentation (`QDoubleSpinBox` 0.1–1e6, 1 décimale, `keyboardTracking` False, `ClickFocus`, `clearFocus` sur `editingFinished` ; colonne droite = `ScalePanel` + `InfoPanel` dans le splitter ; un changement arrête l'animation puis redessine), succès.
- [ ] README : section « Display modes » + ligne `F` des raccourcis ; docstring de `main_window.py`.
- [ ] Suite complète + rendu hors écran de deux des 20 e⁻ à la même échelle.
