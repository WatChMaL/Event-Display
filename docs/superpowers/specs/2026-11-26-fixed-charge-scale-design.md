# Échelle de charge fixée — note de conception (petit changement)

**Approuvée le 2026-11-26 (option A).**

## Intention

Comparer des évènements entre eux : aujourd'hui la couleur va du min au max de chaque
évènement, une même couleur ne désigne donc pas la même charge d'un évènement à l'autre.

## Non-buts

Mode temps et histogrammes inchangés. Pas d'option en ligne de commande, pas de réglage du
minimum, pas de persistance entre deux lancements.

## Approches

- **A (retenue)** : case « fixe » et champ « max » éditable, rempli avec le max de l'évènement
  affiché. Simple et reproductible ; la valeur reste à choisir.
- **B** : max calculé sur tout le fichier. Automatique, mais dominé par quelques PMT (73 p.e.
  contre un p99 de 18 p.e. sur les 20 e⁻ de référence) et lent sur un gros fichier.

## Comportement

- Bandeau statique « Échelle charge » au-dessus d'« Event Info » (hors du splitter).
- Décochée au lancement : rien ne change. Raccourci `F`.
- Décochée, le champ est grisé et affiche le max de l'évènement courant (arrondi au dixième
  supérieur). Cocher garde cette valeur, modifiable ensuite.
- Cochée : échelle de 0 au max, constante d'un évènement à l'autre, en 2D, en 3D et pendant
  l'animation. En log, mêmes bornes en `log(1+q)`.
- Les PMT au-dessus du max prennent la couleur la plus haute ; le bandeau les compte
  (« — » si non fixée ou en mode temps).
