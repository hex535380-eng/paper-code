# SAScore implementation and interpretation

## Implementation used in this project

` sascorer.py ` is the RDKit Contrib implementation of the Ertl–Schuffenhauer
synthetic accessibility score (SA score), originally described in:

P. Ertl and A. Schuffenhauer, “Estimation of synthetic accessibility score of
drug-like molecules based on molecular complexity and fragment contributions”,
*Journal of Cheminformatics* **1**, 8 (2009).

The implementation uses the bundled `fpscores.pkl.gz` fragment contribution
table and a radius-2 sparse Morgan count fingerprint. Fragment contributions
are averaged with their occurrence counts. The score then includes molecular
complexity terms for atom count, stereocentres, spiro atoms, bridgehead atoms,
and macrocycles, plus a fingerprint-density correction. The raw score is
transformed to the conventional 1–10 scale and smoothed near the high end.

This is the established RDKit Contrib implementation, not a literal
reimplementation of every equation in the 2009 paper: the RDKit implementation
documents a modified macrocycle penalty (a fixed `log10(2)` penalty whenever
one or more macrocycles are present) and adds the fingerprint-density
correction. These choices are present in the upstream RDKit Contrib source.

## Direction and meaning

- Lower score (closer to 1): estimated easier to synthesize.
- Higher score (closer to 10): estimated more difficult to synthesize.

The score is a heuristic descriptor, not a synthesis planner, route-cost model,
yield predictor, or experimental feasibility assessment.

## Important limitation for energetic molecules

The fragment contribution table and calibration originate from general
drug-like/previously synthesized molecular structures. Energetic molecules can
contain uncommon nitro, nitramine, nitrate-ester, azoxy, cage, and other
functional-group environments that may be poorly represented by that fragment
database. Unseen fragment identifiers receive the implementation's fallback
contribution (−4), which can materially affect the final score. Consequently,
SAScore can be calculated consistently for these molecules, but its absolute
values should not be interpreted as validated synthetic accessibility
estimates for energetic materials without domain-specific validation.

For this three-generator Dv/Tdec experiment, SAScore is recorded as an
auxiliary structural annotation. It is **not** a CAPR objective, feedback
criterion, or hard filter; CAPR optimizes the Dv/Tdec preference definitions
implemented in this experiment.

## Reproducibility

The exact implementation and fragment-score file are vendored under this
directory. The same `sascorer.py` and `fpscores.pkl.gz` are also present in the
legacy RNN external utility directory; both source files and score tables were
byte-identical in the supplied project archive. The prediction cache key
includes `SASCORE_VERSION` so a future implementation change invalidates cached
SAScore values.
