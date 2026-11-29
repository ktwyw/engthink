# Licence for text, figures and data

Copyright (c) 2026 Yanwei Wang

The following material in this repository is licensed under the
[Creative Commons Attribution 4.0 International licence (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/):

- the explanatory text (Markdown cells) of the notebooks in `notebooks/` and `solutions/`;
- the figures and other outputs stored in those notebooks;
- `README.md` and the pages in `docs/`.

You are free to share and adapt this material for any purpose, provided that
you give appropriate credit, provide a link to the licence, and indicate if
changes were made. A suggested form of credit is given in `CITATION.cff`.

The source code (`engthink/`, `tests/`, `scripts/`, and the code cells of the
notebooks) is licensed separately under the MIT licence; see `LICENSE`.

All numerical results in the notebooks are computed within the notebooks
themselves. Data that stand for measurements are synthetic: the pipe-flow data of
Lecture 1, the microgrid record of Lecture 4, the radar echo of Lecture 5, the
prices and inflows of Lecture 7, the terrain and station coordinates of Lectures 9
and 17, the valve priors and sensor histograms of Lecture 12, the telemetry streams
of Lecture 13 and all other random inputs are generated in the notebooks from
stated laws and random-number seeds, and are labelled as such. They are not
measurements. Parameters such as storage efficiencies, battery and aircraft data,
memory budgets and dawdling probabilities are assumed values and are labelled as
assumed. The earthquake scenario of Lecture 17 is fictional.

The only tabulated data are in `engthink/constants_benchmarks.py`: the 25
radius–time pairs of the Trinity explosion from Table 1 of G. I. Taylor,
Proc. R. Soc. Lond. A 201, 175–186 (1950), with the constants used in his
analysis, and the catalogue of the 24 Mental Moves written for this book. The
Trinity values are published measurements and are reproduced as facts for the
analysis of Lecture 1. No other third-party data sets are included in this release.
