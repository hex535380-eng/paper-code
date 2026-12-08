# CAPR Studio Flask Interactive · Raw-Pareto Matching Edition

This version uses the same Pareto-front logic as the manuscript case scripts:

- **Pareto / CPF / Pareto layers are computed on raw objective values plus explicit objective directions.**
- **No robust normalization or quantile clipping is used for Pareto-front membership.**
- CAPR scoring still uses normalized objective utilities, as in the manuscript logic.

Integrated Pareto modules:

1. **UPF**: unconstrained Pareto front on the full dataset.
2. **CPF**: constrained Pareto front after hard constraints.
3. **Pareto layers**: non-dominated sorting in the feasible domain.

Case-faithful handling:

- Case 1 uses explicit pairwise dominance logic to preserve ties, matching the Case 1 script style.
- Case 2, Case 3 and custom datasets use deterministic sort-scan Pareto logic, matching the Case 2/3 script style.
- Case 3 raw BDE-Q comparison uses the BDE-Q CPF size as k, matching the original Row-1 logic.

## Installation

```bash
cd CAPR_Studio_Flask_Interactive_Pareto_rawmatch
conda create -n capr_studio python=3.10 -y
conda activate capr_studio
pip install -r requirements.txt
```

If dependency installation is slow:

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## Run

```bash
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

## Built-in data

```text
data/case1/case1.csv
data/case2/case2.csv
data/case3/case3.csv
```

## Outputs

Every run is saved under:

```text
outputs/<run_id>/
```

The result gallery supports image preview, modal display, category filtering, search, single-file downloads and full ZIP export.
