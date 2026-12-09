# Chronic pain, psychological distress and their co-occurrence: machine learning and explainable AI

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25020321.svg)](https://doi.org/10.5281/zenodo.25020321) [![tests](https://github.com/martingorosito/chronic-pain-distress-xai/actions/workflows/tests.yml/badge.svg)](https://github.com/martingorosito/chronic-pain-distress-xai/actions/workflows/tests.yml)

Code accompanying the paper:

> Gorosito, M. A., Haugerud, H., Berg, B., Yazidi, A., Øiestad, B. E., Sivertsen, B., Grotle, M., &
> Rønn Richardsen, K. (2026). Chronic pain, psychological distress, and their co-occurrence in
> Norwegian young adults: Insights from machine learning and explainable AI. *International Journal
> of Medical Informatics*, 106108. https://doi.org/10.1016/j.ijmedinf.2025.106108

## About the paper

Chronic pain and psychological distress are common in young adults and often occur together, but
little is known about the factors associated with their co-occurrence. Using data from SHoT2018, a
national survey of students in higher education in Norway, the paper builds three binary datasets
(chronic pain only, psychological distress only, and co-occurrence, each against a healthy group)
and trains three models on each: Logistic Regression, CatBoost and a Tsetlin Machine.

- **Performance** is assessed with internal-external cross-validation, using the geographical
  regions as folds, and summarised with a random-effects meta-analysis.
- **Associations** are identified with odds ratios (Logistic Regression) and SHAP values (CatBoost),
  and compared across the three conditions to see how they shift when the conditions occur
  individually or together.
- **Variable clusters** are extracted from the Tsetlin Machine's rules.

**The results of the study are reported in the paper.** This repository contains the analysis
code only.

## Toy data and differences from the paper

The SHoT2018 data cannot be shared. So that the code can be run, `src/generate_toy_data.py` creates
a synthetic dataset with the same structure as the analysis file (43 features of the same types,
a four-class outcome and four regions), but:

- variables have generic names (`NumVar_1`, `BinVar_1`, `OrdVar_1`, `CatVar_1`, …) and generic codes;
- the classes are labelled C1–C4 (C1 is the reference group; C2, C3 and C4 are each compared with
  it) and the regions R1–R4;
- the associations between features and classes are random.

**Results and figures in `results/` and `figures/` are produced from the toy data and do not match
those in the paper.** Please refer to the paper for the actual results.

Other differences from the analysis in the paper:

- The hyperparameter grids in `settings/grid_settings.yml` are examples that contain the values
  used in the paper (`settings/models.yml`); the original grids are not included.
- The random-effects meta-analysis was run in Stata (`stata/meta_analysis.do`). Notebook 3 also
  computes it in Python so that the whole analysis can be run without Stata.

## Repository structure

```
├── data/                   toy dataset (generated, not tracked by git)
├── figures/                figures produced by the notebooks
├── notebooks/
│   ├── 01_descriptives.ipynb                  descriptive statistics by class and region
│   ├── 02_grid_search.ipynb                   hyperparameter search (5-fold cross-validation)
│   ├── 03_internal_external_validation.ipynb  validation across regions, meta-analysis,
│   │                                          ROC curves and calibration plots
│   └── 04_explanations.ipynb                  odds ratios, SHAP summary and dependence plots,
│                                              Tsetlin Machine rules
├── results/                tables produced by the notebooks
├── settings/
│   ├── dtypes.yml          variable types
│   ├── grid_settings.yml   hyperparameter grids
│   └── models.yml          model settings used in notebooks 3 and 4
├── src/
│   ├── generate_toy_data.py  synthetic dataset
│   └── helpers.py            data preparation, metrics, meta-analysis, clauses and plots
├── stata/
│   └── meta_analysis.do    random-effects meta-analysis and forest plots in Stata
├── requirements.txt
└── LICENSE
```

## How to run

Requires Python 3.8 or later.

```bash
python -m venv .venv
.venv\Scripts\activate             # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python src/generate_toy_data.py    # writes data/toy_data.csv
jupyter notebook notebooks/
```

Run the notebooks in order. Notebook 2 is optional: notebooks 3 and 4 use the settings in
`settings/models.yml`. Optionally, run `do stata/meta_analysis.do` in Stata (with `metan`
installed) from the repository root after notebook 3.

## License

MIT (see `LICENSE`).

## Citation

If you use this code, please cite the paper above.


The code itself is archived on Zenodo: [10.5281/zenodo.25020321](https://doi.org/10.5281/zenodo.25020321) (all versions).