# Fairness-Aware Evolutionary Reweighting

Model-agnostic evolutionary instance reweighting framework
for fairness-aware machine learning.

## Overview

This repository contains the implementation accompanying
the paper:

> A model-agnostic evolutionary framework for managing
> utility-fairness trade-offs in machine learning

The proposed approach uses a Genetic Algorithm (GA) to
adaptively reweight training instances in order to optimize
predictive utility (F1-score) and fairness (Equalized Odds).

The framework is model-agnostic and can be applied to
multiple machine learning architectures without modifying
their internal training procedures.

## Main Features

- Evolutionary instance reweighting using Genetic Algorithms.
- Fairness-aware optimization based on Equalized Odds.
- Nested Cross-Validation evaluation protocol.
- Pareto dominance analysis.
- Statistical significance testing and effect size analysis.
- Compatibility with multiple machine learning models.

## Supported Models

- Logistic Regression
- Random Forest
- XGBoost
- LightGBM

## Datasets

The experimental study uses six benchmark datasets:

- Adult
- Bank Marketing
- COMPAS
- German Credit
- Hepatitis C
- Student Math

Dataset acquisition details are provided in the `data`
directory.

## Installation

Clone the repository:

```bash
git clone https://github.com/jssanchez-garreta/fairness-aware-evolutionary-reweighting.git
cd fairness-aware-evolutionary-reweighting
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Repository Structure

```text
fairness-aware-evolutionary-reweighting/
│
├── data/
│
├── src/
│   ├── analysis/
│   └── models/
│
├── results/
│
├── requirements.txt
│
└── README.md
```

## Running Experiments

Example execution:

```bash
python src/models/genetic_xgboost.py
```

Other supported models:

```bash
python src/models/genetic_lightgbm.py
python src/models/genetic_random_forest.py
python src/models/genetic_logistic_regression.py
```

## Statistical Analysis

To generate aggregated Pareto dominance reports and
publication-ready figures:

```bash
python src/analysis/global_Analysis.py
```

## Reproducibility

The repository contains the complete experimental
pipeline used in the manuscript, including:

- Nested Cross-Validation.
- Utility-fairness trade-off optimization.
- Pareto dominance analysis.
- Statistical significance testing.
- Effect size computation.
- Computational cost analysis.

## Citation

If you use this repository in academic work, please cite the associated manuscript:

J. S. Sánchez and V. García

"A model-agnostic evolutionary instance reweighting framework for fairness-aware machine learning"

(full citation will be added upon publication).

## License

This project is distributed under the terms of the
MIT License.
