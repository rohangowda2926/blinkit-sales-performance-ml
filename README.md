# Campaign Revenue Prediction Baseline

A reproducible experiment on the third-party
[Blinkit Sales Dataset on Kaggle](https://www.kaggle.com/datasets/akxiit/blinkit-sales-dataset).
This repository is an independent portfolio study, not a Blinkit project or
evidence of access to the company's internal data.

The original Colab notebook is retained in
`blinkit-sales-performance-ml/blinkit-sales-performance-ml.ipynb.ipynb`
as historical exploration. It reports a negative test R² and contains
interpretations that overstate causal effects. Use `src/train.py` for the
current, leakage-aware experiment and do not cite the notebook's claims as
business findings.

## Question and prediction timing

Can fields available **before** a campaign help predict its recorded
`revenue_generated` on later dates? The script uses campaign name, target
audience, channel, planned spend, month and day of week. It intentionally
excludes `roas` because it is derived from revenue and spend. It also
excludes impressions, clicks and conversions, which may only be known during
or after a campaign. This is observational prediction, not an estimate of
the causal return from changing marketing spend.

## Run

Use Python 3.11 or newer. Download `blinkit_marketing_performance.csv` from
the linked Kaggle dataset and keep it outside Git history.

```sh
git clone https://github.com/rohangowda2926/blinkit-sales-performance-ml.git
cd blinkit-sales-performance-ml
python -m venv .venv
# Activate the virtual environment, then:
pip install -r requirements.txt
python -m src.train --data path/to/blinkit_marketing_performance.csv
python -m pytest -q
```

The script sorts by date and holds out the latest approximately 20% of unique
dates. All rows on a date stay together. Preprocessing is fitted on training
rows only. It reports a median-value baseline and a fixed Random Forest
Regressor using MAE, RMSE and R² on the future holdout. The fitted pipeline
and `metrics.json` are written locally to `artifacts/` and are excluded
from Git. A verified run on version 1 of the public Kaggle dataset is recorded in
`results/kaggle_v1_metrics.json`; rerun the workflow after changing code or data.

The random forest is a baseline, not a tuned or production model. A single
time split does not establish stability across seasons, campaigns or market
conditions. Even a strong predictive score would not show that marketing
spend caused revenue. The dataset's provenance and collection process should
be checked before making operational recommendations.

## Measured result on the public data

[GitHub Actions run 50780157811](https://github.com/rohangowda2926/blinkit-sales-performance-ml/actions/runs/50780157811)
downloaded the public Kaggle dataset with KaggleHub and evaluated 4,320
earlier campaign rows against 1,080 later rows (test begins 2024-07-09).
The run's `held-out-metrics` artifact and
`results/kaggle_v1_metrics.json` contain the recorded values.

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Median baseline | 1968.6756 | 2284.6543 | -0.0001 |
| Random Forest | 1977.1203 | 2307.7736 | -0.0205 |

The Random Forest was worse than the median baseline on this holdout.
These features do not support a useful forward-prediction claim in this run.
The error values use the dataset's revenue units; this repository does not
verify their currency. The result is a negative finding, not a basis for a
marketing budget recommendation.

## Repository layout

- `src/train.py`: feature contract, chronological holdout, median baseline,
  Random Forest pipeline and metrics output.
- `tests/test_train.py`: synthetic contract and leakage checks.
- `scripts/run_kaggle.py`: public dataset download and evaluation.
- `results/kaggle_v1_metrics.json`: recorded held-out result.
- `.github/workflows/tests.yml`: repeatable CI on Python 3.11.
- Original notebook: exploratory work, kept for context.
