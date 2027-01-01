[한국어 / Original README](README.md) | **English overview**

# Regional asthma medication usage forecasting

**Individual project** using six Korean public-data sources to forecast next-month R03AK medication use per 1,000 residents across 17 regions over 96 months (2018–2025, 1,632 rows).

## Method and evaluation
Data integration → regional/monthly validation → lagged use and healthcare features → chronological model selection (through 2023) → 2024 interval calibration → frozen 2025 holdout. Ridge (alpha=1.0) was selected over more complex alternatives.

| 2025 model | RMSE | MAE | R² |
|---|---:|---:|---:|
| Ridge FS1 | 0.2681 | 0.2148 | 0.9128 |
| Seasonal naive | 0.2956 | 0.2255 | 0.8940 |
| SARIMA | 0.3026 | 0.2454 | 0.8889 |
| Persistence | 0.3501 | 0.2859 | 0.8513 |

RMSE is 23.4% lower than persistence and 9.3% lower than seasonal naive; the latter difference is uncertain (95% monthly bootstrap interval −0.0653 to +0.0169). The nominal 90% interval achieved 75.0% coverage; a retrospective rolling calibration achieved 82.8% and is not a new holdout result. Anomaly flags are monitoring candidates, not medical conclusions.

![Model comparison](docs/assets/final_model_vs_baselines.png)

## Data and reproduction
See [data sources](docs/data_sources.md), [data setup](data/README.md) and [reproduction guide](docs/reproducibility_guide.md). Raw and processed data are not distributed.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/reproduce_final_ridge.py .
```
The last command needs the model-ready data and saved forecasts. Full public-data acquisition to final model rerun remains unverified. Python, pandas, scikit-learn and statsmodels are the main stack.

## Contribution
Individual learning project; AI coding tools aided implementation and documentation. The linked [Medical Insight AI](https://github.com/jun5007/medical-insight-ai) demo uses synthetic data and is not a clinical service.

## Further details
The original README remains the canonical full documentation; this concise English companion preserves the verified scope and limitations. [Portfolio](https://jun5007.github.io/) · [GitHub profile](https://github.com/jun5007)
