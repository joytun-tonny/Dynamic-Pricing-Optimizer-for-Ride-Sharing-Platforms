# Ride-Sharing Price Analysis and Dynamic Pricing

What drives Uber and Lyft fares in Boston, and a pricing engine that turns a predicted fare into a demand-aware price. The analysis uses 693,071 ride records.

## What the data shows

- **The service tier matters most.** The ride product (such as shared or premium) carries 80% of a random forest's feature importance. Distance is second with 13%.
- **Distance alone is a weak guide.** Its correlation with price is only 0.31.
- **Rush hour barely moves the average fare:** 0.2% higher.

![Random forest feature importance](outputs/feature_importance.png)

## What is in the repo

| Path | Purpose |
|---|---|
| `notebooks/analysis.ipynb` | Cleaning, feature engineering, exploration and feature importance |
| `src/preprocessing.py` | The same steps as reusable code |
| `src/models.py` | Trains and compares linear, ridge, random forest, gradient boosting, XGBoost and LightGBM models |
| `src/pricing_engine.py` | Adjusts a predicted fare for demand, weather, time and distance, then searches for the most profitable price |

## Run it

Needs Python 3.9 to 3.12.

```bash
git clone https://github.com/joytun-tonny/Dynamic-Pricing-Optimizer-for-Ride-Sharing-Platforms.git
cd Dynamic-Pricing-Optimizer-for-Ride-Sharing-Platforms
pip install -r requirements.txt
```

Download the [Uber and Lyft Boston dataset](https://www.kaggle.com/datasets/brllrb/uber-and-lyft-dataset-boston-ma), save it as `data/raw/rideshare_kaggle.csv`, then open the notebook:

```bash
jupyter notebook notebooks/analysis.ipynb
```

## Limitations

- **No model score is reported yet.** The notebook stops at feature importance. Next step: run `src/models.py` on the full data and report MAE and R² against a mean-fare baseline.
- **The pricing rules are assumptions.** Surge multipliers, price elasticities and acceptance rates are set by hand, not estimated from the data.
- **The data covers November and December 2018 in one city.**

## Authors

Joytun Nessa Tonny and [Sajidur Rahman](https://github.com/SajidurRahmancode)
