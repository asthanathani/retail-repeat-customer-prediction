# Predicting Repeat Customers in Online Retail

## Problem
Given a customer's purchase history up to a cutoff date, predict whether they will make another purchase within the next 90 days (binary classification).

## Dataset
Online Retail II (UCI ML Repository): 1,067,371 transaction line items from a UK online retailer, Dec 2009 to Dec 2011 (the two yearly sheets overlap in Dec 2010, so exact duplicates were removed).
After cleaning: 776,577 line items, 36,594 orders, 5,852 customers. See `results/cleaning_log.csv` for every row removed and why.

## Method
- **Cleaning:** removed duplicates, guest checkouts (no Customer ID), non-positive quantities/prices and non-product codes. Cancelled invoices were kept only to compute a return-rate feature.
- **Leakage-safe design:** features use only data *before* a cutoff date; labels come from the 90 days *after*.
- **Time-based split:** train snapshot (cutoff T-90 days) for model selection with 5-fold stratified CV; test snapshot (cutoff T) as a final hold-out from a later period.
- **Features (RFM and more):** recency, frequency, monetary value, average order value, items per order, tenure, average days between orders, distinct products, recent order counts (30/90 days), cancelled invoices per order (named `return_rate` in the code, and can exceed 1), UK flag.
- **Models:** Logistic Regression (log1p + scaling), Random Forest, Gradient Boosting, plus a dummy baseline.

## Results
Train snapshot: 4,951 customers, 32.3% repeat buyers. Test snapshot: 5,256 customers, 43.5% repeat buyers.

**Test set, default 0.5 threshold:**

| Model | F1 | Precision | Recall |
|---|---|---|---|
| Dummy baseline | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.672 | 0.703 | 0.644 |
| Random Forest | 0.634 | 0.769 | 0.539 |
| Gradient Boosting | 0.577 | 0.796 | 0.453 |

All three models reach a test ROC-AUC of about 0.79 (dummy baseline: 0.50) and a cross-validated ROC-AUC of about 0.82. The exact ROC-AUC, PR-AUC and cross-validation figures are in `results/test_results.csv` and `results/cv_results.csv`.

### Threshold tuning (test set)
Thresholds were chosen on out-of-fold predictions from the training snapshot only, then applied once to the test set. Costs are an **assumption** for illustration (false positive = 1, false negative = 3).

| Strategy | Threshold | Test F1 | Test recall | Cost per customer |
|---|---|---|---|---|
| Logistic Regression, default | 0.50 | 0.672 | 0.644 | 0.584 |
| Logistic Regression, min cost | 0.42 | 0.692 | 0.721 | 0.522 |
| Random Forest, min cost | 0.38 | 0.678 | 0.642 | 0.576 |
| Gradient Boosting, min cost | 0.33 | 0.662 | 0.601 | 0.615 |
| Contact everyone (reference) | - | 0.606 | 1.000 | 0.565 |
| Contact no one (reference) | - | 0.000 | 0.000 | 1.305 |

(Full tables in `results/`, plots in `figures/`.)

### Backtest and recency-only baseline
Logistic regression was retrained at four test cutoffs, 90 days apart (each trained on the snapshot 90 days earlier), and compared with ranking customers by recency alone. Run `%run -i extra_checks.py` after the notebook to reproduce.

| Test cutoff | Repeat rate | ROC-AUC, recency only | ROC-AUC, logistic regression | Difference |
|---|---|---|---|---|
| 2010-12-14 | 30.2% | 0.719 | 0.785 | 0.066 |
| 2011-03-14 | 35.2% | 0.732 | 0.782 | 0.050 |
| 2011-06-12 | 32.3% | 0.776 | 0.820 | 0.044 |
| 2011-09-10 | 43.5% | 0.762 | 0.791 | 0.029 |

Recency alone is a strong baseline (average ROC-AUC about 0.75). The full model did better at all four cutoffs (average about 0.79), by 0.03 to 0.07. The gap was smallest at the latest cutoff.

## Key findings
1. All three models scored about 0.79 ROC-AUC on the test set, well above the 0.50 baseline. The differences between them are much smaller than the fold-to-fold variation in cross-validation, so I can't say one model is better. Logistic regression is a sensible choice because it is simpler and easier to interpret.
2. Recency (days since the last purchase) was by far the most important feature: shuffling it lowered Gradient Boosting's test ROC-AUC by about 0.12, roughly seven times the next feature, the average gap between orders (0.017). Total spend and order frequency followed at about 0.01 each. Some of these features overlap, so permutation importance may understate the individual contribution of correlated ones.
3. Test scores were lower than cross-validation (ROC-AUC about 0.79 vs 0.82). Likely reasons: the test set is a later time period, and its window (September to December) covers the holiday season, when the repeat-buyer rate rises from 32% to 43.5%. The monthly revenue chart peaks in October and November, which supports the seasonality idea, but I have not tested it directly.
4. At an assumed cost ratio of 3:1, simply contacting every customer (cost 0.565 per customer) beat Random Forest and Gradient Boosting; only logistic regression with a tuned threshold did better (0.522). Gradient Boosting had the lowest F1 at the default threshold despite a similar ROC-AUC, because it under-predicted repeat buyers (recall 0.45), which is a threshold problem and not a ranking problem. The F1-optimised threshold chosen on training data slightly lowered logistic regression's test F1 (0.672 to 0.654), because the test period behaves differently.

## Limitations
- The main results use one cutoff pair. The backtest covers only logistic regression at four cutoffs within about a year of data.
- The cost ratio used for threshold tuning is assumed, not measured business data.
- Thresholds were tuned on the training period but the test period has a higher repeat-buyer rate (seasonality), so they may not transfer perfectly.
- Registered customers only (guest checkouts excluded).
- Minimal hyperparameter tuning.

## How to run
```bash
python3 -m pip install -r requirements.txt
# put the dataset in data/ (see data/README.md)
python3 -m notebook
```
