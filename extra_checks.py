# Run in the notebook AFTER all its cells:  %run -i extra_checks.py
# Compares a recency-only ranking with logistic regression over several cutoffs.
rows = []
for k in (3, 2, 1, 0):                      # test cutoffs, 90 days apart
    c_test = cutoff_test - pd.Timedelta(days=k * HORIZON_DAYS)
    c_train = c_test - pd.Timedelta(days=HORIZON_DAYS)
    Xtr = build_features(sales, returns, c_train); ytr = build_labels(sales, Xtr.index, c_train)
    Xte = build_features(sales, returns, c_test);  yte = build_labels(sales, Xte.index, c_test)
    p = clone(models["Logistic Regression"]).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    rows.append({"test_cutoff": c_test.date(), "repeat_rate": yte.mean(),
                 "auc_recency_only": roc_auc_score(yte, -Xte["recency_days"]),
                 "auc_logreg": roc_auc_score(yte, p)})
backtest = pd.DataFrame(rows)
backtest.to_csv("results/backtest.csv", index=False)
print(backtest.round(3).to_string(index=False))
