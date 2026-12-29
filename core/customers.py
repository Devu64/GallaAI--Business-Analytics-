"""Customer behaviour and late-payment risk (logistic regression, past information only)."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from .data import AS_OF
from .cashflow import open_receivables

LATE_DAYS = 7


def _features(inv: pd.DataFrame) -> pd.DataFrame:
    """For each invoice use only that customer's invoices already paid when it was raised."""
    rows = []
    for _, g in inv.groupby("customer"):
        paid = g.dropna(subset=["paid_date"])
        late = ((paid.paid_date - paid.due_date).dt.days > LATE_DAYS).to_numpy()
        delay = (paid.paid_date - paid.due_date).dt.days.to_numpy()
        for r in g.itertuples():
            known = (paid.paid_date < r.date).to_numpy()
            rows.append((r.Index, late[known].mean() if known.any() else 0.5,
                         delay[known].mean() if known.any() else LATE_DAYS,
                         np.log(r.amount), (r.due_date - r.date).days))
    return pd.DataFrame(rows, columns=["idx", "late_rate", "avg_delay", "log_amount", "terms"]).set_index("idx")


def analyse(invoices: pd.DataFrame):
    X = _features(invoices).loc[invoices.index]
    # Label only invoices old enough that "late or not" is already decided.
    decided = invoices.due_date + pd.Timedelta(days=LATE_DAYS) < AS_OF
    settled = invoices.paid_date.fillna(AS_OF)
    y = ((settled - invoices.due_date).dt.days > LATE_DAYS).astype(int)
    split = invoices.date.quantile(0.8)
    train, test = decided & (invoices.date <= split), decided & (invoices.date > split)
    model = LogisticRegression(max_iter=1000).fit(X[train], y[train])
    auc = float(roc_auc_score(y[test], model.predict_proba(X[test])[:, 1]))

    o = open_receivables(invoices)
    o["late_prob"] = model.predict_proba(X.loc[o.index])[:, 1]
    o["overdue"] = np.where(o.due_date < AS_OF, o.amount, 0)
    summary = o.groupby("customer").apply(lambda g: pd.Series({
        "outstanding": g.amount.sum(), "overdue": g.overdue.sum(),
        "late_risk": np.average(g.late_prob, weights=g.amount)}), include_groups=False)
    paid = invoices.dropna(subset=["paid_date"])
    summary["avg_days_late"] = (paid.paid_date - paid.due_date).dt.days.groupby(paid.customer).mean()
    summary["sales_12m"] = invoices[invoices.date > AS_OF - pd.Timedelta(days=365)].groupby("customer").amount.sum()
    summary["priority"] = summary.outstanding * summary.late_risk + summary.overdue
    return summary.sort_values("priority", ascending=False), auc
