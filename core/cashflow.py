"""60-day daily cash projection. All scenarios go through this one function."""
import pandas as pd
from .data import AS_OF, OPENING_CASH, SUPPLIER_CREDIT_DAYS, MONTHLY_EXPENSES

HORIZON = 60
CASH_SHARE = 0.40       # share of sales paid immediately; the rest is on credit


def payment_behaviour(invoices: pd.DataFrame) -> pd.Series:
    paid = invoices.dropna(subset=["paid_date"])
    return (paid["paid_date"] - paid["due_date"]).dt.days.groupby(paid["customer"]).median()


def open_receivables(invoices: pd.DataFrame, extra_delay: int = 0) -> pd.DataFrame:
    behaviour = payment_behaviour(invoices)
    o = invoices[invoices["paid_date"].isna()].copy()
    delay = o["customer"].map(behaviour).fillna(behaviour.median())
    expected = o["due_date"] + pd.to_timedelta(delay.round(), unit="D")
    late = expected <= AS_OF    # already past their usual date: assume within the next two weeks
    spread = pd.to_timedelta([1 + i % 14 for i in range(len(o))], unit="D")
    expected = expected.where(~late, AS_OF + spread)
    o["baseline_date"] = expected
    o["expected_date"] = expected + pd.Timedelta(days=extra_delay)
    return o


def future_credit_sales(data, daily_revenue: pd.Series, extra_delay: int = 0) -> pd.DataFrame:
    """Credit share of forecast revenue, split by customer size, collected after their usual lag."""
    behaviour = payment_behaviour(data.invoices)
    c = data.customers.copy()
    c["share"] = c["size"] / c["size"].sum()
    c["lag"] = c["credit_days"] + c["customer"].map(behaviour).fillna(behaviour.median()).round()
    frame = daily_revenue.rename("revenue").rename_axis("sale_date").reset_index().merge(c, how="cross")
    frame["amount"] = frame["revenue"] * (1 - CASH_SHARE) * frame["share"]
    frame["baseline_date"] = frame["sale_date"] + pd.to_timedelta(frame["lag"], unit="D")
    frame["expected_date"] = frame["baseline_date"] + pd.Timedelta(days=extra_delay)
    return frame[["customer", "amount", "baseline_date", "expected_date"]]


def project(data, daily_revenue: pd.Series, daily_purchases: pd.Series, extra_delay: int = 0):
    """Return (daily cash table, all expected customer collections)."""
    days = daily_revenue.index
    collections = pd.concat([
        open_receivables(data.invoices, extra_delay)[["customer", "amount", "baseline_date", "expected_date"]],
        future_credit_sales(data, daily_revenue, extra_delay)], ignore_index=True)
    t = pd.DataFrame(index=days)
    t["cash_sales"] = daily_revenue * CASH_SHARE
    t["collections"] = collections.groupby("expected_date")["amount"].sum().reindex(days, fill_value=0)
    paid_on = daily_purchases.copy()
    paid_on.index = paid_on.index + pd.Timedelta(days=SUPPLIER_CREDIT_DAYS)
    t["purchases"] = paid_on.reindex(days, fill_value=0)
    t["supplier_dues"] = data.payables.groupby("due_date")["amount"].sum().reindex(days, fill_value=0)
    t["expenses"] = [sum(a for d, a in MONTHLY_EXPENSES.values() if d == day.day) for day in days]
    t["net"] = t.cash_sales + t.collections - t.purchases - t.supplier_dues - t.expenses
    t["balance"] = OPENING_CASH + t["net"].cumsum()
    return t, collections


def first_negative(cash: pd.DataFrame):
    neg = cash[cash["balance"] < 0]
    return None if neg.empty else neg.index[0]
