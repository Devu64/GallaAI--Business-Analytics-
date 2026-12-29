"""One global XGBoost demand model. Every feature uses only past days (no leakage)."""
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from .data import FESTIVALS

FEATURES = ["product_id", "dow", "month", "days_to_festival",
            "lag7", "lag14", "lag28", "mean7", "mean28", "scale"]


def _calendar(date):
    gaps = [(f - date).days for f in pd.to_datetime(FESTIVALS) if 0 <= (f - date).days <= 14]
    return date.dayofweek, date.month, min(gaps) if gaps else 30


class Forecaster:
    """Predicts demand relative to each product's recent level, so one model fits all sizes."""

    def __init__(self, sales: pd.DataFrame):
        self.wide = sales.pivot(index="date", columns="product", values="units").sort_index()
        self.names = list(self.wide.columns)
        cal = pd.DataFrame([_calendar(d) for d in self.wide.index], index=self.wide.index,
                           columns=["dow", "month", "days_to_festival"])
        frames = []
        for i, name in enumerate(self.names):
            s = self.wide[name].astype(float)
            past = s.shift(1)
            scale = past.rolling(56, min_periods=28).mean()
            f = cal.copy()
            f["product_id"] = i
            for lag in (7, 14, 28):
                f[f"lag{lag}"] = s.shift(lag) / scale
            f["mean7"] = past.rolling(7).mean() / scale
            f["mean28"] = past.rolling(28).mean() / scale
            f["scale"] = scale
            f["y"] = s / scale
            frames.append(f.dropna())
        train = pd.concat(frames)
        self.model = XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.04, subsample=0.8,
                                  min_child_weight=5, random_state=42, n_jobs=2)
        self.model.fit(train[FEATURES], train["y"])

    def forecast(self, days: int, history: pd.DataFrame | None = None) -> pd.DataFrame:
        """Recursive forecast after the last day of `history` (wide: date x product)."""
        hist = (self.wide if history is None else history)[self.names]
        values = hist.to_numpy(float)
        dates = list(hist.index)
        for _ in range(days):
            date = dates[-1] + pd.Timedelta(days=1)
            dow, month, fest = _calendar(date)
            scale = values[-56:].mean(axis=0)
            X = pd.DataFrame({
                "product_id": range(len(self.names)), "dow": dow, "month": month,
                "days_to_festival": fest,
                "lag7": values[-7] / scale, "lag14": values[-14] / scale,
                "lag28": values[-28] / scale, "mean7": values[-7:].mean(0) / scale,
                "mean28": values[-28:].mean(0) / scale, "scale": scale})
            pred = np.clip(self.model.predict(X[FEATURES]), 0, None) * scale
            values = np.vstack([values, pred])
            dates.append(date)
        return pd.DataFrame(values[-days:], index=pd.DatetimeIndex(dates[-days:]), columns=self.names)


def backtest(sales: pd.DataFrame, days: int = 30):
    """Train without the last `days`, forecast them, compare with a 28-day-average rule."""
    cut = sales["date"].max() - pd.Timedelta(days=days)
    model = Forecaster(sales[sales["date"] <= cut])
    pred = model.forecast(days)
    actual = sales[sales["date"] > cut].pivot(index="date", columns="product", values="units")[model.names]
    naive = np.tile(model.wide.tail(28).mean().to_numpy(), (days, 1))
    total = actual.to_numpy().sum()
    wape = float(np.abs(actual - pred).to_numpy().sum() / total)
    wape_naive = float(np.abs(actual.to_numpy() - naive).sum() / total)
    residual_std = (actual - pred).std()
    return {"wape": wape, "wape_naive": wape_naive, "residual_std": residual_std,
            "actual": actual, "predicted": pred}
