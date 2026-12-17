from pathlib import Path
from statistics import median
from time import perf_counter

import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

root = Path(__file__).resolve().parents[1]
prepared = root / "prepared"
panel = pd.read_csv(prepared / "tourism_monthly.csv")
reported = pd.read_csv(prepared / "model_predictions.csv")
scores = pd.read_csv(prepared / "model_scores.csv")

cases = []
for region, rows in panel.groupby("region"):
    features = ["temperature_2m_mean", "rain_sum", "sunshine_duration_mean"]
    if rows["country"].iat[0] == "FIN":
        features.append("snowfall_sum")
    for year in (2018, 2019):
        train = rows[rows["year"] < year]
        test = rows[rows["year"] == year].set_index("month")
        cases.append((region, year, train, test, features))

methods = ["Календарь", "Обычная погода", "Календарь + фактическая погода"]

def predict(method, train, test, features):
    normal = train.groupby("month")[["demand_index"] + features].mean()
    base = normal["demand_index"]
    if method == 0:
        return base
    model = make_pipeline(StandardScaler(), Ridge(alpha=5))
    if method == 1:
        model.fit(train[features], train["demand_index"])
        return pd.Series(model.predict(normal[features]), index=base.index)
    reference = normal.loc[train["month"]].set_axis(train.index)
    model.fit(train[features] - reference[features], train["demand_index"] - reference["demand_index"])
    return base + model.predict(test[features] - normal[features])

reported = reported.set_index(["Регион","Год","Метод","Месяц"]).sort_index()["Прогноз"]
for i, method in enumerate(methods):
    for region, year, train, test, features in cases:
        actual = predict(i, train, test, features)
        expected = reported.loc[(region, year, method)].reindex(actual.index)
        assert (actual - expected).abs().max() < 1e-8

measurements = [[] for _ in methods]
for run in range(31):
    for offset in range(3):
        i = (run + offset) % 3
        start = perf_counter()
        for _, _, train, test, features in cases:
            predict(i, train, test, features)
        elapsed = perf_counter() - start
        if run:
            measurements[i].append(elapsed)
summary = scores.groupby("Метод").agg(peaks=("Пики","sum"),troughs=("Спады","sum"),mae=("Средняя ошибка","mean")).reindex(methods)
summary["median_ms"] = [1000 * median(t) for t in measurements]
summary["min_ms"] = [1000 * min(t) for t in measurements]
summary["max_ms"] = [1000 * max(t) for t in measurements]
summary.to_csv(prepared / "benchmark_repeat.csv", encoding="utf-8-sig")
print(summary.round(3).to_string())
