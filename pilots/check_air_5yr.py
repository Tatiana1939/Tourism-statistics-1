import json
import itertools
from pathlib import Path

import pandas as pd

folder = Path(__file__).resolve().parent
study_path = next(path for path in [
    folder.parent / "prepared/tourism_monthly.csv",
    folder.parent / "course_final/prepared/tourism_monthly.csv",
] if path.is_file())
data = json.loads((folder / "air_route_arrivals.json").read_text())
assert data["id"] == ["freq", "unit", "tra_meas", "airp_pr", "time"]
def categories(key):
    index = data["dimension"][key]["category"]["index"]
    return sorted(index, key=index.get)
assert categories("tra_meas") == ["PAS_CRD_ARR"]
routes = categories("airp_pr")
periods = categories("time")
assert len(periods) == 60 and periods == list(pd.period_range("2015-01", "2019-12", freq="M").astype(str))
groups = {
    "Lapland": {"EFRO", "EFKT", "EFIV"},
    "Uusimaa": {"EFHK"},
}
rows = []
for (i, route), (j, period) in itertools.product(enumerate(routes), enumerate(periods)):
    key = str(i * len(periods) + j)
    if key in data["value"]:
        rows.append([route.split("_")[1], period, data["value"][key]])
counts = pd.DataFrame(rows, columns=["airport", "period", "arrivals"])
assert counts["arrivals"].ge(0).all()
counts = counts.groupby(["airport", "period"], as_index=False)["arrivals"].sum()
counts["region"] = counts["airport"].map({code: r for r, airports in groups.items() for code in airports})
counts = counts[counts["region"].notna()].copy()
expected_airports = {region: len(airports) for region, airports in groups.items()}
merged = counts.groupby(["region", "period"], as_index=False).agg(
    arrivals=("arrivals", "sum"), airports=("airport", "nunique"))
merged["complete_airports"] = merged["airports"].eq(merged["region"].map(expected_airports))
print("Неполные месяцы по выбранным аэропортам:")
print(merged.loc[~merged["complete_airports"], ["region", "period", "airports"]].to_string(index=False))
merged.loc[~merged["complete_airports"], "arrivals"] = float("nan")
merged["year"] = merged["period"].str[:4].astype(int)
merged["month"] = merged["period"].str[5:].astype(int)
study = pd.read_csv(study_path)
assert len(study[study.region.isin(groups)]) == 120
merged = merged.merge(study[["region", "month", "year", "demand"]], validate="1:1")
assert len(merged) == 120
for key in ["arrivals", "demand"]:
    merged[key + "_index"] = 100 * merged[key] / merged.groupby(["region", "year"])[key].transform("mean")
result = []
for (region, year), g in merged.groupby(["region", "year"]):
    arrival_peaks = set(g.nlargest(3, "arrivals").month)
    night_peaks = set(g.nlargest(3, "demand").month)
    result.append(dict(region=region, year=year,
        arrivals_peak=g.loc[g["arrivals"].idxmax(),"month"],
        nights_peak=g.loc[g["demand"].idxmax(),"month"],
        top3_matches=len(arrival_peaks & night_peaks), complete_months=int(g["complete_airports"].sum())))
comparison = pd.DataFrame(result)
comparison.to_csv(folder / "air_5yr_comparison.csv", index=False)
merged.to_csv(folder / "air_5yr_monthly.csv", index=False)
print(comparison.to_string(index=False))
stat_paths = [folder / "air_arrivals_2019.csv", folder.parent / "course_final/pilots/air_arrivals_2019.csv"]
stat = pd.read_csv(next(p for p in stat_paths if p.is_file()))
airport_codes = {"Helsinki-Vantaa":"EFHK","Rovaniemi":"EFRO","Kittilä":"EFKT","Ivalo":"EFIV"}
stat["airport"] = stat["Reporting airport"].map(airport_codes)
stat = stat[stat["airport"].notna()].copy()
stat["period"] = stat["Month"].str.replace("M", "-", regex=False)
validate = counts[counts.period.str.startswith("2019")].merge(stat, on=["airport","period"], validate="1:1")
assert len(validate) == 48
validate["coverage_ratio"] = validate["arrivals"] / validate["Total Number of passengers"]
coverage = validate.groupby("region")[["arrivals","Total Number of passengers"]].sum()
coverage["coverage_ratio"] = coverage["arrivals"] / coverage["Total Number of passengers"]
coverage.to_csv(folder / "air_2019_coverage.csv")
print(coverage.to_string())
print(validate.groupby("airport")["coverage_ratio"].agg(["min","mean","max"]).round(4).to_string())
