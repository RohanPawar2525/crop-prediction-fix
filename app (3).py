from __future__ import annotations

from pathlib import Path
import io
import re
import time
import requests
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ============================================================
# FIELDNOTE | Crop Yield Intelligence
# Rice & Soyabean | Kolhapur, Sangli, Satara
# Historical crop yields: official district crop report (XLS)
# Latest district observations: Maharashtra Agriculture Dept.
# Weather: NASA POWER Daily API
# ============================================================





from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Fieldnote" / "data"

KOLHAPUR_FILE = DATA_DIR / "1w.csv"
SANGLI_FILE = DATA_DIR / "2w.csv"
SATARA_FILE = DATA_DIR / "3w.csv"

REPORT_FILE = DATA_DIR / "horizontal_year_vertical_crop_report (1) (1).xls"


DISTRICTS = ("Kolhapur", "Sangli", "Satara")
CROPS = ("Rice", "Soyabean")
DISTRICT_COORDS = {
    "Kolhapur": (16.7050, 74.2433),
    "Sangli": (16.8524, 74.5815),
    "Satara": (17.6805, 74.0183),
}
FEATURES = [
    "high_c", "low_c", "temp_range_c", "solar_mj",
    "rain_mm", "rain_sd_mm", "rainy_days", "dry_days"
]
FEATURE_LABELS = {
    "high_c": ("Mean daily maximum temperature", "°C"),
    "low_c": ("Mean daily minimum temperature", "°C"),
    "temp_range_c": ("Mean daily temperature range", "°C"),
    "solar_mj": ("Mean daily solar radiation", "MJ/m²/day"),
    "rain_mm": ("Total June–September rainfall", "mm"),
    "rain_sd_mm": ("Daily rainfall standard deviation", "mm"),
    "rainy_days": ("Rainy days (rainfall ≥ 1 mm)", "days"),
    "dry_days": ("Longest dry spell (< 1 mm/day)", "days"),
}

# Final Advance Estimates 2025-26, Maharashtra Agriculture Department.
# Productivity (Py) is reported in kg/ha. These are advance estimates,
# not final crop-cutting results. Source is linked in the app.
OFFICIAL_2025_26 = [
    {"district": "Satara", "crop": "Rice", "year": 2025, "kg_ha": 1940.06,
     "source_status": "Official final advance estimate 2025-26"},
    {"district": "Sangli", "crop": "Rice", "year": 2025, "kg_ha": 2840.51,
     "source_status": "Official final advance estimate 2025-26"},
    {"district": "Kolhapur", "crop": "Rice", "year": 2025, "kg_ha": 3565.81,
     "source_status": "Official final advance estimate 2025-26"},
    {"district": "Satara", "crop": "Soyabean", "year": 2025, "kg_ha": 2075.36,
     "source_status": "Official final advance estimate 2025-26"},
    {"district": "Sangli", "crop": "Soyabean", "year": 2025, "kg_ha": 2437.49,
     "source_status": "Official final advance estimate 2025-26"},
    {"district": "Kolhapur", "crop": "Soyabean", "year": 2025, "kg_ha": 3022.69,
     "source_status": "Official final advance estimate 2025-26"},
]
OFFICIAL_URL = (
    "https://krishi.maharashtra.gov.in/Site/Upload/GR/"
    "DISTRICTWISE%20APY-2025-26.pdf"
)
NASA_DOC_URL = "https://power.larc.nasa.gov/docs/services/api/temporal/daily/"

st.set_page_config(
    page_title="Fieldnote | Crop Yield Intelligence",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
:root{--ink:#18263A;--blue:#315C9B;--teal:#168C95;--paper:#F4F6FA;--muted:#718096;--line:#E1E7EF}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:var(--paper)}
.block-container{max-width:1380px;padding:2.1rem 3rem 3.5rem}
h1,h2,h3{color:var(--ink)!important;font-weight:800!important}
.hero{background:linear-gradient(115deg,#18263A 0%,#244B78 62%,#168C95 100%);
padding:34px 38px;border-radius:20px;color:white;margin:0 0 28px;
box-shadow:0 16px 36px #18263A18}
.hero small{color:#B9DDE2;letter-spacing:.18em;font-size:11px;font-weight:800}
.hero h1{color:#fff!important;font-size:36px;margin:9px 0 6px}
.hero p{color:#E6EFF7;margin:0;font-size:15px}
section[data-testid="stSidebar"]{background:#EDF1F7;border-right:1px solid #DCE3ED}
[data-testid="stMetric"]{background:#fff;border:1px solid var(--line);border-radius:16px;
padding:18px 20px;box-shadow:0 8px 24px #18263A08}
[data-testid="stMetricLabel"]{color:var(--muted)!important;font-size:11px!important;font-weight:800!important}
[data-testid="stMetricValue"]{color:var(--ink)!important;font-size:22px!important;font-weight:800!important}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:13px;overflow:hidden;background:#fff}
.section-note{color:var(--muted);font-size:13px;line-height:1.6}
.stDownloadButton button{background:#087E8B;color:#fff;border:0;border-radius:9px;font-weight:700}
hr{border-color:var(--line)}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <small>FIELDNOTE / WESTERN MAHARASHTRA</small>
  <h1>Crop Yield Intelligence</h1>
  <p>Rice &amp; Soyabean · Kolhapur · Sangli · Satara · Official crop statistics + NASA POWER weather</p>
</div>
""", unsafe_allow_html=True)


def _normalise_crop(value: str):
    v = str(value).strip().lower()
    if v == "rice":
        return "Rice"
    if v in {"soybean", "soyabean", "soya bean", "soya"}:
        return "Soyabean"
    return None


def parse_official_report(file_bytes: bytes, yield_unit: str, season_choice: str) -> pd.DataFrame:
    """Read the user's existing multi-header district APY Excel report."""
    raw = pd.read_excel(io.BytesIO(file_bytes), header=[0, 1])
    year_columns = {}
    for i, pair in enumerate(raw.columns[2:], 2):
        top, sub = str(pair[0]), str(pair[1])
        match = re.search(r"(?:19|20)\d{2}", top)
        if match and "yield" in sub.lower():
            year_columns[int(match.group(0))] = i
    if not year_columns:
        raise ValueError(
            "The report.xls file must contain year columns and a Yield sub-column. "
            "Please use the district-wise APY report supplied with your project."
        )

    rows = []
    crop = None
    district = None
    for row in raw.itertuples(index=False, name=None):
        first = re.sub(r"^\s*\d+[.)-]?\s*", "", str(row[0])).strip()
        key = first.lower()
        detected_crop = _normalise_crop(first)
        if detected_crop:
            crop, district = detected_crop, None
            continue
        if key not in {"nan", ""}:
            district = next((d for d in DISTRICTS if d.lower() == key), None)
        if not district or not crop:
            continue
        season_value = str(row[1]).strip().lower()
        if season_value != season_choice.lower():
            continue
        for year, col_idx in year_columns.items():
            value = pd.to_numeric(str(row[col_idx]).replace(",", ""), errors="coerce")
            if pd.notna(value) and value > 0:
                kg_ha = float(value) * (1000 if yield_unit == "t/ha" else 1)
                if 10 <= kg_ha <= 20000:
                    rows.append({
                        "district": district, "crop": crop, "year": int(year),
                        "kg_ha": kg_ha, "source_status": "Historical district APY report"
                    })
    out = pd.DataFrame(rows)
    if out.empty:
        raise ValueError(
            f"No Rice/Soyabean {season_choice} yield rows were found. "
            "Check the season selector and the unit printed in the report."
        )
    if out.duplicated(["district", "crop", "year"]).any():
        raise ValueError("Duplicate district-crop-year yield rows found in report.xls.")
    return out


@st.cache_data(show_spinner="Retrieving daily weather from NASA POWER…", ttl=86400)
def nasa_weather(district: str, start_year: int, end_year: int) -> pd.DataFrame:
    """Retrieve daily June-Sep weather; compute eight seasonal features."""
    lat, lon = DISTRICT_COORDS[district]
    params = {
        "parameters": "T2M_MAX,T2M_MIN,T2M_RANGE,ALLSKY_SFC_SW_DWN,PRECTOTCORR",
        "community": "AG",
        "longitude": lon,
        "latitude": lat,
        "start": f"{start_year}0601",
        "end": f"{end_year}0930",
        "format": "JSON",
        "time-standard": "UTC",
    }
    url = "https://power.larc.nasa.gov/api/temporal/daily/point"
    response = requests.get(url, params=params, timeout=120)
    response.raise_for_status()
    payload = response.json()
    parameters = payload.get("properties", {}).get("parameter", {})
    if not parameters:
        raise ValueError(f"NASA POWER returned no weather parameters for {district}.")
    frame = pd.DataFrame(parameters)
    frame.index = pd.to_datetime(frame.index, format="%Y%m%d", errors="coerce")
    frame = frame.loc[frame.index.month.isin([6, 7, 8, 9])].copy()
    frame = frame.apply(pd.to_numeric, errors="coerce").replace([-999, -9999], np.nan)
    required = ["T2M_MAX", "T2M_MIN", "T2M_RANGE", "ALLSKY_SFC_SW_DWN", "PRECTOTCORR"]
    if not set(required).issubset(frame.columns):
        raise ValueError(f"NASA POWER response is missing required fields for {district}.")
    rows = []
    for year, season in frame.groupby(frame.index.year):
        # June 1–September 30 contains 122 calendar days.
        season = season.sort_index()
        if len(season) != 122 or season[required].isna().any().any():
            continue
        rain = season["PRECTOTCORR"].clip(lower=0)
        dry = rain.lt(1)
        dry_spell = int(dry.groupby((~dry).cumsum()).sum().max()) if dry.any() else 0
        rows.append({
            "district": district,
            "year": int(year),
            "high_c": float(season["T2M_MAX"].mean()),
            "low_c": float(season["T2M_MIN"].mean()),
            "temp_range_c": float(season["T2M_RANGE"].mean()),
            "solar_mj": float(season["ALLSKY_SFC_SW_DWN"].mean()),
            "rain_mm": float(rain.sum()),
            "rain_sd_mm": float(rain.std(ddof=1)),
            "rainy_days": int(rain.ge(1).sum()),
            "dry_days": dry_spell,
        })
    if not rows:
        raise ValueError(
            f"No complete June–September weather seasons were returned for {district}. "
            "Try refreshing later or check NASA POWER service availability."
        )
    return pd.DataFrame(rows)


def build_training_data(yields: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    joined = yields.merge(weather, on=["district", "year"], how="inner", validate="many_to_one")
    joined = joined.dropna(subset=["kg_ha", *FEATURES])
    joined = joined[joined["kg_ha"].between(10, 20000)].copy()
    return joined.sort_values(["crop", "district", "year"])


def design_matrix(frame: pd.DataFrame, use_weather: bool) -> pd.DataFrame:
    dummies = pd.get_dummies(frame["district"], prefix="district", dtype=float)
    x = dummies.copy()
    x["trend"] = frame["year"].astype(float) - 1998.0
    if use_weather:
        for col in FEATURES:
            x[col] = frame[col].astype(float)
    return x


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, use_weather: bool) -> np.ndarray:
    x_train = design_matrix(train, use_weather)
    x_test = design_matrix(test, use_weather).reindex(columns=x_train.columns, fill_value=0)
    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("ridge", Ridge(alpha=12.0)),
    ])
    pipe.fit(x_train, np.log(train["kg_ha"].astype(float)))
    return np.exp(pipe.predict(x_test))


def validation_for_crop(data: pd.DataFrame):
    years = sorted(data["year"].unique())
    if len(years) < 12:
        raise ValueError(
            f"Only {len(years)} matched years are available for this crop. "
            "At least 12 years are recommended for a meaningful chronological back-test."
        )
    predictions = []
    for test_year in years[8:]:
        train = data[data.year < test_year]
        test = data[data.year == test_year].copy()
        if train.year.nunique() < 8 or test.empty:
            continue
        # Future-weather leakage is avoided: only training-period weather normals
        # are used to predict a held-out year.
        test_for_weather = test.copy()
        for district in test.district.unique():
            past_weather = data[(data.district == district) & (data.year < test_year)]
            normals = past_weather.sort_values("year").tail(10)[FEATURES].mean()
            mask = test_for_weather.district.eq(district)
            for feature in FEATURES:
                test_for_weather.loc[mask, feature] = float(normals[feature])
        for use_weather, label in [(False, "District + trend"), (True, "Weather Ridge")]:
            pred = fit_predict(train, test_for_weather, use_weather)
            for i, (_, row) in enumerate(test.iterrows()):
                predictions.append({
                    "year": int(row.year), "district": row.district,
                    "actual": float(row.kg_ha), "predicted": float(pred[i]),
                    "model": label
                })
    cv = pd.DataFrame(predictions)
    if cv.empty:
        raise ValueError("Chronological validation could not be completed.")
    metrics = []
    for label, part in cv.groupby("model"):
        err = part.predicted.to_numpy() - part.actual.to_numpy()
        metrics.append({
            "Model": label,
            "MAE (kg/ha)": mean_absolute_error(part.actual, part.predicted),
            "RMSE (kg/ha)": mean_squared_error(part.actual, part.predicted) ** 0.5,
            "MAPE (%)": float(np.mean(np.abs(err) / np.maximum(part.actual, 1)) * 100),
            "R²": r2_score(part.actual, part.predicted) if len(part) > 1 else np.nan,
            "Test records": len(part),
        })
    ranking = pd.DataFrame(metrics).sort_values("MAE (kg/ha)").reset_index(drop=True)
    chosen = str(ranking.iloc[0]["Model"])
    chosen_cv = cv[cv.model == chosen].copy()
    residuals = chosen_cv.actual.to_numpy() - chosen_cv.predicted.to_numpy()
    return chosen, ranking, chosen_cv, residuals


def future_weather_normals(weather: pd.DataFrame, district: str, target_year: int) -> dict:
    past = weather[(weather.district == district) & (weather.year < target_year)]
    if past.empty:
        raise ValueError(f"No historical weather is available for {district}.")
    # Last 10 complete seasons, with no future weather invented.
    return past.sort_values("year").tail(10)[FEATURES].mean().to_dict()


def forecast_crop(data: pd.DataFrame, weather: pd.DataFrame, crop: str):
    chosen, ranking, cv, residuals = validation_for_crop(data)
    use_weather = chosen == "Weather Ridge"
    x = design_matrix(data, use_weather)
    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("ridge", Ridge(alpha=12.0)),
    ])
    pipe.fit(x, np.log(data.kg_ha.astype(float)))
    rows = []
    latest_year = int(data.year.max())
    for district in DISTRICTS:
        district_rows = data[data.district == district]
        if district_rows.empty:
            continue
        for year in range(2026, 2029):
            normals = future_weather_normals(weather, district, year)
            row = pd.DataFrame([{
                "district": district, "year": year, **normals
            }])
            row_x = design_matrix(row, use_weather).reindex(columns=x.columns, fill_value=0)
            point = float(np.exp(pipe.predict(row_x)[0]))
            # Empirical 90% interval from held-out residuals. Not a guarantee.
            lo_err, hi_err = np.quantile(residuals, [0.05, 0.95]) if len(residuals) else (-np.nan, np.nan)
            lower = max(0.0, point - max(0.0, -lo_err))
            upper = point + max(0.0, hi_err)
            rows.append({
                "crop": crop, "district": district, "year": year,
                "yield_kg_ha": point, "lower_90": lower, "upper_90": upper,
                "model": chosen, "weather_basis": "Latest 10 complete NASA POWER seasons",
                "last_actual_year": latest_year,
            })
    return pd.DataFrame(rows), chosen, ranking, cv


# -------------------- SIDEBAR --------------------
with st.sidebar:
    st.markdown("### Prediction settings")
    selected_crop = st.selectbox("Crop", CROPS)
    selected_district = st.selectbox("District", DISTRICTS)
    forecast_year = st.selectbox("Forecast year", [2026, 2027, 2028], index=0)
    area_ha = st.number_input("Cultivated area (hectares)", min_value=0.01, value=1.0, step=0.5)
    st.divider()
    st.caption("Weather is retrieved automatically from NASA POWER. No weather CSV upload is required.")
    yield_unit = st.selectbox("Yield unit in historical report.xls", ["t/ha", "kg/ha"], index=0)
    season_choice = st.selectbox("Season in historical report.xls", ["Kharif", "Total"], index=0)
    refresh = st.button("Refresh NASA weather data", use_container_width=True)

if refresh:
    nasa_weather.clear()
    st.rerun()

if not REPORT_FILE.exists():
    st.error(
        "Historical yield file not found. Place your existing district-wise report.xls here: "
        f"`{REPORT_FILE.relative_to(ROOT)}`. The app downloads weather automatically; "
        "the historical crop report is required to train and validate the model."
    )
    st.stop()

try:
    report_signature = (REPORT_FILE.stat().st_mtime_ns, REPORT_FILE.stat().st_size)
    @st.cache_data(show_spinner="Reading historical crop-yield observations…")
    def load_yields(signature, unit, season):
        return parse_official_report(REPORT_FILE.read_bytes(), unit, season)
    historical_yields = load_yields(report_signature, yield_unit, season_choice)
    # Official 2025-26 district-level advance estimates are appended as observed
    # source records; they are not generated by the ML model.
    latest_yields = pd.DataFrame(OFFICIAL_2025_26)
    yields = pd.concat([historical_yields, latest_yields], ignore_index=True)
    yields = yields.drop_duplicates(["district", "crop", "year"], keep="last")
    weather_frames = []
    for d in DISTRICTS:
        weather_frames.append(nasa_weather(d, 1998, 2025))
    weather_data = pd.concat(weather_frames, ignore_index=True)
    training_all = build_training_data(yields, weather_data)
except Exception as exc:
    st.error(f"Data preparation failed: {exc}")
    st.info("Check your internet connection, NASA POWER availability, and the report.xls layout.")
    st.stop()

crop_data = training_all[training_all.crop == selected_crop].copy()
district_data = crop_data[crop_data.district == selected_district].sort_values("year")
if district_data.year.nunique() < 8:
    st.error("There are too few matched crop/weather seasons for this selection.")
    st.stop()

try:
    forecast_table, selected_model, model_ranking, cv_predictions = forecast_crop(
        crop_data, weather_data, selected_crop
    )
except Exception as exc:
    st.error(f"Model validation/training failed: {exc}")
    st.stop()

chosen_row = forecast_table[
    (forecast_table.district == selected_district) &
    (forecast_table.year == forecast_year)
].iloc[0]
pred_yield = float(chosen_row.yield_kg_ha)
production_tonnes = pred_yield * area_ha / 1000.0

# -------------------- MAIN OUTPUT --------------------
st.markdown("### Yield forecast")
m1, m2, m3 = st.columns(3)
m1.metric("Estimated yield", f"{pred_yield:,.0f} kg/ha")
m2.metric("Estimated production", f"{production_tonnes:,.2f} tonnes")
m3.metric("Forecast year", str(forecast_year))
st.caption(
    f"{selected_crop} · {selected_district} · Model selected by chronological validation: "
    f"{selected_model}. Future weather is represented by recent 10-season district normals."
)

left, right = st.columns([1.5, 1])
with left:
    st.markdown("### Historical yield and future outlook")
    history = district_data[["year", "kg_ha", "source_status"]].copy()
    history["series"] = "Observed / published yield"
    future = forecast_table[forecast_table.district == selected_district].copy()
    future["kg_ha"] = future["yield_kg_ha"]
    future["series"] = "Forecast scenario"
    future = future[["year", "kg_ha", "series"]]
    chart_data = pd.concat([
        history[["year", "kg_ha", "series"]], future
    ], ignore_index=True)
    chart = alt.Chart(chart_data).mark_line(point=True).encode(
        x=alt.X("year:O", title="Agricultural year"),
        y=alt.Y("kg_ha:Q", title="Yield (kg/ha)", scale=alt.Scale(zero=False)),
        color=alt.Color("series:N", title="", scale=alt.Scale(
            domain=["Observed / published yield", "Forecast scenario"],
            range=["#315C9B", "#D19A43"]
        )),
        strokeDash=alt.StrokeDash("series:N", legend=None),
        tooltip=["year:O", "series:N", alt.Tooltip("kg_ha:Q", format=",.0f")]
    ).properties(height=340)
    st.altair_chart(chart, use_container_width=True)
with right:
    st.markdown("### Forecast range")
    st.metric("90% empirical interval", f"{chosen_row.lower_90:,.0f} – {chosen_row.upper_90:,.0f} kg/ha")
    st.markdown(
        '<div class="section-note">This range is based on historical back-test errors. '
        'It is an empirical uncertainty range, not a guarantee.</div>',
        unsafe_allow_html=True
    )
    st.markdown("### Latest published actual")
    latest_actual = district_data[district_data.year == 2025]
    if not latest_actual.empty:
        latest_val = float(latest_actual.iloc[-1].kg_ha)
        st.metric("2025–26 advance estimate", f"{latest_val:,.0f} kg/ha")
        st.caption("Source: Maharashtra Agriculture Department, district-wise APY 2025–26.")
    else:
        st.caption("No 2025–26 published value is available for this crop/district selection.")

st.markdown("### Forecast for all three districts")
all_districts = forecast_table[forecast_table.year == forecast_year].copy()
all_districts["Estimated production (tonnes)"] = all_districts.yield_kg_ha * area_ha / 1000
st.dataframe(
    all_districts[["district", "year", "yield_kg_ha", "lower_90", "upper_90", "Estimated production (tonnes)"]]
    .rename(columns={
        "district": "District", "year": "Year", "yield_kg_ha": "Estimated yield (kg/ha)",
        "lower_90": "Lower 90% (kg/ha)", "upper_90": "Upper 90% (kg/ha)"
    }).round(1),
    hide_index=True, use_container_width=True
)

with st.expander("Weather parameters used"):
    normals = future_weather_normals(weather_data, selected_district, forecast_year)
    weather_table = pd.DataFrame([
        {"Weather parameter": FEATURE_LABELS[k][0], "Value": normals[k], "Unit": FEATURE_LABELS[k][1]}
        for k in FEATURES
    ])
    st.dataframe(weather_table, hide_index=True, use_container_width=True)

with st.expander("Model validation"):
    st.write("Chronological expanding-window validation: each test year is predicted using earlier years only.")
    st.dataframe(model_ranking.round(2), hide_index=True, use_container_width=True)
    st.caption("The app selects the model with the lowest pooled MAE. If the weather model does not improve on the district + trend baseline, the baseline is selected.")

with st.expander("Data sources and methodology"):
    st.markdown(
        f"- **Historical yield:** existing district APY workbook (`report.xls`) in `Fieldnote/data/`.\n"
        f"- **Latest district yield:** Maharashtra Agriculture Department, Final Advance Estimates 2025–26. "
        f"[Open official PDF]({OFFICIAL_URL}).\n"
        f"- **Weather:** NASA POWER Daily API, June–September daily observations. "
        f"[NASA POWER API documentation]({NASA_DOC_URL}).\n"
        "- **Eight weather features:** mean maximum/minimum temperature, mean temperature range, "
        "mean solar radiation, total rainfall, rainfall standard deviation, rainy days and longest dry spell.\n"
        "- **Forecasting:** chronological model comparison between district + trend and weather Ridge regression.\n"
        "- **2026–2028:** estimates using recent district weather normals because future monsoon weather is not yet observed."
    )

# Export the three-district outlook and selected historical observations.
export = forecast_table.copy()
export["area_ha"] = area_ha
export["estimated_production_tonnes"] = export.yield_kg_ha * area_ha / 1000
st.download_button(
    "Download 2026–2028 forecast CSV",
    data=export.to_csv(index=False).encode("utf-8"),
    file_name=f"fieldnote_{selected_crop.lower()}_forecast_2026_2028.csv",
    mime="text/csv",
)
st.caption(
    "Important: the 2025–26 district values are official final advance estimates. "
    "The 2026–2028 values are model-based scenarios, not actual results or guaranteed farm yields."
)
