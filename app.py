# WATERPOINT | Infrastructure & Field Operations
# 1. Imports and page configuration
from pathlib import Path
import warnings
import hashlib
import inspect
from html import escape, unescape

import folium
from folium.plugins import FastMarkerCluster
from streamlit_folium import st_folium
import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="WaterPoint | Field Operations", page_icon="💧",
                   layout="wide", initial_sidebar_state="expanded")
HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "model.joblib"
DATA_PATH = HERE / "data" / "water_points_clean.csv"

# 2. Visual styling (no separate config.toml required)
SLATE, BLUE, OLIVE = "#304C58", "#547D8E", "#828E60"
CREAM, IVORY, BORDER = "#F5F3E9", "#FFFEFA", "#D7DACE"
INSPECT, MONITOR, MUTED = "#B3614D", "#828E60", "#52645B"
AMBER, GREY = "#BD954D", "#899694"
st.markdown(f"""
<style>
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
    background-color: {CREAM}; color: {SLATE}; color-scheme: light;
}}
[data-testid="stHeader"] {{background-color: {CREAM}; color: {SLATE};}}
/* Keep the sidebar toggle readable in both open and collapsed states. */
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"], [data-testid="stSidebarCollapseButton"] {{
    color: {SLATE} !important; background-color: #E7E9DD !important;
    border-radius: 6px;
}}
[data-testid="stExpandSidebarButton"] *, [data-testid="stSidebarCollapsedControl"] *,
[data-testid="collapsedControl"] *, [data-testid="stSidebarCollapseButton"] *,
[data-testid="stHeader"] button, [data-testid="stHeader"] button svg {{
    color: {SLATE} !important; opacity: 1 !important;
}}
[data-testid="stExpandSidebarButton"] svg, [data-testid="stSidebarCollapsedControl"] svg,
[data-testid="collapsedControl"] svg, [data-testid="stSidebarCollapseButton"] svg {{
    fill: currentColor !important;
}}
[data-testid="stSidebar"] {{background-color: #E7E9DD; color: {SLATE};}}
.stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp p, .stApp label, .stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stCaptionContainer"] p,
.stApp [data-testid="stMarkdownContainer"] li,
.stApp [data-testid="stMetricLabel"], .stApp [data-testid="stMetricValue"],
.stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stExpander"] summary,
.stApp [role="radiogroup"] label {{color: {SLATE} !important;}}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {{color: {SLATE};}}
[data-baseweb="select"] > div, [data-baseweb="input"],
[data-baseweb="base-input"], [data-baseweb="select"] input,
[data-baseweb="select"] [role="combobox"] {{
    background-color: {IVORY} !important; color: {SLATE} !important;
}}
[data-baseweb="select"] span, [data-baseweb="select"] svg,
[data-baseweb="input"] input, [data-baseweb="input"] svg {{
    color: {SLATE} !important; fill: currentColor;
}}
[data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"],
[role="option"] {{background-color: {IVORY} !important; color: {SLATE} !important;}}
[role="option"]:hover {{background-color: #E7E9DD !important;}}
[role="option"] * {{color: {SLATE} !important;}}
[data-baseweb="tag"] {{background-color: #D8E3DD !important; color: {SLATE} !important;}}
.stButton button {{background: {IVORY}; color: {SLATE}; border-color: {BORDER};}}
.stButton button:hover {{border-color: {BLUE}; color: {SLATE};}}
.stButton button[kind="primary"], .stButton button[data-testid="stBaseButton-primary"] {{background: {BLUE} !important; border-color: {BLUE} !important; color: white !important;}}
.stButton button[kind="primary"] p, .stButton button[data-testid="stBaseButton-primary"] p {{color: white !important;}}
[data-testid="stSidebar"] .stButton button {{justify-content: flex-start;}}
[data-testid="stSidebar"] .stButton button p {{text-align: left;}}
[data-testid="stSlider"] [data-testid="stMarkdownContainer"] p, [data-testid="stSlider"] [data-baseweb="slider"] div {{color: {SLATE};}}
[data-testid="stDateInput"] input, [data-testid="stTextInput"] input {{background: {IVORY} !important; color: {SLATE} !important;}}
.stApp input::placeholder {{color: #65736C !important; opacity:1;}}
[data-testid="stExpander"] summary svg, [data-testid="stSidebar"] svg {{color: {SLATE};}}
.stApp a {{color: #365F72;}}
[data-testid="stMetric"] * {{color: {SLATE} !important;}}
.wp-brand {{font-size:1.65rem; font-weight:750; color:{SLATE}; line-height:1.2;}}
.wp-panel {{background:{IVORY}; border:1px solid {BORDER}; border-radius:8px; padding:16px; color:{SLATE};}}
.wp-legend {{font-size:.83rem; color:{MUTED}; margin:.3rem 0 .8rem; display:flex; flex-wrap:wrap; gap:12px;}}
.wp-legend i {{display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:4px;}}
[data-testid="stMetric"] {{background-color: {IVORY}; border: 1px solid {BORDER};
    border-radius: 10px; padding: 15px;}}
[data-testid="stMetricValue"] {{color: {SLATE} !important;}}
[data-testid="stExpander"] details {{background-color: {IVORY}; border-color: {BORDER};}}
.block-container {{padding-top: 4rem; padding-bottom: 3rem;}}
.wp-eyebrow {{font-size: .76rem; font-weight: 700; letter-spacing: .12em; color: #50683B;}}
.wp-action {{background: {IVORY}; border: 1px solid {BORDER}; border-left: 5px solid {BLUE};
    border-radius: 8px; padding: 1rem; color: {SLATE};}}
.wp-action strong {{font-size: 1.12rem;}}
</style>
""", unsafe_allow_html=True)

# 3. Load the saved model and original display values
@st.cache_resource(show_spinner=False)
def load_model(version):
    # Only load this trusted project artifact, never an untrusted joblib file.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        saved = joblib.load(MODEL_PATH)
    if saved["sklearn_version"] != sklearn.__version__:
        raise ValueError(f"Model requires scikit-learn {saved['sklearn_version']}; "
                         f"this environment uses {sklearn.__version__}.")
    return saved

@st.cache_data(show_spinner=False)
def load_data(version):
    data = pd.read_csv(DATA_PATH, low_memory=False, dtype={"#wpdx_id": str})
    if data["#wpdx_id"].isna().any() or not data["#wpdx_id"].is_unique:
        raise ValueError("Dashboard data needs a unique, non-missing WPDx ID for each row.")
    required = {"#wpdx_id", "#clean_country_name", "#clean_adm1", "#clean_adm2",
                "#water_source_category", "#water_tech_category", "#management_clean",
                "#water_tech_clean", "#water_source_clean", "#report_date", "#status_clean",
                "local_population_1km", "#lat_deg", "#lon_deg"}
    absent = required - set(data.columns)
    if absent:
        raise ValueError("Missing dashboard columns: " + ", ".join(sorted(absent)))
    return data

try:
    model_version = MODEL_PATH.stat().st_mtime_ns
    data_version = DATA_PATH.stat().st_mtime_ns
    bundle = load_model(model_version)
    df = load_data(data_version)
except Exception as exc:
    st.error(f"Could not load the model or dashboard data: {exc}")
    st.stop()

numeric_features = bundle["numeric_features"]
categorical_features = bundle["categorical_features"]
model_features = numeric_features + categorical_features
missing_columns = set(model_features) - set(df.columns)
if missing_columns:
    st.error("Dashboard data is missing model features: " + ", ".join(sorted(missing_columns)))
    st.stop()

# 4. Reproduce saved preprocessing on a copy, not on the display data
# Reject values outside the training support; do not silently clip them.
def numeric_input(series, col):
    if col == "is_urban":
        series = series.replace({"True": 1, "False": 0, "true": 1, "false": 0})
    return pd.to_numeric(series, errors="coerce").astype(float)


def supported_rows(data, saved):
    valid = pd.Series(True, index=data.index)
    for col in saved["numeric_features"]:
        values = numeric_input(data[col], col)
        limits = saved["numeric_ranges"][col]
        median = saved["numeric_medians"][col]
        valid &= ((data[col].isna() & np.isfinite(median)) |
                  (values.notna() & np.isfinite(values) &
                   values.between(limits["min"], limits["max"])))
    for col in saved["categorical_features"]:
        values = data[col].fillna(saved["categorical_fill"])
        valid &= values.isin(saved["categories"][col])
    valid &= data["#clean_country_name"].isin(saved["thresholds"])
    return valid


def predict_probability(data, saved):
    X = data[saved["numeric_features"] + saved["categorical_features"]].copy()
    for col in saved["numeric_features"]:
        X[col] = numeric_input(X[col], col).fillna(saved["numeric_medians"][col])
    for col in saved["categorical_features"]:
        X[col] = X[col].fillna(saved["categorical_fill"])
    X = pd.get_dummies(X, columns=saved["categorical_features"], dtype=int)
    X = X.reindex(columns=saved["encoded_columns"], fill_value=0)
    X[saved["numeric_features"]] = saved["scaler"].transform(X[saved["numeric_features"]])
    positive = list(saved["model"].classes_).index(1)
    return saved["model"].predict_proba(X)[:, positive]


# Cache the probabilities once; filtering and thresholds never retrain the model.
# Score in batches to avoid building a large encoded matrix all at once.
@st.cache_data(show_spinner="Preparing water point assessments…")
def score_water_points(data_version, model_version):
    data = load_data(data_version)
    saved = load_model(model_version)
    supported = supported_rows(data, saved)
    scores = pd.Series(np.nan, index=data.index, dtype=float)
    eligible = data.loc[supported]
    for start in range(0, len(eligible), 5000):
        batch = eligible.iloc[start:start + 5000]
        scores.loc[batch.index] = predict_probability(batch, saved)
    return scores

# 5. State and display helpers
if "thresholds" not in st.session_state:
    st.session_state["thresholds"] = bundle["thresholds"].copy()
if "fp_cost" not in st.session_state:
    st.session_state["fp_cost"] = bundle["fp_cost"]
if "fn_cost" not in st.session_state:
    st.session_state["fn_cost"] = bundle["fn_cost"]


def format_value(value):
    if pd.isna(value):
        return "Not reported"
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return "Not reported"
        return f"{value:,.2f}".rstrip("0").rstrip(".")
    return str(value)


def label(col):
    return col.replace("#", "").replace("_", " ").title()


def pct(value):
    return f"{value:.1%}" if pd.notna(value) else "Unavailable"


# 6. Shared navigation, filters and thresholds
# These functions are reused by the future Inspection Strategy page.
PAGES = ["Inspection Overview", "Inspection Strategy", "Model Performance", "Data & Limitations"]
COUNTRY = "#clean_country_name"
ID = "#wpdx_id"
PROB = "predicted_probability"
FLAG = "Prioritize inspection"
NOT_FLAG = "Not prioritized"
UNAVAILABLE = "Not assessable"
COUNTRIES = sorted(bundle["thresholds"])


def set_page(name):
    st.session_state["page"] = name


def render_navigation():
    st.session_state.setdefault("page", PAGES[0])
    with st.sidebar:
        st.markdown('''<div style="display:flex;align-items:center;gap:10px;">
        <svg width="37" height="42" viewBox="0 0 60 65" aria-hidden="true">
        <path d="M30 3 C24 18 9 30 9 42 A21 21 0 0 0 51 42 C51 30 36 18 30 3Z" fill="#547D8E"/>
        <path d="M10 42 Q22 29 33 43 T50 40 L48 51 Q30 69 13 51Z" fill="#828E60"/>
        <path d="M14 41 Q23 32 33 42 T48 40" stroke="#F5F3E9" stroke-width="3" fill="none"/>
        </svg><div><div class="wp-brand">WaterPoint</div>
        <div style="font-size:11px;color:#52645B;letter-spacing:1px;">FIELD OPERATIONS</div></div></div>''', unsafe_allow_html=True)
        st.caption("Infrastructure & Field Operations")
        for name in PAGES:
            st.button(name, key="nav_" + name, use_container_width=True,
                      type="primary" if name == st.session_state["page"] else "secondary",
                      on_click=set_page, args=(name,))
        st.divider()
    return st.session_state["page"]


def update_threshold(country, widget_key):
    # Store canonical thresholds as probabilities, independently of any page widgets.
    st.session_state["thresholds"][country] = st.session_state[widget_key] / 100


def reset_thresholds():
    st.session_state["thresholds"] = bundle["thresholds"].copy()
    for country in COUNTRIES:
        st.session_state[f"threshold_pct_{country}"] = round(100 * bundle["thresholds"][country])


def render_threshold_controls():
    st.markdown("**Inspection thresholds**")
    st.caption("Flag a point when its probability meets or exceeds its country's cutoff.")
    for country in COUNTRIES:
        key = f"threshold_pct_{country}"
        st.session_state[key] = round(100 * st.session_state["thresholds"][country])
        st.slider(country, 0, 100, step=5, format="%d%%", key=key,
                  on_change=update_threshold, args=(country, key))
    st.button("Restore model thresholds", on_click=reset_thresholds,
              key="reset_thresholds", use_container_width=True)


def render_threshold_summary():
    st.markdown("**Current inspection thresholds**")
    cols = st.columns(len(COUNTRIES))
    for slot, country in zip(cols, COUNTRIES):
        slot.metric(country, f"{st.session_state['thresholds'][country]:.0%}")


def classify_priorities(data, thresholds):
    # Only probabilities and country cutoffs determine the operational recommendation.
    out = data.copy()
    out["threshold"] = out[COUNTRY].map(thresholds)
    out["priority"] = np.where(out[PROB].isna() | out["threshold"].isna(), UNAVAILABLE,
                      np.where(out[PROB] >= out["threshold"], FLAG, NOT_FLAG))
    return out


def reset_filters():
    for k in list(st.session_state):
        if k.startswith("filter_"):
            del st.session_state[k]
    clear_selection()
    st.session_state["point_search"] = ""


def category_filter(data, field, title, multiple=False):
    # Include missing values as an explicit filter choice without changing the data.
    values = data[field].fillna("Not reported").astype(str)
    choices = sorted(values.unique().tolist())
    key = "filter_" + field
    if multiple:
        previous = st.session_state.get(key, [])
        retained = [x for x in previous if x in choices]
        if previous != retained:
            st.session_state[key] = retained
        selected = st.multiselect(title, choices, key=key)
        return data.loc[values.isin(selected)] if selected else data
    if st.session_state.get(key, "All") not in ["All"] + choices:
        st.session_state[key] = "All"
    selected = st.selectbox(title, ["All"] + choices, key=key)
    return data.loc[values.eq(selected)] if selected != "All" else data


def render_filters(data):
    with st.sidebar:
        st.header("Filters")
        st.button("Reset filters", on_click=reset_filters, use_container_width=True)
        st.markdown("**Geography**")
        for field, title in [(COUNTRY, "Country"), ("#clean_adm1", "Region"), ("#clean_adm2", "District")]:
            data = category_filter(data, field, title)
        st.markdown("**Infrastructure**")
        for field, title in [("#water_source_category", "Water source"), ("#water_tech_clean", "Water technology"), ("#management_clean", "Management")]:
            data = category_filter(data, field, title, multiple=True)
        with st.expander("Report date & local population"):
            dates = pd.to_datetime(df["#report_date"], errors="coerce", utc=True, format="mixed").dt.date
            if dates.notna().any():
                date_min, date_max = dates.dropna().min(), dates.dropna().max()
                use_dates = st.checkbox("Limit report dates", key="filter_dates_enabled")
                if use_dates:
                    chosen = st.date_input("Report date range", (date_min, date_max),
                                           min_value=date_min, max_value=date_max, key="filter_dates")
                    if len(chosen) == 2:
                        observed = pd.to_datetime(data["#report_date"], errors="coerce", utc=True, format="mixed").dt.date
                        data = data.loc[observed.notna() & observed.between(*chosen)]
                    else:
                        st.caption("Select both dates to apply this filter.")
            pop = pd.to_numeric(df["local_population_1km"], errors="coerce")
            pop = pop[np.isfinite(pop)]
            if not pop.empty:
                pmin, pmax = int(np.floor(pop.min())), int(np.ceil(pop.max()))
                use_pop = st.checkbox("Limit local population", key="filter_population_enabled")
                if use_pop:
                    lo = st.number_input("Minimum population", pmin, pmax, pmin, key="filter_pop_min")
                    hi = st.number_input("Maximum population", pmin, pmax, pmax, key="filter_pop_max")
                    if lo <= hi:
                        values = pd.to_numeric(data["local_population_1km"], errors="coerce")
                        data = data.loc[values.between(lo, hi)]
                    else:
                        st.caption("Minimum must be no greater than maximum.")
                        data = data.iloc[0:0]
        st.divider()
        # Slider callbacks update the shared thresholds before this rerun.
        # Classify before the widgets so thresholds can sit at the bottom.
        data = classify_priorities(data, st.session_state["thresholds"])
        data = category_filter(data, "priority", "Model Inspection Recommendation", multiple=True)
        # Visual priority bands match the map; the inspection action remains threshold-based.
        data = data.assign(predicted_priority=data[PROB].map(predicted_priority))
        data = category_filter(data, "predicted_priority", "Predicted priority", multiple=True)
        data = category_filter(data, "#status_clean", "Last reported functionality", multiple=True)
        st.caption(f"{len(data):,} water points match your filters.")
        st.divider()
        render_threshold_controls()
    return data


# 7. Report-date and geographic helpers
def date_text(value):
    date = pd.to_datetime(value, errors="coerce", utc=True)
    return date.strftime("%b %d, %Y") if pd.notna(date) else "Not reported"


def fingerprint(values):
    # A stable key prevents an old map or table click from selecting the wrong record.
    return hashlib.sha256(pd.util.hash_pandas_object(values, index=False).values.tobytes()).hexdigest()[:16]


# Fixed visual bands, independent of country-specific action thresholds.
# Grey represents missing/unsupported predictions, not a fourth risk band.
def predicted_priority(p):
    if pd.isna(p):
        return "Not assessable"
    if p < .30:
        return "Low (below 30%)"
    if p < .67:
        return "Moderate (30% to below 67%)"
    return "High (67% or higher)"


def predicted_color(p):
    return {"Not assessable": GREY, "Low (below 30%)": MONITOR,
            "Moderate (30% to below 67%)": AMBER,
            "High (67% or higher)": INSPECT}[predicted_priority(p)]


HISTORICAL_COLORS = {"Functional": MONITOR, "Functional, needs repair": AMBER,
                     "Non-Functional": INSPECT, "Non-Functional, dry season": INSPECT}

# Folium's fast cluster builds all markers in the browser, rather than creating
# 78,000 Python Marker objects. A neutral cluster number is a count, not a risk score.
MARKER_CALLBACK = """function(row) {
    const icon = L.divIcon({className:'wp-dot', iconSize:[12,12], iconAnchor:[6,6],
        html:'<span style="display:block;width:12px;height:12px;border:1.5px solid white;'
             +'border-radius:50%;background:'+row[2]+';box-shadow:0 0 2px #304C58;"></span>'});
    const marker = L.marker([row[0],row[1]], {icon:icon});
    marker.bindTooltip(row[3], {direction:'top'});
    return marker;
}"""
CLUSTER_ICON = """function(cluster) {
    const n = cluster.getChildCount();
    return L.divIcon({className:'wp-cluster', iconSize:[40,40],
        html:'<div style="background:#547D8E;color:#fff;border:3px solid #d0dbd9;'
            +'border-radius:50%;width:40px;height:40px;display:flex;align-items:center;'
            +'justify-content:center;font-size:11px;font-weight:bold;">'+n+'</div>'});
}"""


def build_map(data, mode, selected_id=None, focus_zoom=16):
    lat = pd.to_numeric(data["#lat_deg"], errors="coerce")
    lon = pd.to_numeric(data["#lon_deg"], errors="coerce")
    valid = lat.between(-90, 90) & lon.between(-180, 180)
    points = data.loc[valid].copy()
    points["#lat_deg"], points["#lon_deg"] = lat.loc[valid], lon.loc[valid]
    m = folium.Map(location=[-2.0, 34.5], zoom_start=5, tiles="OpenStreetMap", control_scale=True)
    if points.empty:
        return m, points
    if mode == "Predicted probability":
        colors = points[PROB].map(predicted_color)
        details = points[PROB].map(pct)
    else:
        colors = points["#status_clean"].map(HISTORICAL_COLORS).fillna(GREY)
        details = points["#status_clean"].map(format_value)
    # Use a plain ID as the first line of the tooltip; the event returns that text.
    tooltips = [escape(str(i)) + " | " + escape(str(d)) for i, d in zip(points[ID], details)]
    payload = [[float(a), float(b), c, t] for a,b,c,t in zip(points["#lat_deg"], points["#lon_deg"], colors, tooltips)]
    FastMarkerCluster(payload, callback=MARKER_CALLBACK, icon_create_function=CLUSTER_ICON,
                      max_cluster_radius=50, remove_outside_visible_bounds=True,
                      spiderfy_on_max_zoom=True, show_coverage_on_hover=False).add_to(m)
    # Draw an outlined selected marker above the clusters, retaining its risk/status color.
    selected = points.loc[points[ID].eq(selected_id)] if selected_id is not None else points.iloc[0:0]
    if not selected.empty:
        row = selected.iloc[0]
        location = [float(row["#lat_deg"]), float(row["#lon_deg"])]
        color = predicted_color(row[PROB]) if mode == "Predicted probability" else HISTORICAL_COLORS.get(row["#status_clean"], GREY)
        detail = pct(row[PROB]) if mode == "Predicted probability" else format_value(row["#status_clean"])
        tooltip = escape(str(row[ID])) + " | " + escape(detail)
        popup = (f"<strong>{escape(str(row[ID]))}</strong><br>"
                 f"{escape(mode)}: {escape(detail)}")
        folium.Marker(location, tooltip=tooltip,
                      icon=folium.DivIcon(icon_size=(22,22), icon_anchor=(11,11),
                          html=f'<div style="width:22px;height:22px;background:{color};border:3px solid {SLATE};border-radius:50%;box-shadow:0 0 0 2px white;"></div>'),
                      popup=folium.Popup(popup, show=True, max_width=250),
                      z_index_offset=1000).add_to(m)
        m.location = location
        m.options["zoom"] = focus_zoom
    elif len(points) == 1:
        m.location = [float(points.iloc[0]["#lat_deg"]), float(points.iloc[0]["#lon_deg"])]
        m.options["zoom"] = 13
    else:
        m.fit_bounds([[float(points["#lat_deg"].min()), float(points["#lon_deg"].min())],
                      [float(points["#lat_deg"].max()), float(points["#lon_deg"].max())]], max_zoom=12, padding=(15,15))
    return m, points


def set_map_mode(mode):
    st.session_state["map_mode"] = mode


def render_map(data):
    st.subheader("Water point map")
    st.session_state.setdefault("map_mode", "Predicted probability")
    mode = st.session_state["map_mode"]
    a, b = st.columns(2)
    for slot, name in zip((a,b), ("Predicted probability", "Historical functionality")):
        slot.button(name, key="map_mode_" + name, type="primary" if mode == name else "secondary",
                    on_click=set_map_mode, args=(name,), use_container_width=True)
    if mode == "Predicted probability":
        st.caption("Model-estimated probability of Non-Functionality; not a confirmed current outage. Colors show probability ranges, not inspection decisions. Recommendations use country-specific thresholds.")
        st.markdown(f'<div class="wp-legend"><span><i style="background:{MONITOR}"></i>Below 30%</span><span><i style="background:{AMBER}"></i>30% to below 67%</span><span><i style="background:{INSPECT}"></i>67% or higher</span><span><i style="background:{GREY}"></i>Not assessable</span></div>', unsafe_allow_html=True)
    else:
        st.caption("Actual condition at the latest recorded visit, not necessarily the condition today.")
        st.markdown(f'<div class="wp-legend"><span><i style="background:{MONITOR}"></i>Functional</span><span><i style="background:{AMBER}"></i>Functional, needs repair</span><span><i style="background:{INSPECT}"></i>Non-functional (including dry season)</span><span><i style="background:{GREY}"></i>Other / not reported</span></div>', unsafe_allow_html=True)
    m, points = build_map(data, mode, st.session_state.get("selected_id"),
                          st.session_state.get("focus_zoom", 16))
    if points.empty:
        st.info("No water points with valid coordinates match the filters.")
        return
    # Rebuild only when the filtered data, mode or shared selection changes.
    key = ("water_map_" + mode + fingerprint(points[[ID, "#lat_deg", "#lon_deg", PROB, "#status_clean"]])
           + "_" + str(st.session_state.get("map_revision", 0)))
    event = st_folium(m, key=key, height=420, use_container_width=True,
                      returned_objects=["last_object_clicked_tooltip", "last_object_clicked_count", "last_object_clicked", "zoom"])
    tooltip = event.get("last_object_clicked_tooltip")
    event_token = (key, event.get("last_object_clicked_count"), tooltip)
    if tooltip and event_token != st.session_state.get("last_map_event"):
        st.session_state["last_map_event"] = event_token
        point_id = unescape(str(tooltip)).split(" | ", 1)[0].strip()
        if point_id in set(points[ID]) and point_id != st.session_state.get("selected_id"):
            # A map click retains the current zoom; a table click zooms closer.
            select_point(point_id, source="map", zoom=event.get("zoom"))
            st.rerun()
    st.caption(f"{len(points):,} mapped points. Zoom into a cluster to select a point. Cluster labels are counts.")
    if len(points) != len(data):
        st.caption(f"{len(data)-len(points):,} records lack valid coordinates and remain available in the table.")


# 8. Ranked table and individual assessment

def make_ranked_table(ranked):
    return pd.DataFrame({
        "Water point ID": ranked[ID].astype(str),
        "Country": ranked[COUNTRY].map(format_value),
        "Region": ranked["#clean_adm1"].map(format_value),
        "Predicted probability": ranked[PROB],
        "Recommended action": ranked["priority"],
        "Latest report date": pd.to_datetime(ranked["#report_date"], errors="coerce", utc=True, format="mixed").dt.date,
        "Last reported functionality": ranked["#status_clean"].map(format_value),
        "Local population": pd.to_numeric(ranked["local_population_1km"], errors="coerce"),
        "Water technology": ranked["#water_tech_clean"].map(format_value)
    }).reset_index(drop=True)


def select_point(point_id, source, zoom=None):
    # One selected ID drives the map, assessment and detailed profile.
    if point_id == st.session_state.get("selected_id"):
        return
    st.session_state["selected_id"] = point_id
    st.session_state["focus_zoom"] = int(zoom) if source == "map" and isinstance(zoom, (int, float)) and np.isfinite(zoom) else 16
    st.session_state["map_revision"] = st.session_state.get("map_revision", 0) + 1
    # A fresh table widget can receive a default selection when the map drives it.
    if source == "map":
        st.session_state["selection_reset"] = st.session_state.get("selection_reset", 0) + 1


def clear_selection():
    st.session_state["selected_id"] = None
    st.session_state["map_revision"] = st.session_state.get("map_revision", 0) + 1
    st.session_state["selection_reset"] = st.session_state.get("selection_reset", 0) + 1


def search_changed():
    # A search narrows only the table. Keep a selected point in both profiles.
    st.session_state["selection_reset"] = st.session_state.get("selection_reset", 0) + 1


def render_ranked_table(data):
    st.subheader("Inspection priority list")
    st.caption("All matching records, ranked by model probability from highest to lowest. Select a row to assess it.")
    query = st.text_input("Search water point ID", placeholder="Enter all or part of a WPDx ID…",
                          key="point_search", on_change=search_changed).strip()
    ranked = data.sort_values([PROB, ID], ascending=[False, True], na_position="last")
    if query:
        ranked = ranked.loc[ranked[ID].str.contains(query, case=False, regex=False, na=False)]
    st.caption(f"{len(ranked):,} results. Search narrows the table; geographic filters control the map and overview.")
    if ranked.empty:
        st.info("No water point IDs match this search and the current filters.")
        return
    table = make_ranked_table(ranked)
    key = "ranked_" + fingerprint(table["Water point ID"]) + "_" + str(st.session_state.get("selection_reset", 0))
    selected = st.session_state.get("selected_id")
    match = table.index[table["Water point ID"].eq(selected)].tolist() if selected is not None else []
    # Streamlit 1.56+ supports programmatic selection. Older versions still
    # synchronize the profiles; show a text indicator instead of forcing a row.
    supports_default = "selection_default" in inspect.signature(st.dataframe).parameters
    options = {}
    if supports_default:
        options["selection_default"] = {"selection": {"rows": match[:1]}}
    if match:
        st.caption(f"Selected water point: {selected} · rank {match[0]+1:,} in these results.")
    elif selected is not None:
        st.caption(f"Selected water point: {selected} · outside the current ID search.")
    event = st.dataframe(table, key=key, hide_index=True, use_container_width=True, height=380,
                         on_select="rerun", selection_mode="single-row", **options,
                         column_config={
                             "Predicted probability": st.column_config.NumberColumn(format="percent", help="Blank means unsupported inputs; no prediction."),
                             "Latest report date": st.column_config.DateColumn(format="YYYY-MM-DD"),
                             "Local population": st.column_config.NumberColumn(format="%d", help="Population within 1 km; not estimated users of this water point.")})
    rows = tuple(event.selection.rows)
    event_token = (key, rows)
    previous = st.session_state.get("last_table_event")
    if event_token != previous:
        st.session_state["last_table_event"] = event_token
        # Empty state on a new table is not a user deselection (e.g. a map click,
        # a changed search or a filter). Never let it overwrite shared selection.
        if rows and 0 <= rows[0] < len(table):
            chosen = table.iloc[rows[0]]["Water point ID"]
            if chosen != selected:
                select_point(chosen, source="table")
                st.rerun()  # Map and assessment were rendered above the table.
        elif previous and previous[0] == key and previous[1]:
            clear_selection()
            st.rerun()


def year_text(value):
    if pd.isna(value):
        return "Not reported"
    cleaned = str(value).replace(",", "")
    try:
        year = float(cleaned)
        if np.isfinite(year) and year.is_integer():
            return str(int(year))
    except (TypeError, ValueError):
        pass
    return cleaned


def historical_score_text(value):
    # WPDx stores these scores as ratios (e.g. 1.4 = 140% pressure).
    number = pd.to_numeric(value, errors="coerce")
    return f"{number:.1%}" if pd.notna(number) and np.isfinite(number) else "Not reported"


def population_summary(data):
    population = pd.to_numeric(data["local_population_1km"], errors="coerce")
    population = population[np.isfinite(population) & population.ge(0)]
    probabilities = data[PROB].dropna()
    return (format_value(population.median()) if not population.empty else "Not reported",
            pct(probabilities.median()) if not probabilities.empty else "Unavailable",
            len(population))


# Report-aware business rules apply only to the two individual assessment views.
# They are not model outputs and are never used in ranking, map colors or evaluation.
def inspection_recommendation(row, today=None):
    today = pd.Timestamp.now(tz="UTC").normalize() if today is None else pd.to_datetime(today, utc=True).normalize()
    report = pd.to_datetime(row.get("#report_date"), errors="coerce", utc=True)
    status = row.get("#status_clean")
    valid_status = isinstance(status, str) and status in HISTORICAL_COLORS
    valid_date = pd.notna(report) and report.normalize() <= today
    probability, threshold = row.get(PROB), row.get("threshold")
    assessable = pd.notna(probability) and pd.notna(threshold)
    flagged = assessable and probability >= threshold
    recent = valid_date and report.normalize() >= today - pd.DateOffset(years=15)
    if not valid_date or not valid_status:
        note = "Report date or reported condition is missing, invalid or unrecognized. "
        if not assessable:
            return "Manual review", GREY, note + "No supported model prediction is available."
        action = "Prioritize inspection" if flagged else "Lower inspection priority"
        color = INSPECT if flagged else "#50683B"
        return action, color, note + "Recommendation uses the model probability and country threshold only."
    if status == "Non-Functional":
        if recent:
            return "Refer for repair assessment", INSPECT, "Non-functionality was reported within the past 15 years; refer for repair assessment regardless of predicted risk."
        return "Prioritize reassessment", AMBER, "The last non-functional report is more than 15 years old; verify whether the point has since been repaired."
    if status == "Functional, needs repair":
        note = "The last report documented a functioning point that needed repair."
        if not recent:
            note += " The report is over 15 years old; verify the maintenance need before acting."
        return "Maintenance assessment", AMBER, note
    if status == "Non-Functional, dry season":
        note = "The last report attributed non-functionality to the dry season. Reassess when water is expected."
        if not recent:
            note += " The report is over 15 years old."
        return "Seasonal monitoring", AMBER, note
    if recent:  # Functional within the past 15 years
        if not assessable:
            return "Manual review", GREY, "The point was reported functional within the past 15 years, but no supported model prediction is available."
        if flagged:
            return "Prioritize inspection", INSPECT, "Although the point was reported functional within the past 15 years, its predicted risk meets the country inspection threshold."
        return "Defer inspection", "#50683B", "The point was reported functional within the past 15 years and its predicted risk is below the country inspection threshold."
    if not assessable:
        return "Manual review", GREY, "The last functional report is more than 15 years old and no supported model prediction is available."
    if flagged:
        return "Prioritize reassessment", AMBER, "Predicted risk meets the country threshold and the last functional report is more than 15 years old."
    return "Lower inspection priority", "#50683B", "Predicted risk is below the country threshold; the last functional report is more than 15 years old."

def render_report_aware_action(row):
    action, color, reason = inspection_recommendation(row)
    st.markdown(f'<div class="wp-action" style="border-left-color:{color}"><div style="font-size:.75rem;font-weight:700;color:{MUTED};letter-spacing:.06em;">INSPECTION RECOMMENDATION</div><strong style="color:{color}">{escape(action)}</strong><div style="margin-top:.4rem;color:{SLATE};">{escape(reason)}</div></div>', unsafe_allow_html=True)


def render_assessment_panel(data):
    st.subheader("Inspection assessment")
    selected = st.session_state.get("selected_id")
    match = data.loc[data[ID].eq(selected)] if selected is not None else data.iloc[0:0]
    if match.empty:
        assessable = int(data[PROB].notna().sum())
        flagged = int(data["priority"].eq(FLAG).sum())
        st.markdown('<div class="wp-panel"><strong>Area-wide assessment</strong><br>Select a water point on the map or in the table to view its individual prediction.</div>', unsafe_allow_html=True)
        st.metric("Recommended for inspection", f"{flagged:,}")
        st.caption(f"Of {assessable:,} assessable water points in the selected area.")
        median_pop, median_prob, reported = population_summary(data)
        x, y = st.columns(2)
        x.metric("Median predicted probability", median_prob)
        y.metric("Median local population (1 km)", median_pop)
        st.caption(f"Local population is reported for {reported:,} of {len(data):,} points; nearby populations may overlap.")
        st.markdown("**Inspection workload by country**")
        for country in COUNTRIES:
            subset = data.loc[data[COUNTRY].eq(country)]
            if not subset.empty:
                n = int(subset["priority"].eq(FLAG).sum())
                eligible = int(subset[PROB].notna().sum())
                cutoff = st.session_state["thresholds"][country]
                st.write(f"{country}: **{n:,}** of {eligible:,} assessable · {cutoff:.0%} threshold")
        st.caption("Use the country thresholds in the sidebar to explore the workload.")
        return
    row = match.iloc[0]
    st.caption(f"Water point · {row[ID]}")
    st.button("Clear selection", on_click=clear_selection, key="clear_point")
    country_slot, region_slot = st.columns(2)
    country_slot.caption("Country")
    country_slot.write(format_value(row[COUNTRY]))
    region_slot.caption("Region")
    region_slot.write(format_value(row["#clean_adm1"]))
    st.markdown(f'<hr style="border:0;border-top:1px solid {BORDER};margin:0;">', unsafe_allow_html=True)
    probability, threshold = row[PROB], row["threshold"]
    st.metric("Predicted risk of non-functionality", pct(probability))
    if pd.notna(probability):
        st.markdown(f'<div style="height:9px;background:{BORDER};border-radius:5px;overflow:hidden;"><div style="height:100%;width:{float(np.clip(probability,0,1))*100:.2f}%;background:{predicted_color(probability)};"></div></div>', unsafe_allow_html=True)
    if pd.notna(threshold):
        st.caption(f"{row[COUNTRY]} inspection threshold: {threshold:.0%}")
    if pd.isna(probability):
        st.caption("Outside supported model inputs; no model probability is available.")
    render_report_aware_action(row)
    st.markdown(f'<hr style="border:0;border-top:1px solid {BORDER};margin:0;">', unsafe_allow_html=True)
    crucial, report_slot = st.columns(2)
    crucial.caption("Crucialness score")
    crucial.write(historical_score_text(row.get("crucialness_score")))
    report_slot.caption("Latest report date")
    report_slot.write(date_text(row.get("#report_date")))
    st.caption("Last reported functionality")
    status_color = HISTORICAL_COLORS.get(row.get("#status_clean"), GREY)
    st.markdown(f'<span style="display:inline-block;width:10px;height:10px;background:{status_color};border-radius:50%;margin-right:7px;"></span>{escape(format_value(row.get("#status_clean")))}', unsafe_allow_html=True)
    missing = int(row[model_features].isna().sum())
    if missing and pd.notna(probability):
        st.caption(f"{missing} missing model inputs were handled using saved training medians or the unknown category.")
    st.caption("Risk is the model output; the inspection recommendation is a separate, unvalidated operational suggestion using the last reported condition and a fifteen-year recency cutoff. Neither confirms current functionality.")


# Detailed profile follows the table and uses the shared selection state.
# A simple SVG semicircle fills in proportion to the actual model probability.
def probability_gauge(probability):
    if pd.isna(probability):
        return f'<div class="wp-panel" style="text-align:center;"><strong style="color:{SLATE};">Unavailable</strong><br>Probability of non-functionality</div>'
    p = float(np.clip(probability, 0, 1))
    fill = predicted_color(p)
    return f'''<div class="wp-panel" style="text-align:center; padding:12px;">
    <svg viewBox="0 0 260 164" width="100%" style="max-width:330px;" role="img" aria-label="Predicted probability {p:.1%}">
      <path d="M25 130 A105 105 0 0 1 235 130" fill="none" stroke="{BORDER}" stroke-width="19" />
      <path d="M25 130 A105 105 0 0 1 235 130" pathLength="100" fill="none" stroke="{fill}" stroke-width="19" stroke-dasharray="{p*100:.8f} 100" />
      <text x="130" y="110" font-size="43" font-weight="700" fill="{SLATE}" text-anchor="middle">{p:.1%}</text>
      <text x="130" y="129" font-size="10.5" fill="{MUTED}" text-anchor="middle">Probability of non-functionality</text>
      <text x="25" y="153" font-size="11" fill="{MUTED}" text-anchor="middle">0%</text>
      <text x="235" y="153" font-size="11" fill="{MUTED}" text-anchor="middle">100%</text>
    </svg></div>'''


def render_detailed_profile(data):
    selected = st.session_state.get("selected_id")
    match = data.loc[data[ID].eq(selected)] if selected is not None else data.iloc[0:0]
    st.divider()
    st.subheader("Water Point Profile")
    if match.empty:
        st.caption("Select a water point on the map or in the table to view its detailed profile here. Until then, these statistics describe the filtered water points.")
        median_pop, median_prob, reported = population_summary(data)
        a, b, c = st.columns(3)
        a.metric("Water points in view", f"{len(data):,}")
        b.metric("Median predicted probability", median_prob)
        c.metric("Median local population (1 km)", median_pop)
        st.caption(f"Local population is reported for {reported:,} of {len(data):,} points; nearby populations may overlap.")
        return
    row = match.iloc[0]
    st.caption(f"Water point · {row[ID]}")
    st.button("Clear selection", on_click=clear_selection, key="clear_table_point")
    left, right = st.columns([1, 2], gap="large")
    with left:
        st.markdown(probability_gauge(row[PROB]), unsafe_allow_html=True)
        render_report_aware_action(row)
        if pd.isna(row[PROB]):
            st.caption("Outside supported model inputs; no model probability is available.")
        else:
            st.caption(f"Model-only action: {row['priority']} · {row[COUNTRY]} inspection threshold: {row['threshold']:.0%}")
            missing = int(row[model_features].isna().sum())
            if missing:
                st.caption(f"{missing} missing model inputs were handled using saved training preprocessing.")
        st.caption("Recommendation considers the last reported condition and a fifteen-year recency cutoff. Doen't confirm current functionality.")
    with right:
        groups = [
            ("Location & infrastructure", [
                ("Country", COUNTRY), ("Region", "#clean_adm1"), ("District", "#clean_adm2"),
                ("Water source", "#water_source_clean"), ("Water technology", "#water_tech_clean"),
                ("Installation year", "#install_year"),
                ("Management", "#management_clean"), ("Payment structure", "#pay_clean")]),
            ("Population & accessibility", [
                ("Local population (1 km)", "local_population_1km"),
                ("Recommended capacity (people)", "recommended_capacity"),
                ("Distance to town (km)", "#distance_to_town"),
                ("Distance to city (km)", "#distance_to_city"),
                ("Distance to primary road (km)", "#distance_to_primary_road"),
                ("Urban location", "is_urban")]),
            ("Community impact & infrastructure demand", [
                ("Crucialness score", "crucialness_score"),
                ("Pressure score", "pressure_score")]),
            ("Historical records", [("Latest report date", "#report_date"),
                ("Last reported functionality", "#status_clean"), ("Rehabilitation year", "#rehab_year")])]
        for heading, fields in groups:
            st.markdown(f"**{heading}**")
            fields = [(name, col) for name, col in fields if col in row.index]
            for i in range(0, len(fields), 3):
                for slot, (name, col) in zip(st.columns(3), fields[i:i+3]):
                    slot.caption(name)
                    if col == "#report_date":
                        slot.write(date_text(row[col]))
                    elif col in {"#install_year", "#rehab_year"}:
                        slot.write(year_text(row[col]))
                    elif col in {"crucialness_score", "pressure_score"}:
                        slot.write(historical_score_text(row[col]))
                    else:
                        slot.write(format_value(row[col]))
            if heading == "Community impact & infrastructure demand":
                st.caption("Historical WPDx indicators, not model inputs. Crucialness reflects community reliance; pressure compares assigned users with original recommended capacity and can exceed 100%.")
        st.caption("Historical functionality is the recorded condition at the report date, not the model prediction.")
    with st.expander("View all water point attributes"):
        st.caption("Original and derived fields; observed outcomes are historical context only and never prediction inputs.")
        # Suppress report URLs even if they are added to the source CSV later.
        display_cols = [c for c in df.columns if c not in {"#orig_lnk", "orig_lnk", "original_report_url", "#data_lnk", "data_lnk", "public_data_source"}]
        details = pd.DataFrame({"Attribute": [label(c) for c in display_cols],
                                "Value": [date_text(row[c]) if c == "#report_date" else
                                          year_text(row[c]) if c in {"#install_year", "#rehab_year"} else
                                          historical_score_text(row[c]) if c in {"crucialness_score", "pressure_score"} else
                                          format_value(row[c]) for c in display_cols]})
        st.dataframe(details, hide_index=True, use_container_width=True)


# ============================================================
# PAGE 1: INSPECTION OVERVIEW — complete operational page
# ============================================================
def render_overview():
    st.markdown('<div class="wp-eyebrow">FIELD OPERATIONS / ASSESSMENT</div>', unsafe_allow_html=True)
    st.title("Inspection Overview")
    st.write("For water infrastructure teams in Kenya, Tanzania and Uganda to prioritize individual water points for field inspection.")
    st.caption("Historical water point records — predictions are not verified current conditions.")
    try:
        scored = df.assign(predicted_probability=score_water_points(data_version, model_version))
    except Exception as exc:
        st.error(f"Could not generate predictions: {exc}")
        return
    filtered = render_filters(scored)
    assessable = int(filtered[PROB].notna().sum())
    flagged = int(filtered["priority"].eq(FLAG).sum())
    a,b,c = st.columns(3)
    a.metric("Water points in view", f"{len(filtered):,}")
    b.metric("Prioritize inspection", f"{flagged:,}")
    c.metric("Share flagged (of assessable)", pct(flagged/assessable) if assessable else "Unavailable")
    st.write(f"{flagged:,} of {assessable:,} assessable water points meet their country's inspection threshold.")
    if len(filtered) > assessable:
        st.caption(f"{len(filtered)-assessable:,} records are outside supported model inputs and excluded from the flagged share.")
    if st.session_state.get("selected_id") is not None and not filtered[ID].eq(st.session_state["selected_id"]).any():
        clear_selection()
    if filtered.empty:
        st.info("No water points match these filters.")
        return
    # The map and table share one selected water point.
    left, right = st.columns([1.45, 1], gap="large")
    with left:
        render_map(filtered)
    with right:
        render_assessment_panel(filtered)
    st.divider()
    render_ranked_table(filtered)
    render_detailed_profile(filtered)


# Shared model evaluation function
# Used by Inspection Strategy and Model Performance

def test_counts(thresholds, country=None):

    actual = np.asarray(bundle["test_actual"])
    probabilities = np.asarray(bundle["test_probabilities"])
    countries = np.asarray(bundle["test_countries"])

    # Select all test observations or one country
    if country is None:
        mask = np.ones(len(actual), dtype=bool)
    else:
        mask = countries == country

    # Assign the appropriate threshold to each water point
    cutoffs = pd.Series(countries[mask]).map(thresholds).to_numpy()

    if not np.isfinite(cutoffs).all():
        raise ValueError(
            "A test country is missing an inspection threshold."
        )

    y = actual[mask]
    flagged = probabilities[mask] >= cutoffs

    # Calculate classification outcomes
    return {
        "tp": int(np.sum((y == 1) & flagged)),
        "fp": int(np.sum((y == 0) & flagged)),
        "fn": int(np.sum((y == 1) & ~flagged)),
        "tn": int(np.sum((y == 0) & ~flagged))
    }


# ============================================================
# PAGE 2: INSPECTION STRATEGY — replace ONLY this function later
# ============================================================

def render_strategy():

    # ========================================================
    # PAGE HEADER
    # ========================================================

    st.markdown(
        '<div class="wp-eyebrow">'
        'FIELD OPERATIONS / STRATEGY</div>',
        unsafe_allow_html=True
    )

    st.title("Inspection Strategy")

    st.write(
        "Balance inspection resources against the consequences "
        "of missing non-functional water points."
    )

    st.caption(
        f"Historical test set: {bundle['test_rows']:,} observations. "
        "Model-only recommendations; Overview filters do not "
        "apply here."
    )
    
    # Page layout containers
    impact_area = st.container()
    threshold_area = st.container()

    chart_col, cost_area = st.columns([3, 1.3])

    
    # ========================================================
    # 1. COUNTRY-SPECIFIC INSPECTION THRESHOLDS
    # ========================================================

    with threshold_area:

        st.subheader("Inspection thresholds")

        cols = st.columns(len(COUNTRIES))

        for col, country in zip(cols, COUNTRIES):

            key = f"strategy_threshold_pct_{country}"

            st.session_state[key] = round(
                100 * st.session_state["thresholds"][country]
            )

            with col:

                st.slider(
                    country,
                    0,
                    100,
                    step=5,
                    format="%d%%",
                    key=key,
                    on_change=update_threshold,
                    args=(country, key)
                )

        st.button(
            "Restore model thresholds",
            key="strategy_reset_thresholds",
            on_click=reset_thresholds
        )


 
    # ========================================================
    # 2. RELATIVE MISTAKE COSTS
    # ========================================================

    def change_cost(key):

        st.session_state[key] = st.session_state[
            "strategy_" + key
        ]


    def reset_costs():

        for key in ("fp_cost", "fn_cost"):

            st.session_state[key] = bundle[key]


    with cost_area:

        st.subheader("Cost of mistakes")

        st.caption(
            "The original 1:3 assumption treats a missed "
            "non-functional water point as three times as costly "
            "as an unnecessary inspection."
        )

        for key, title in zip(
            ["fp_cost", "fn_cost"],
            [
                "Unnecessary inspection (FP)",
                "Missed non-functional point (FN)"
            ]
        ):

            widget_key = "strategy_" + key

            st.session_state[widget_key] = int(
                st.session_state[key]
            )

            st.number_input(
                title,
                min_value=1,
                step=1,
                key=widget_key,
                on_change=change_cost,
                args=(key,)
            )

        st.button(
            "Reset mistake costs",
            key="strategy_reset_costs",
            on_click=reset_costs,
            use_container_width=True
        )

    fp_cost = st.session_state["fp_cost"]
    fn_cost = st.session_state["fn_cost"]

    thresholds = st.session_state["thresholds"]


    # ========================================================
    # 3. OPERATIONAL IMPACT
    # ========================================================

    counts = test_counts(thresholds)

    flagged = counts["tp"] + counts["fp"]

    total = (
        counts["fp"] * fp_cost +
        counts["fn"] * fn_cost
    )

    with impact_area:
        st.subheader("Impact of current thresholds")

        cols = st.columns(4)

        for col, title, value in zip(
            cols,
            [
                "Inspections recommended",
                "Unnecessary inspections",
                "Non-functional points missed",
                "Total relative mistake cost"
            ],
            [
                flagged,
                counts["fp"],
                counts["fn"],
                total
            ]
        ):

            col.metric(title, f"{value:,}")

        st.caption(
            "Relative cost units = unnecessary inspections × FP cost "
            "+ missed non-functional points × FN cost."
        )

        # Dynamic written conclusion

        st.write(
            f"The current thresholds flag **{flagged:,}** of "
            f"{bundle['test_rows']:,} test records, identify "
            f"**{counts['tp']:,}** of "
            f"{counts['tp'] + counts['fn']:,} recorded "
            f"non-functional points, and miss **{counts['fn']:,}**."
        )


    # ========================================================
    # 4. CALCULATE THRESHOLD TRADE-OFFS
    # ========================================================

    overall = "Overall (same threshold)"

    groups = COUNTRIES + [overall]

    curves = {}
    suggested = {}

    for group in groups:

        rows = []

        # Evaluate thresholds in increments of 5%
        for t in range(0, 101, 5):

            common = dict.fromkeys(
                COUNTRIES,
                t / 100
            )

            c = test_counts(
                common,
                None if group == overall else group
            )

            fp_part = c["fp"] * fp_cost
            fn_part = c["fn"] * fn_cost

            rows.append({
                "Threshold": t,
                "FP cost": fp_part,
                "FN cost": fn_part,
                "Total cost": fp_part + fn_part
            })

        curve = pd.DataFrame(rows)

        curves[group] = curve

        # Identify the lowest-cost tested threshold.
        # If costs are tied, prefer the higher threshold
        # because it requires fewer or equal inspections.

        best = curve.sort_values(
            ["Total cost", "Threshold"],
            ascending=[True, False]
        ).iloc[0]

        suggested[group] = int(best["Threshold"])


    # ========================================================
    # 5. INTERACTIVE THRESHOLD COMPARISON CHART
    # ========================================================

    with chart_col:

        st.subheader("Compare threshold trade-offs")

        visible = st.multiselect(
            "Display cost curves",
            groups,
            default=COUNTRIES,
            key="strategy_curves"
        )

        colors = {
            "Kenya": BLUE,
            "Tanzania": OLIVE,
            "Uganda": AMBER,
            overall: SLATE
        }

        if visible:

            fig = go.Figure()

            for group in visible:

                curve = curves[group]

                # Total cost line

                fig.add_trace(
                    go.Scatter(
                        x=curve["Threshold"],
                        y=curve["Total cost"],
                        name=group,
                        mode="lines",

                        line=dict(
                            color=colors[group],
                            width=3,
                            dash=(
                                "dash"
                                if group == overall
                                else "solid"
                            )
                        ),

                        customdata=curve[
                            ["FP cost", "FN cost"]
                        ].to_numpy(),

                        hovertemplate=(
                            "Threshold: %{x}%<br>"
                            "Total: %{y:,} units<br>"
                            "Unnecessary inspections: "
                            "%{customdata[0]:,} units<br>"
                            "Missed points: "
                            "%{customdata[1]:,} units"
                            "<extra>%{fullData.name}</extra>"
                        )
                    )
                )

                # Mark the current threshold on each country line

                if group != overall:

                    selected = curve.loc[
                        curve["Threshold"].eq(
                            round(thresholds[group] * 100)
                        )
                    ].iloc[0]

                    fig.add_trace(
                        go.Scatter(
                            x=[selected["Threshold"]],
                            y=[selected["Total cost"]],
                            mode="markers",

                            marker=dict(
                                size=11,
                                color=colors[group],
                                line=dict(
                                    color=IVORY,
                                    width=2
                                )
                            ),

                            showlegend=False,
                            hoverinfo="skip"
                        )
                    )

            # Apply existing WaterPoint visual theme

            fig.update_layout(
                height=370,
                paper_bgcolor=IVORY,
                plot_bgcolor=IVORY,
                font=dict(color=SLATE),

                margin=dict(
                    l=15,
                    r=15,
                    t=20,
                    b=15
                ),

                legend=dict(
                    orientation="h",
                    y=-0.25
                ),

                hovermode="closest"
            )

            fig.update_xaxes(
                title="Inspection threshold",
                range=[0, 100],
                ticksuffix="%",
                gridcolor=BORDER
            )

            fig.update_yaxes(
                title="Relative mistake cost",
                rangemode="tozero",
                gridcolor=BORDER
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                theme=None
            )

        else:

            st.info(
                "Select at least one cost curve to display."
            )

        st.caption(
            "Dots mark the current country thresholds. "
            "Hover over a line for the FP and FN cost breakdown. "
            "Country costs are totals, so differences in test "
            "sample size matter. The overall curve uses one "
            "common threshold across all three countries."
        )


    # ========================================================
    # 6. THRESHOLD GUIDANCE
    # ========================================================

    st.subheader("Threshold guidance")

    rows = []

    for country in COUNTRIES:

        c = test_counts(thresholds, country)

        rows.append({

            "Country": country,

            "Current threshold":
                f"{thresholds[country]:.0%}",

            "Suggested threshold":
                f"{suggested[country]}%",

            "FP cost":
                c["fp"] * fp_cost,

            "FN cost":
                c["fn"] * fn_cost,

            "Total cost":
                c["fp"] * fp_cost +
                c["fn"] * fn_cost

        })

    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        use_container_width=True
    )

    st.write(
        f"Lowest-cost common threshold tested: "
        f"**{suggested[overall]}%**."
    )


    # Apply threshold suggestions

    def apply_thresholds(values):

        st.session_state["thresholds"] = values.copy()


    col1, col2 = st.columns(2)

    col1.button(
        "Apply suggested country thresholds",

        on_click=apply_thresholds,

        args=({
            c: suggested[c] / 100
            for c in COUNTRIES
        },),

        type="primary",
        use_container_width=True
    )

    col2.button(
        "Apply common threshold to all",

        on_click=apply_thresholds,

        args=(
            dict.fromkeys(
                COUNTRIES,
                suggested[overall] / 100
            ),
        ),

        use_container_width=True
    )

    st.caption(
        "Suggestions minimize observed mistake cost over "
        "0–100% in 5-point increments. The test set was also used for model and threshold "
        "selection, so these are not independently validated."
    )

# ============================================================
# PAGE 3: MODEL PERFORMANCE — replace ONLY this function later
# ============================================================

def render_performance():

    # ========================================================
    # PAGE HEADER
    # ========================================================

    st.markdown(
        '<div class="wp-eyebrow">'
        'FIELD OPERATIONS / MODEL EVALUATION</div>',
        unsafe_allow_html=True
    )

    st.title("Model Performance")

    st.write(
        "Evaluate how effectively the model identifies "
        "non-functional water points compared with a "
        "simple baseline."
    )

    st.caption(
        f"Historical test set: {bundle['test_rows']:,} water point observations."
    )


    # ========================================================
    # 1. EVALUATION SETTINGS
    # ========================================================

    evaluation = st.radio(
        "Evaluation settings",
        [
            "Original model settings",
            "Current strategy settings"
        ],
        horizontal=True,
        key="performance_evaluation"
    )

    if evaluation == "Original model settings":

        thresholds = bundle["thresholds"]
        fp_cost = bundle["fp_cost"]
        fn_cost = bundle["fn_cost"]

    else:

        thresholds = st.session_state["thresholds"]
        fp_cost = st.session_state["fp_cost"]
        fn_cost = st.session_state["fn_cost"]

    cols = st.columns(len(COUNTRIES))

    for col, country in zip(cols, COUNTRIES):

        col.metric(
            f"{country} threshold",
            f"{thresholds[country]:.0%}"
        )

    st.caption(
        f"Relative mistake costs: unnecessary inspection "
        f"= {fp_cost:,} unit(s); missed non-functional "
        f"point = {fn_cost:,} unit(s)."
    )


    # ========================================================
    # 2. CALCULATE EVALUATION METRICS
    # ========================================================

    def safe_divide(numerator, denominator):

        if denominator == 0:
            return None

        return numerator / denominator


    def format_percent(value):

        if value is None:
            return "N/A"

        return f"{value:.1%}"


    def calculate_metrics(counts):

        tp = counts["tp"]
        tn = counts["tn"]
        fp = counts["fp"]
        fn = counts["fn"]

        return {
            "accuracy": safe_divide(
                tp + tn, tp + tn + fp + fn
            ),

            "recall": safe_divide(
                tp, tp + fn
            ),

            "precision": safe_divide(
                tp, tp + fp
            )
        }


    counts = test_counts(thresholds)

    metrics = calculate_metrics(counts)

    auc = bundle["metrics"]["auc"]

    model_cost = (
        counts["fp"] * fp_cost +
        counts["fn"] * fn_cost
    )

    # Majority-class baseline predicts the negative
    # target for every test observation.

    actual_positive = counts["tp"] + counts["fn"]
    actual_negative = counts["tn"] + counts["fp"]

    baseline_counts = {
        "tp": 0,
        "fp": 0,
        "fn": actual_positive,
        "tn": actual_negative
    }

    baseline_metrics = calculate_metrics(
        baseline_counts
    )

    baseline_cost = actual_positive * fn_cost

    cost_difference = baseline_cost - model_cost

    cost_reduction = safe_divide(
        cost_difference,
        baseline_cost
    )


    # ========================================================
    # 3. MAIN PERFORMANCE METRICS
    # ========================================================

    st.divider()

    st.subheader("Model evaluation")

    cols = st.columns(4)

    with cols[0]:

        st.metric(
            "Accuracy",
            format_percent(metrics["accuracy"])
        )

        st.caption(
            "Overall correct classifications"
        )

    with cols[1]:

        st.metric(
            "Recall",
            format_percent(metrics["recall"])
        )

        st.caption(
            "Non-functional points correctly identified"
        )

    with cols[2]:

        st.metric(
            "Precision",
            format_percent(metrics["precision"])
        )

        st.caption(
            "Inspection flags that are correct"
        )

    with cols[3]:

        st.metric(
            "ROC AUC",
            f"{auc:.3f}"
        )

        st.caption(
            "Ability to distinguish between target classes"
        )


    # ========================================================
    # 4. MODEL VS. BASELINE AND CONFUSION MATRIX
    # ========================================================

    st.divider()

    comparison_col, matrix_col = st.columns(
        [1, 1],
        gap="large"
    )

    with comparison_col:

        st.subheader("Model vs. baseline")

        st.caption(
            "The baseline predicts the majority class "
            "for every water point, resulting in no "
            "inspection flags."
        )

        fig = go.Figure()

        fig.add_trace(
            go.Bar(
                x=[
                    "Majority-class baseline",
                    "Random Forest"
                ],

                y=[
                    baseline_cost,
                    model_cost
                ],

                marker_color=[
                    GREY,
                    BLUE
                ],

                text=[
                    f"{baseline_cost:,}",
                    f"{model_cost:,}"
                ],

                textposition="outside",
                cliponaxis=False,

                hovertemplate=(
                    "%{x}<br>"
                    "Mistake cost: %{y:,} units"
                    "<extra></extra>"
                )
            )
        )

        fig.update_layout(
            height=285,

            paper_bgcolor=IVORY,
            plot_bgcolor=IVORY,

            font=dict(color=SLATE),

            margin=dict(
                l=15,
                r=15,
                t=25,
                b=15
            ),

            showlegend=False,

            bargap=0.45
        )

        fig.update_yaxes(
            title="Relative mistake cost",

            range=[
                0,
                max(baseline_cost, model_cost, 1) * 1.2
            ],

            gridcolor=BORDER
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            theme=None
        )

        # Dynamic business conclusion

        if cost_reduction is not None:

            if cost_difference > 0:

                st.metric(
                    "Relative mistake cost reduction",
                    f"{cost_reduction:.1%}"
                )

                st.write(
                    f"The model avoids "
                    f"**{cost_difference:,} relative cost "
                    f"units** compared with the baseline "
                    f"under the selected cost assumptions."
                )

            elif cost_difference < 0:

                st.warning(
                    f"At these settings, the model produces "
                    f"{abs(cost_difference):,} more relative "
                    "mistake cost units than the baseline."
                )

            else:

                st.write(
                    "The model and baseline produce the "
                    "same relative mistake cost."
                )

        st.caption(
            "Relative cost units represent assumed "
            "consequences, not actual financial costs."
        )


    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    with matrix_col:

        st.subheader("Confusion matrix")

        st.caption(
            "Actual recorded target status compared with "
            "the model's inspection flags."
        )

        def matrix_cell(value, title, technical, color):

            st.markdown(
                f'<div style="'
                f'background:{color};'
                f'border:1px solid {BORDER};'
                f'border-radius:8px;'
                f'padding:16px 10px;'
                f'text-align:center;'
                f'min-height:125px;'
                f'color:{SLATE};'
                f'">'

                f'<div style="'
                f'font-size:30px;'
                f'font-weight:650;">'
                f'{value:,}</div>'

                f'<div style="'
                f'font-size:14px;'
                f'font-weight:500;">'
                f'{title}</div>'

                f'<div style="'
                f'font-size:12px;'
                f'color:{MUTED};'
                f'margin-top:5px;">'
                f'{technical}</div>'

                f'</div>',

                unsafe_allow_html=True
            )

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Not flagged**")

        with col2:
            st.markdown("**Flagged for inspection**")

        st.caption("Actual: negative target")

        col1, col2 = st.columns(2)

        with col1:

            matrix_cell(
                counts["tn"],
                "Correctly not flagged",
                "True negative (TN)",
                "#E3E8DA"
            )

        with col2:

            matrix_cell(
                counts["fp"],
                "Unnecessary inspections",
                "False positive (FP)",
                "#F0E4CA"
            )

        st.caption("Actual: non-functional target")

        col1, col2 = st.columns(2)

        with col1:

            matrix_cell(
                counts["fn"],
                "Non-functional points missed",
                "False negative (FN)",
                "#EED8D0"
            )

        with col2:

            matrix_cell(
                counts["tp"],
                "Correctly flagged",
                "True positive (TP)",
                "#D4E1D3"
            )

        st.caption(
            "Negative target means any eligible status "
            "other than the exact recorded "
            "'Non-Functional' category."
        )


    # ========================================================
    # 5. SUPPORTING BASELINE COMPARISON TABLE
    # ========================================================

    st.subheader("Performance comparison")

    comparison = pd.DataFrame({

        "Metric": [
            "Accuracy",
            "Recall",
            "Precision",
            "ROC AUC",
            "Inspections recommended",
            "Unnecessary inspections",
            "Non-functional points identified",
            "Non-functional points missed",
            "Relative mistake cost"
        ],

        "Majority-class baseline": [
            format_percent(
                baseline_metrics["accuracy"]
            ),
            format_percent(
                baseline_metrics["recall"]
            ),
            "N/A",
            "0.500",
            "0",
            "0",
            "0",
            f"{actual_positive:,}",
            f"{baseline_cost:,}"
        ],

        "Random Forest": [
            format_percent(metrics["accuracy"]),
            format_percent(metrics["recall"]),
            format_percent(metrics["precision"]),
            f"{auc:.3f}",
            f"{counts['tp'] + counts['fp']:,}",
            f"{counts['fp']:,}",
            f"{counts['tp']:,}",
            f"{counts['fn']:,}",
            f"{model_cost:,}"
        ]
    })

    st.dataframe(
        comparison,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Baseline precision is undefined because the "
        "baseline never flags a positive case. ROC AUC "
        "is independent the thresholds."
    )


    # ========================================================
    # 6. PERFORMANCE BY COUNTRY
    # ========================================================

    st.divider()

    st.subheader("Performance by country")

    st.write(
        "Compare model reliability across the three "
        "countries and identify where additional "
        "caution is needed."
    )

    country_rows = []

    for country in COUNTRIES:

        c = test_counts(thresholds, country)

        m = calculate_metrics(c)

        country_rows.append({

            "Country": country,

            "Threshold":
                thresholds[country],

            "Test records":
                sum(c.values()),

            "Actual non-functional":
                c["tp"] + c["fn"],

            "Accuracy":
                m["accuracy"],

            "Recall":
                m["recall"],

            "Precision":
                m["precision"],

            "Missed points":
                c["fn"]
        })

    country_results = pd.DataFrame(country_rows)

    selected_countries = st.multiselect(
        "Compare countries",
        COUNTRIES,
        default=COUNTRIES,
        key="performance_countries"
    )

    visible = country_results[
        country_results["Country"].isin(
            selected_countries
        )
    ].copy()


    # Identify the weakest country using recall.
    # This uses all countries, not just visible ones.

    valid_recall = country_results.dropna(
        subset=["Recall"]
    )

    weakest = None

    if not valid_recall.empty:

        weakest = valid_recall.loc[
            valid_recall["Recall"].idxmin()
        ]


    # ========================================================
    # COUNTRY RECALL CHART
    # ========================================================

    if not visible.empty:

        chart_data = visible.dropna(
            subset=["Recall"]
        )

        if not chart_data.empty:

            colors = [
                AMBER
                if weakest is not None
                and country == weakest["Country"]
                else BLUE
                for country in chart_data["Country"]
            ]

            fig = go.Figure()

            fig.add_trace(
                go.Bar(
                    x=chart_data["Recall"],

                    y=chart_data["Country"],

                    orientation="h",

                    marker_color=colors,

                    text=[
                        f"{v:.1%}"
                        for v in chart_data["Recall"]
                    ],

                    textposition="outside",
                    cliponaxis=False,

                    customdata=chart_data[
                        [
                            "Actual non-functional",
                            "Missed points"
                        ]
                    ].to_numpy(),

                    hovertemplate=(
                        "%{y}<br>"
                        "Recall: %{x:.1%}<br>"
                        "Actual non-functional: "
                        "%{customdata[0]:,}<br>"
                        "Missed points: "
                        "%{customdata[1]:,}"
                        "<extra></extra>"
                    )
                )
            )

            fig.update_layout(
                height=(
                    100 + 55 * len(chart_data)
                ),

                paper_bgcolor=IVORY,
                plot_bgcolor=IVORY,

                font=dict(color=SLATE),

                margin=dict(
                    l=15,
                    r=50,
                    t=15,
                    b=15
                ),

                showlegend=False,

                bargap=0.45
            )

            fig.update_xaxes(
                title="Non-functional points identified",
                tickformat=".0%",
                range=[0, 1.1],
                tickvals=[
                    0, 0.25, 0.50, 0.75, 1.0
                ],
                gridcolor=BORDER
            )

            fig.update_yaxes(
                autorange="reversed"
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                theme=None
            )

        # Format country comparison table

        display = visible.copy()

        for column in [
            "Threshold",
            "Accuracy",
            "Recall",
            "Precision"
        ]:

            display[column] = display[column].map(
                lambda v:
                    "N/A"
                    if pd.isna(v)
                    else f"{v:.1%}"
            )

        st.dataframe(
            display,
            hide_index=True,
            use_container_width=True
        )

    else:

        st.info(
            "Select at least one country to compare."
        )


    # ========================================================
    # 7. WEAKEST-PERFORMING SEGMENT
    # ========================================================

    if weakest is not None:

        st.markdown(
            "**Weakest-performing segment by recall: "
            f"{weakest['Country']}**"
        )

        missed_share = 1 - weakest["Recall"]

        st.write(
            f"At the selected thresholds, the model misses "
            f"**{missed_share:.1%}** of recorded "
            f"non-functional water points in "
            f"{weakest['Country']} "
            f"({int(weakest['Missed points']):,} of "
            f"{int(weakest['Actual non-functional']):,}). "
            "Use additional caution when relying on "
            "predictions in this country."
        )

    st.caption(
        "Recall is used to identify the weakest segment "
        "because overlooking non-functional water points "
        "has a higher relative cost than an unneeded inspection."
    )

    st.divider()

    st.caption(
        "Evaluation limitation: the historical test set "
        "was also used during model and threshold "
        "selection. These results are not a fully "
        "independent estimate of future performance "
        "and do not verify present-day functionality."
    )


# ============================================================
# PAGE 4: DATA & LIMITATIONS — replace ONLY this function later
# ============================================================

def render_limitations():

    # ========================================================
    # PAGE HEADER
    # ========================================================

    st.markdown(
        '<div class="wp-eyebrow">'
        'FIELD OPERATIONS / DOCUMENTATION</div>',
        unsafe_allow_html=True
    )

    st.title("Data & Limitations")

    st.write(
        "Understand the information behind WaterPoint, "
        "how the model was developed, and how its "
        "predictions should be used."
    )


    # ========================================================
    # 1. DATASET OVERVIEW
    # ========================================================

    st.subheader("Dataset overview")

    train_rows = bundle["train_rows"]
    test_rows = bundle["test_rows"]

    unused_rows = len(df) - train_rows - test_rows

    feature_count = (
        len(bundle["numeric_features"]) +
        len(bundle["categorical_features"])
    )

    # Calculate the date range from the loaded dataset

    report_dates = pd.to_datetime(
        df["#report_date"],
        errors="coerce",
        format="mixed",
        utc=True
    ).dropna()

    if report_dates.empty:

        report_range = "Not reported"

    else:

        report_range = (
            f"{report_dates.min():%b %d, %Y} – "
            f"{report_dates.max():%b %d, %Y}"
        )

    cols = st.columns(3)

    cols[0].metric(
        "Eligible water points",
        f"{len(df):,}"
    )

    cols[1].metric(
        "Countries covered",
        df[COUNTRY].nunique()
    )

    cols[2].metric(
        "Model predictors",
        feature_count
    )

    cols = st.columns(3)

    cols[0].metric(
        "Training observations",
        f"{train_rows:,}"
    )

    cols[1].metric(
        "Testing observations",
        f"{test_rows:,}"
    )

    cols[2].metric(
        "Unused observations",
        f"{unused_rows:,}"
    )

    st.caption(
        "Unused observations were excluded from training "
        "when Uganda's representation was limited. "
        "They are available in the dashboard "
    )


    # ========================================================
    # DATASET CHARACTERISTICS
    # ========================================================

    details = [

        (
            "Data source",
            "Water Point Data Exchange (WPDx)"
        ),

        (
            "Data type",
            "Real historical observations"
        ),

        (
            "Geographic coverage",
            ", ".join(COUNTRIES)
        ),

        (
            "Selected model",
            "Expanded Random Forest"
        ),

        (
            "Unit of prediction",
            "One row per water point"
        ),

        (
            "Report date range",
            report_range
        )

    ]

    detail_html = "".join(

        f'<div style="margin-bottom:14px;">'
        f'<div style="font-size:12px;color:{MUTED};">'
        f'{escape(title)}</div>'
        f'<div style="font-size:15px;font-weight:600;'
        f'color:{SLATE};">'
        f'{escape(str(value))}</div>'
        f'</div>'

        for title, value in details

    )

    st.markdown(

        f'<div class="wp-panel">'

        f'<div style="display:grid;'
        f'grid-template-columns:repeat(2,minmax(0,1fr));'
        f'column-gap:25px;">'

        f'{detail_html}'

        f'</div>'

        f'<a href="https://catalog.waterpointdata.org/datasets/" '
        f'target="_blank" rel="noopener noreferrer">'
        f'Visit WPDx Data Catalog ↗</a>'

        f'</div>',

        unsafe_allow_html=True

    )


    # ========================================================
    # 2. KNOWN LIMITATIONS
    # ========================================================

    st.divider()

    st.subheader("Known limitations")

    # Identify weakest country at original model thresholds

    country_recall = []

    for country in COUNTRIES:

        counts = test_counts(
            bundle["thresholds"],
            country
        )

        actual_positive = (
            counts["tp"] + counts["fn"]
        )

        if actual_positive > 0:

            recall = (
                counts["tp"] / actual_positive
            )

            country_recall.append(
                (country, recall, counts["fn"])
            )

    if country_recall:

        weakest_country, weakest_recall, missed = min(
            country_recall,
            key=lambda item: item[1]
        )

        geographic_limit = (
            f"{weakest_country} has the lowest recall "
            f"({weakest_recall:.1%}) at the original "
            f"model thresholds. The model misses "
            f"{missed:,} recorded non-functional points "
            f"({1 - weakest_recall:.1%}) in that country."
        )

    else:

        geographic_limit = (
            "Country-level recall is unavailable."
        )


    limitations = [

        (
            "Historical observations",

            "The model estimates the likelihood of a "
            "historically recorded condition. It does "
            "not confirm present-day functionality "
            "or predict future infrastructure failures."
        ),

        (
            "Uneven geographic performance",

            geographic_limit
        ),

        (
            "Limited model coverage",

            "The model is restricted to supported "
            "countries, infrastructure categories and "
            "observed numerical training ranges. "
            "Unsupported records are not scored."
        ),

        (
            "Missing and outdated information",

            "Missing numerical predictors may be "
            "replaced with training medians. Missing "
            "categorical predictors may be represented as Unknown."
        ),

        (
            "Uneven representation",

            "Uganda accounts for a large portion of "
            "the original dataset. Its representation "
            "was limited in training, but differences "
            "in data collection and geographic coverage "
            "may still influence predictions."
        ),

        (
            "Evaluation limitations",

            "The historical test set was also used "
            "during model and threshold selection. "
            "The reported results are not a fully "
            "independent estimate of future performance. "
            "The random split also does not establish "
            "performance on future reports or new locations."
        )

    ]

    for title, description in limitations:

        st.markdown(

            f'<div class="wp-panel" style="'
            f'border-left:4px solid {AMBER};'
            f'padding:12px 16px;">'

            f'<div style="font-size:15px;'
            f'font-weight:650;color:{SLATE};">'
            f'{escape(title)}</div>'

            f'<div style="font-size:13px;'
            f'color:{MUTED};margin-top:5px;">'
            f'{escape(description)}</div>'

            f'</div>',

            unsafe_allow_html=True

        )


    # ========================================================
    # 3. APPROPRIATE AND INAPPROPRIATE USE
    # ========================================================

    st.divider()

    use_col, avoid_col = st.columns(2)

    appropriate = [

        "Prioritize individual water points "
        "for field inspections.",

        "Support the allocation of limited "
        "inspection resources.",

        "Combine model predictions with historical "
        "reports and local knowledge."

    ]

    inappropriate = [

        "Confirm a water point's current functionality.",

        "Predict when a water point will fail.",

        "Automatically authorize repairs or "
        "determine whether water is safe to drink."

    ]

    def use_card(items, symbol, color):

        rows = "".join(

            f'<div style="display:flex;'
            f'align-items:flex-start;gap:10px;'
            f'margin-bottom:14px;">'

            f'<span style="color:{color};'
            f'font-weight:700;font-size:18px;">'
            f'{symbol}</span>'

            f'<span style="font-size:14px;'
            f'color:{SLATE};">'
            f'{escape(item)}</span>'

            f'</div>'

            for item in items

        )

        st.markdown(

            f'<div class="wp-panel" style="'
            f'border-top:4px solid {color};'
            f'min-height:190px;">'

            f'{rows}</div>',

            unsafe_allow_html=True

        )

    with use_col:

        st.subheader("Appropriate use")

        use_card(
            appropriate,
            "✓",
            OLIVE
        )

    with avoid_col:

        st.subheader("Do not use for")

        use_card(
            inappropriate,
            "✕",
            INSPECT
        )


    # ========================================================
    # 4. UNDERSTANDING THE MODEL
    # ========================================================

    st.divider()

    st.subheader("Understanding the model")


    # ========================================================
    # TARGET DEFINITION
    # ========================================================

    with st.expander("Target definition"):

        st.write(
            "The model predicts whether a water point "
            "belongs to the exact recorded "
            "'Non-Functional' status category."
        )

        target_table = pd.DataFrame({

            "Recorded functionality": [

                "Non-Functional",

                "Functional",

                "Functional, needs repair",

                "Non-Functional, dry season",

                "All other statuses"

            ],

            "Target classification": [

                "1 — Positive",

                "0 — Negative",

                "0 — Negative",

                "0 — Negative",

                "Excluded"

            ]

        })

        st.dataframe(
            target_table,
            hide_index=True,
            use_container_width=True
        )

        st.caption(
            "A negative prediction does not necessarily "
            "mean that a water point requires no maintenance. "
            "The model's target is narrower than all "
            "possible infrastructure problems."
        )


    # ========================================================
    # SUPPORTED MODEL INPUTS
    # ========================================================

    with st.expander(
        f"Supported model inputs — "
        f"{feature_count} predictors"
    ):

        st.write(
            "The following ranges and categories were "
            "observed in the training data and are "
            "stored with the saved model."
        )

        feature_names = {

            "water_point_age":
                "Water point age",

            "local_population_1km":
                "Local population",

            "#distance_to_town":
                "Distance to town",

            "#distance_to_city":
                "Distance to city",

            "is_urban":
                "Urban classification",

            "#distance_to_primary_road":
                "Distance to primary road",

            "#distance_to_secondary_road":
                "Distance to secondary road",

            "#distance_to_tertiary_road":
                "Distance to tertiary road",

            "#lat_deg":
                "Latitude",

            "#lon_deg":
                "Longitude",

            "#water_tech_clean":
                "Water technology",

            "#management_clean":
                "Management structure",

            "#water_source_clean":
                "Water source",

            "#clean_country_name":
                "Country",

            "#clean_adm1":
                "Region",

            "#clean_adm2":
                "District",

            "#water_source_category":
                "Water source category",

            "#water_tech_category":
                "Water technology category"

        }

        descriptions = {

            "water_point_age":
                "Years between installation and report",

            "local_population_1km":
                "Population living within 1 km",

            "#distance_to_town":
                "Distance to nearest town (km)",

            "#distance_to_city":
                "Distance to nearest city (km)",

            "is_urban":
                "Urban classification, encoded as 0 or 1",

            "#distance_to_primary_road":
                "Distance to nearest road (km)",

            "#distance_to_secondary_road":
                "Distance to second-closest road (km)",

            "#distance_to_tertiary_road":
                "Distance to third-closest road (km)",

            "#lat_deg":
                "Latitude in decimal degrees",

            "#lon_deg":
                "Longitude in decimal degrees",

            "#water_tech_clean":
                "Detailed infrastructure technology",

            "#management_clean":
                "Entity responsible for management",

            "#water_source_clean":
                "Detailed water source type",

            "#clean_country_name":
                "Country based on location",

            "#clean_adm1":
                "Primary administrative division",

            "#clean_adm2":
                "Secondary administrative division",

            "#water_source_category":
                "General water source classification",

            "#water_tech_category":
                "General infrastructure classification"

        }

        def format_number(value):

            if pd.isna(value):

                return "Unavailable"

            value = float(value)

            if not np.isfinite(value):

                return "Unavailable"

            if value.is_integer():

                return f"{value:,.0f}"

            return f"{value:,.8g}"


        feature_rows = []


        # Numerical features

        for feature in bundle["numeric_features"]:

            limits = bundle["numeric_ranges"][feature]

            median = bundle["numeric_medians"][feature]

            minimum = format_number(limits["min"])
            maximum = format_number(limits["max"])

            supported = f"{minimum} to {maximum}"

            if feature == "is_urban":

                supported += " (0 = rural, 1 = urban)"

            if pd.notna(median) and np.isfinite(median):

                missing_method = (
                    f"Training median: "
                    f"{format_number(median)}"
                )

            else:

                missing_method = "Not assessable"

            feature_rows.append({

                "Predictor":
                    feature_names.get(feature, feature),

                "Type":
                    "Numerical",

                "Description":
                    descriptions.get(feature, ""),

                "Supported values":
                    supported,

                "Missing-value handling":
                    missing_method

            })


        # Categorical features

        for feature in bundle["categorical_features"]:

            categories = bundle["categories"][feature]

            fill_value = bundle["categorical_fill"]

            supported = ", ".join(
                str(value)
                for value in categories
            )

            if fill_value in categories:

                missing_method = (
                    f"Replace with '{fill_value}'"
                )

            else:

                missing_method = "Not assessable"

            feature_rows.append({

                "Predictor":
                    feature_names.get(feature, feature),

                "Type":
                    "Categorical",

                "Description":
                    descriptions.get(feature, ""),

                "Supported values":
                    supported,

                "Missing-value handling":
                    missing_method

            })


        # All 18 predictors in one table

        input_table = pd.DataFrame(feature_rows)

        st.dataframe(

            input_table,

            hide_index=True,

            use_container_width=True,

            height=670,

            column_config={

                "Predictor":
                    st.column_config.TextColumn(
                        width="medium"
                    ),

                "Type":
                    st.column_config.TextColumn(
                        width="small"
                    ),

                "Description":
                    st.column_config.TextColumn(
                        width="medium"
                    ),

                "Supported values":
                    st.column_config.TextColumn(
                        width="large"
                    ),

                "Missing-value handling":
                    st.column_config.TextColumn(
                        width="medium"
                    )

            }

        )

        st.caption(
            "Numerical ranges are rounded for display. "
            "Prediction eligibility uses the original "
            "saved values. Individual supported values "
            "do not guarantee that every combination of "
            "features was observed during training."
        )


        # Allow users to read long category lists

        selected_feature = st.selectbox(

            "View full categorical values",

            bundle["categorical_features"],

            format_func=lambda feature:
                feature_names.get(feature, feature),

            key="limits_category_details"

        )

        categories = bundle["categories"][
            selected_feature
        ]

        st.caption(
            f"{len(categories):,} supported categories"
        )

        st.write(
            ", ".join(
                str(value)
                for value in categories
            )
        )


    # ========================================================
    # MODEL DEVELOPMENT METHODOLOGY
    # ========================================================

    with st.expander(
        "Model development methodology"
    ):

        st.markdown(
            "**Data preparation**"
        )

        st.write(
            "The original reduced WPDx dataset contained "
            "138,238 observations and 30 attributes. "
            "Numerical formats and report dates were "
            "standardized, invalid installation years "
            "were replaced with missing values, and "
            "unsupported technologies and target "
            "statuses were excluded."
        )

        st.markdown(
            "**Training and evaluation**"
        )

        st.write(
            "A stratified random 70/30 split was used. "
            "Uganda's training representation was "
            "also limited to 20,000 observations. "
            "Missing values were handled using training "
            "medians and an Unknown category. Categorical "
            "variables were one-hot encoded and numerical "
            "variables were scaled using training data."
        )

        st.write(
            "Logistic regression and Random Forest models "
            "were compared against a majority-class "
            "baseline. The expanded Random Forest was "
            "selected and country-specific inspection "
            "thresholds were chosen using relative "
            "mistake costs."
        )

        st.markdown(
            "**Leakage prevention**"
        )

        st.write(
            "Reported functionality, identifiers, "
            "crucialness and pressure scores were not "
            "included as model predictors. Crucialness "
            "and pressure may depend on observed "
            "functionality and are displayed only as "
            "historical context."
        )

        st.write(
            "Management structure was investigated "
            "by retraining the model without that "
            "feature. Test ROC AUC decreased from "
            "0.8976 to 0.8960. This small change did "
            "not establish leakage, but it also "
            "does not prove that leakage is absent."
        )


    # ========================================================
    # 5. INSPECTION RECOMMENDATION TRANSPARENCY
    # ========================================================

    st.divider()

    st.subheader(
        "Understanding inspection recommendations"
    )

    st.markdown(

        f'<div class="wp-panel" style="'
        f'border-left:4px solid {BLUE};">'

        f'<div style="font-weight:650;'
        f'color:{SLATE};">'
        f'Predicted risk and inspection recommendations '
        f'are not the same.</div>'

        f'<div style="font-size:14px;color:{MUTED};'
        f'margin-top:8px;">'

        f'The model estimates the probability of the '
        f'recorded Non-Functional target. Individual '
        f'inspection assessments also consider the '
        f'latest reported condition and whether the '
        f'report is within the past 15 years.'

        f'</div>'

        f'<div style="font-size:14px;color:{MUTED};'
        f'margin-top:8px;">'

        f'For example, a recently reported functional '
        f'water point may receive a recommendation to '
        f'defer inspection despite having a high '
        f'predicted risk.'

        f'</div>'

        f'</div>',

        unsafe_allow_html=True

    )

    st.caption(
        "The report-aware rules are operational "
        "assumptions, not independently validated "
        "model outputs. They do not alter predicted "
        "probabilities, map probability colors, model "
        "rankings or test-set performance."
    )


# 9. Route the sidebar buttons to the correct page. Do not change this section
# when adding the remaining three pages.
page = render_navigation()
if page == PAGES[0]:
    render_overview()
elif page == PAGES[1]:
    render_strategy()
elif page == PAGES[2]:
    render_performance()
else:
    render_limitations()
