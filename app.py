import io
from datetime import date
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

st.set_page_config(
    page_title="Tricycle Passenger Demand Dashboard",
    page_icon="🚲",
    layout="wide"
)

REQUIRED_COLUMNS = [
    "Observation ID", "Date of Observation", "Selected Area",
    "Time Period", "Observation Interval", "Passenger Count",
    "Number of Tricycle Trips"
]

@st.cache_data
def make_demo_data():
    """Create clearly labeled demonstration records; replace with collected data."""
    rng = np.random.default_rng(42)
    areas = ["Poblacion", "San Andres", "Consuelo", "Libertad"]
    periods = ["Morning", "Afternoon", "Evening"]
    rows = []
    start = pd.Timestamp("2026-10-01")
    for i in range(240):
        area = rng.choice(areas)
        period = rng.choice(periods, p=[0.35, 0.35, 0.30])
        area_factor = {"Poblacion": 1.35, "San Andres": 1.10, "Consuelo": 0.85, "Libertad": 0.70}[area]
        time_factor = {"Morning": 1.15, "Afternoon": 1.25, "Evening": 0.90}[period]
        trips = max(1, int(rng.poisson(5 * area_factor * time_factor)))
        passengers = max(0, int(rng.poisson(2.2 * trips * area_factor)))
        day = start + pd.Timedelta(days=int(rng.integers(0, 42)))
        interval = rng.choice(["15 minutes", "30 minutes", "1 hour"])
        rows.append({
            "Observation ID": f"OBS-{i+1:03d}",
            "Date of Observation": day.date(),
            "Selected Area": area,
            "Time Period": period,
            "Observation Interval": interval,
            "Passenger Count": passengers,
            "Number of Tricycle Trips": trips
        })
    return pd.DataFrame(rows)

def prepare_data(raw):
    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    df["Date of Observation"] = pd.to_datetime(df["Date of Observation"], errors="coerce")
    df["Passenger Count"] = pd.to_numeric(df["Passenger Count"], errors="coerce")
    df["Number of Tricycle Trips"] = pd.to_numeric(df["Number of Tricycle Trips"], errors="coerce")
    df["Selected Area"] = df["Selected Area"].astype("string").str.strip()
    df["Time Period"] = df["Time Period"].astype("string").str.strip()
    df = df.dropna(subset=[
        "Date of Observation", "Selected Area", "Time Period",
        "Passenger Count", "Number of Tricycle Trips"
    ])
    df = df[(df["Passenger Count"] >= 0) & (df["Number of Tricycle Trips"] >= 0)]
    return df

st.title("🚲 Tricycle Passenger Demand Dashboard")
st.caption("K-Means Clustering | Selected Areas of Bunawan, Agusan del Sur")

with st.sidebar:
    st.header("Data Source")
    uploaded = st.file_uploader("Upload your observation dataset (CSV)", type=["csv"])
    st.caption("Required columns are listed in the README. If no file is uploaded, demonstration data will be used.")
    st.divider()
    st.header("Clustering Settings")
    k = st.slider("Number of clusters (K)", min_value=2, max_value=8, value=3)
    st.caption("Clustering uses Passenger Count and Number of Tricycle Trips.")

try:
    raw = pd.read_csv(uploaded) if uploaded is not None else make_demo_data()
    df = prepare_data(raw)
except Exception as exc:
    st.error(f"Unable to load the dataset: {exc}")
    st.stop()

if df.empty:
    st.warning("No valid records were found. Check your CSV values and required columns.")
    st.stop()

if uploaded is None:
    st.info("You are viewing demonstration data, not actual field observations. Upload your collected CSV before using the results in your research.")

# Cluster the complete cleaned dataset before applying display filters.
features = df[["Passenger Count", "Number of Tricycle Trips"]].astype(float)
unique_rows = features.drop_duplicates().shape[0]
effective_k = min(k, unique_rows, len(df))
if effective_k < 2:
    st.warning("At least two distinct observations are needed for K-Means clustering.")
    df["Cluster"] = 0
    silhouette = None
else:
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    model = KMeans(n_clusters=effective_k, random_state=42, n_init=10)
    df["Cluster"] = model.fit_predict(scaled)
    silhouette = silhouette_score(scaled, df["Cluster"]) if len(df) > effective_k else None

# Filters
with st.sidebar:
    st.divider()
    st.header("Dashboard Filters")
    areas = sorted(df["Selected Area"].dropna().unique().tolist())
    selected_areas = st.multiselect("Selected Area", areas, default=areas)
    periods = sorted(df["Time Period"].dropna().unique().tolist())
    selected_periods = st.multiselect("Time Period", periods, default=periods)
    min_date = df["Date of Observation"].min().date()
    max_date = df["Date of Observation"].max().date()
    date_range = st.date_input("Date Range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
    cluster_values = sorted(df["Cluster"].unique().tolist())
    selected_clusters = st.multiselect("Cluster", cluster_values, default=cluster_values)

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date = end_date = date_range

filtered = df[
    df["Selected Area"].isin(selected_areas)
    & df["Time Period"].isin(selected_periods)
    & df["Date of Observation"].dt.date.between(start_date, end_date)
    & df["Cluster"].isin(selected_clusters)
].copy()

# KPI row
c1, c2, c3, c4 = st.columns(4)
c1.metric("Observation Records", f"{len(filtered):,}")
c2.metric("Total Passengers", f"{int(filtered['Passenger Count'].sum()):,}")
c3.metric("Total Tricycle Trips", f"{int(filtered['Number of Tricycle Trips'].sum()):,}")
c4.metric("Average Passengers / Record", f"{filtered['Passenger Count'].mean():.1f}" if len(filtered) else "—")

if len(filtered) == 0:
    st.warning("No records match the selected filters. Adjust the filters in the sidebar.")
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs([
    "Overview", "Demand Analysis", "K-Means Clustering", "Data & Reports"
])

with tab1:
    st.subheader("Passenger Demand Overview")
    left, right = st.columns(2)
    by_area = filtered.groupby("Selected Area", as_index=False).agg(
        Passengers=("Passenger Count", "sum"),
        Trips=("Number of Tricycle Trips", "sum")
    ).sort_values("Passengers", ascending=False)
    left.plotly_chart(px.bar(by_area, x="Selected Area", y="Passengers",
                             title="Total Passengers by Selected Area",
                             text_auto=True), use_container_width=True)
    by_period = filtered.groupby("Time Period", as_index=False).agg(
        Passengers=("Passenger Count", "sum")
    )
    right.plotly_chart(px.bar(by_period, x="Time Period", y="Passengers",
                              title="Passenger Activity by Time Period",
                              text_auto=True), use_container_width=True)
    st.subheader("Daily Passenger Activity")
    daily = filtered.groupby(filtered["Date of Observation"].dt.date, as_index=False)["Passenger Count"].sum()
    daily.columns = ["Observation Date", "Passenger Count"]
    st.plotly_chart(px.line(daily, x="Observation Date", y="Passenger Count",
                            markers=True, title="Passenger Count Across Observation Dates"),
                    use_container_width=True)

with tab2:
    st.subheader("Compare Passenger Demand")
    a, b = st.columns(2)
    area_period = filtered.groupby(["Selected Area", "Time Period"], as_index=False).agg(
        Passengers=("Passenger Count", "sum"),
        Trips=("Number of Tricycle Trips", "sum")
    )
    a.plotly_chart(px.bar(area_period, x="Selected Area", y="Passengers", color="Time Period",
                          barmode="group", title="Passenger Count by Area and Time Period"),
                   use_container_width=True)
    b.plotly_chart(px.scatter(filtered, x="Number of Tricycle Trips", y="Passenger Count",
                              color=filtered["Time Period"].astype(str), hover_name="Selected Area",
                              title="Passenger Count vs. Tricycle Trips",
                              labels={"color": "Time Period"}),
                   use_container_width=True)
    st.dataframe(area_period, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("K-Means Cluster Visualization")
    st.caption(f"Current K = {effective_k}. The model groups records using passenger count and number of tricycle trips.")
    cluster_plot = px.scatter(
        filtered, x="Passenger Count", y="Number of Tricycle Trips",
        color=filtered["Cluster"].astype(str), symbol="Time Period",
        hover_data=["Observation ID", "Selected Area", "Date of Observation"],
        title="Observation Groups Identified by K-Means",
        labels={"color": "Cluster"}
    )
    st.plotly_chart(cluster_plot, use_container_width=True)
    profiles = filtered.groupby("Cluster", as_index=False).agg(
        Observations=("Observation ID", "count"),
        Average_Passengers=("Passenger Count", "mean"),
        Average_Trips=("Number of Tricycle Trips", "mean"),
        Total_Passengers=("Passenger Count", "sum")
    )
    profiles[["Average_Passengers", "Average_Trips"]] = profiles[["Average_Passengers", "Average_Trips"]].round(2)
    st.subheader("Cluster Profiles")
    st.dataframe(profiles, use_container_width=True, hide_index=True)
    if silhouette is not None:
        st.metric("Silhouette Score (full cleaned dataset)", f"{silhouette:.3f}")
    else:
        st.caption("Silhouette Score is unavailable for the current dataset and K setting.")
    st.caption("Interpret cluster labels by their average passenger and trip counts; cluster numbers are identifiers, not rankings.")

with tab4:
    st.subheader("Cleaned Observation Records")
    st.dataframe(filtered[REQUIRED_COLUMNS + ["Cluster"]], use_container_width=True, hide_index=True)
    csv_bytes = filtered.to_csv(index=False).encode("utf-8")
    st.download_button("Download filtered records (CSV)", csv_bytes,
                       file_name="tricycle_demand_filtered_records.csv", mime="text/csv")
    report = filtered.groupby(["Selected Area", "Time Period", "Cluster"], as_index=False).agg(
        Observation_Count=("Observation ID", "count"),
        Total_Passengers=("Passenger Count", "sum"),
        Total_Trips=("Number of Tricycle Trips", "sum"),
        Average_Passengers=("Passenger Count", "mean")
    )
    report["Average_Passengers"] = report["Average_Passengers"].round(2)
    st.subheader("Downloadable Summary")
    st.dataframe(report, use_container_width=True, hide_index=True)
    st.download_button("Download demand summary (CSV)", report.to_csv(index=False).encode("utf-8"),
                       file_name="tricycle_demand_summary.csv", mime="text/csv")

st.divider()
st.caption("Research dashboard prototype. Interpret findings using verified field observations and the approved research methodology.")
