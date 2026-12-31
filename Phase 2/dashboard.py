"""Interactive dashboard. Run with: streamlit run dashboard.py"""
import json

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import pycountry
import streamlit as st

from clean import read_table
from features import FEATURES_FILE
from model import METRICS_FILE, PREDICTIONS_FILE

BLUE = "#257de0"
GRAY = "#b8b8b8"
BLUES = ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"]  # light = low, dark = high

METRICS = {
    "Population": "population",
    "Population density (people per km²)": "population_density",
    "Number of languages": "num_languages",
}
POPULATION_STEPS = [0, 10_000, 100_000, 1_000_000, 10_000_000, 100_000_000, 2_000_000_000]


def get_iso3(code):
    """The map needs 3-letter codes, but our data has 2-letter codes."""
    country = pycountry.countries.get(alpha_2=code) if isinstance(code, str) else None
    return country.alpha_3 if country else None


@st.cache_data
def load_data():
    countries = read_table(FEATURES_FILE)
    countries["iso3"] = countries["codes_alpha_2"].apply(get_iso3)
    predictions = read_table(PREDICTIONS_FILE)
    with open(METRICS_FILE) as file:
        metrics = json.load(file)
    return countries, predictions, metrics


def explore_page(df):
    st.header("Explore countries")

    st.sidebar.subheader("Filters")
    all_regions = sorted(df["region"].unique())
    regions = st.sidebar.multiselect("Region", all_regions, default=all_regions)
    low, high = st.sidebar.select_slider(
        "Population", POPULATION_STEPS, value=(POPULATION_STEPS[0], POPULATION_STEPS[-1]),
        format_func=lambda n: f"{n:,}")
    landlocked = st.sidebar.radio("Landlocked", ["All", "Yes", "No"], horizontal=True)

    df = df[df["region"].isin(regions) & df["population"].between(low, high)]
    if landlocked != "All":
        df = df[df["landlocked"] == (landlocked == "Yes")]
    if df.empty:
        st.info("No countries match these filters.")
        return

    label = st.selectbox("Color the map by", list(METRICS))
    draw_map(df, label)

    no_code = df.loc[df["iso3"].isna(), "names_common"].tolist()
    if no_code:
        st.caption("Not on the map because they have no official ISO code: "
                   + ", ".join(no_code) + ". They are still in the table. "
                   "A few tiny territories are too small to be drawn.")

    st.subheader(f"{len(df)} countries and territories")
    table = df[["names_common", "region", "population", "area_kilometers",
                "population_density", "num_languages", "num_currencies", "landlocked"]]
    st.dataframe(table, hide_index=True, column_config={
        "names_common": "Country",
        "region": "Region",
        "population": st.column_config.NumberColumn("Population", format="localized"),
        "area_kilometers": st.column_config.NumberColumn("Area (km²)", format="localized"),
        "population_density": st.column_config.NumberColumn("People per km²", format="%.1f"),
        "num_languages": "Languages",
        "num_currencies": "Currencies",
        "landlocked": "Landlocked",
    })


def draw_map(df, label):
    column = METRICS[label]
    df = df.dropna(subset="iso3")
    if df.empty:
        st.info("None of these countries can be drawn on the map.")
        return
    if column == "num_languages":
        colors, colorbar = df[column], {"title": "Languages"}
    else:
        # A log scale, otherwise India and China hide every other difference
        lowest = 0.1 if column == "population_density" else 1000
        colors = np.log10(df[column].clip(lower=lowest))
        ticks = np.arange(np.log10(lowest), np.ceil(colors.max()) + 1)
        colorbar = {"title": label.split(" (")[0], "tickvals": ticks,
                    "ticktext": [f"≤ {lowest:,}"] + [f"{10 ** t:,.10g}" for t in ticks[1:]]}
    fig = go.Figure(go.Choropleth(
        locations=df["iso3"], z=colors, colorscale=BLUES, colorbar=colorbar,
        marker_line_color="white", marker_line_width=0.5,
        text=df["names_common"], customdata=df[column],
        hovertemplate="<b>%{text}</b><br>" + label + ": %{customdata:,.4~r}<extra></extra>"))
    fig.update_geos(showframe=False, showcoastlines=False, landcolor="#efefef",
                    projection_type="natural earth", resolution=50,
                    projection_rotation_lon=10, lonaxis_range=[-170, 190])
    fig.update_layout(height=480, margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig)


def charts_page(df):
    st.header("Three questions about countries")

    st.subheader("1. Do bigger countries have more people?")
    region = st.selectbox("Highlight a region", sorted(df["region"].unique()))
    data = df[df["population"] > 0].copy()  # a log scale cannot show 0
    data["group"] = np.where(data["region"] == region, region, "Other regions")
    fig = px.scatter(
        data, x="area_kilometers", y="population", log_x=True, log_y=True,
        color="group", color_discrete_map={region: BLUE, "Other regions": GRAY},
        category_orders={"group": ["Other regions", region]}, hover_name="names_common",
        hover_data={"group": False, "region": True},
        labels={"area_kilometers": "Area (km², log scale)",
                "population": "Population (log scale)", "group": "", "region": "Region"})
    fig.update_traces(marker=dict(size=9, line=dict(width=1, color="white")))
    fig.update_xaxes(dtick=1)
    fig.update_yaxes(dtick=1)
    st.plotly_chart(fig)
    strength = np.corrcoef(np.log10(data["area_kilometers"]), np.log10(data["population"]))[0, 1]
    st.write(f"Mostly yes. The correlation between the two log values is {strength:.2f}, "
             "but some countries sit far from the trend.")

    st.subheader("2. Which countries are the most crowded?")
    n = st.slider("How many countries to show", 5, 25, 10)
    top = df.nlargest(n, "population_density")
    fig = px.bar(top, x="population_density", y="names_common", orientation="h",
                 text_auto=",.0f", color_discrete_sequence=[BLUE],
                 labels={"population_density": "People per km²", "names_common": ""})
    fig.update_yaxes(autorange="reversed")  # largest at the top
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(height=120 + 28 * n, bargap=0.35)
    st.plotly_chart(fig)
    st.write(f"{top.iloc[0]['names_common']} is the most crowded. "
             "The top of the list is mostly small territories and city-states.")

    st.subheader("3. Which regions have the most languages per country?")
    order = df.groupby("region")["num_languages"].mean().sort_values(ascending=False)
    fig = px.box(df, x="region", y="num_languages", points="outliers",
                 hover_name="names_common", color_discrete_sequence=[BLUE],
                 category_orders={"region": order.index.tolist()},
                 labels={"region": "", "num_languages": "Languages listed"})
    fig.update_traces(boxmean=True)  # dashed line = average
    st.plotly_chart(fig)
    st.write(f"{order.index[0]} has the highest average ({order.iloc[0]:.1f} languages per "
             "country). The dashed line in each box is the average.")


def model_page(predictions, metrics):
    st.header("Predicting population")
    st.write("A multiple linear regression predicts each country's population from its area, "
             "languages, currencies, land borders, region and UN membership. "
             f"It was trained on {metrics['train_countries']} countries and tested on "
             f"{metrics['test_countries']} countries it had never seen.")

    left, right = st.columns(2)
    left.metric("R² on training data", f"{metrics['train_r2']:.2f}")
    right.metric("R² on testing data", f"{metrics['test_r2']:.2f}")
    st.caption("1 is a perfect score. The two scores are close, so the model works about as "
               "well on new countries as on the ones it learned from.")

    st.subheader("Look up a country")
    names = predictions["names_common"].tolist()
    name = st.selectbox("Country", names, index=names.index("Jordan"))
    row = predictions[predictions["names_common"] == name].iloc[0]
    left, right = st.columns(2)
    left.metric("Actual population", f"{row['population']:,}")
    right.metric("Predicted population", f"{row['predicted_population']:,}")
    st.caption(f"{name} was in the {row['data_set']}ing data.")

    st.subheader("Actual and predicted population of the test countries")
    test = predictions[predictions["data_set"] == "test"]
    values = test[["population", "predicted_population"]]
    ends = [values.min().min(), values.max().max()]
    fig = px.scatter(
        test, x="population", y="predicted_population", log_x=True, log_y=True,
        hover_name="names_common", color_discrete_sequence=[BLUE],
        labels={"population": "Actual population (log scale)",
                "predicted_population": "Predicted population (log scale)"})
    fig.update_traces(marker=dict(size=10, line=dict(width=1, color="white")))
    fig.add_scatter(x=ends, y=ends, mode="lines", line=dict(color="#666666", dash="dash"),
                    hoverinfo="skip", showlegend=False)
    fig.update_xaxes(dtick=1)
    fig.update_yaxes(dtick=1)
    st.plotly_chart(fig)
    st.write("On the dashed line, the prediction is exactly right. Above it the model guessed "
             "too high, and below it too low. The model relies heavily on area, so it is far "
             "too low for crowded Hong Kong and far too high for Namibia, which is mostly desert.")


def main():
    st.set_page_config(page_title="Countries dashboard", layout="wide")
    try:
        countries, predictions, metrics = load_data()
    except FileNotFoundError:
        st.error("Data files are missing. Run this first: python run_pipeline.py")
        return

    page = st.sidebar.radio("Page", ["Explore", "Charts", "Model"])
    if page == "Explore":
        explore_page(countries)
    elif page == "Charts":
        charts_page(countries)
    else:
        model_page(predictions, metrics)


main()
