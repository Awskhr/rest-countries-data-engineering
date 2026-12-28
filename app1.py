import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Countries Dashboard", layout="wide")
st.title("Countries Data Dashboard")

df = pd.read_csv("countrydf_features.csv")

country_col = "name" if "name" in df.columns else df.columns[0]

st.sidebar.header("Filter")
if "region" in df.columns:
    regions = sorted(df["region"].dropna().unique())
    selected = st.sidebar.multiselect("Choose Region:", regions, default=regions)
    df_filtered = df[df["region"].isin(selected)]
else:
    df_filtered = df

st.subheader("1. Filterable Table")
st.dataframe(df_filtered)

st.subheader("2. Interactive Charts")

fig1 = px.scatter(
    df_filtered,
    x="log_area",
    y="population",
    hover_name=country_col,
    log_y=True,
    title="Area vs Population"
)
st.plotly_chart(fig1, use_container_width=True)

fig2 = px.histogram(
    df_filtered,
    x="num_borders",
    title="Number of Borders"
)
st.plotly_chart(fig2, use_container_width=True)

top10 = df_filtered.nlargest(10, "population_density")
fig3 = px.bar(
    top10,
    x=country_col,
    y="population_density",
    title="Top 10 Countries by Population Density"
)
st.plotly_chart(fig3, use_container_width=True)

st.subheader("3. Linear Regression Model Output")

features = ["area_kilometers", "num_languages", "num_currencies", "num_borders"]
model_data = df[features + ["population", country_col]].dropna()

X = model_data[features]
y = model_data["population"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)

col1, col2, col3 = st.columns(3)
col1.metric("MAE", f"{mean_absolute_error(y_test, predictions):,.0f}")
col2.metric("RMSE", f"{mean_squared_error(y_test, predictions) ** 0.5:,.0f}")
col3.metric("R2", f"{r2_score(y_test, predictions):.3f}")

results = pd.DataFrame({
    "Country": model_data.loc[X_test.index, country_col],
    "Actual": y_test,
    "Predicted": predictions
})

fig_model = px.scatter(
    results,
    x="Actual",
    y="Predicted",
    hover_name="Country",
    title="Actual vs Predicted Population"
)
st.plotly_chart(fig_model, use_container_width=True)

st.subheader("4. Data Ethics")
st.write(
    "Although the REST Countries API contains aggregated country-level data rather than personal information, "
    "fields such as borders, sovereignty, and region classifications can be political and reflect disputed territories. "
    "Population data may also be outdated or uneven across countries, so findings based on this data should be interpreted carefully."
)
