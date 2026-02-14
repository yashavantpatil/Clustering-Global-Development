import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

# ---------------- PAGE SETTINGS ----------------
st.set_page_config(
    page_title="Global Development Dashboard",
    layout="wide"
)

# ---------------- LOAD FILES ----------------
model = joblib.load("kmeans_model (1).pkl")
scaler = joblib.load("scaler.pkl")
features = joblib.load("features (1).pkl")

df = pd.read_excel("final_clustering_data.xlsx")   # <-- put your dataset name here

df = pd.read_excel("final_clustering_data.xlsx")

# -------- STRONG DATA CLEANING --------
for col in features:
    # Convert to string first
    df[col] = df[col].astype(str)

    # Remove % sign
    df[col] = df[col].str.replace('%', '', regex=False)

    # Remove commas (1,000 → 1000)
    df[col] = df[col].str.replace(',', '', regex=False)

    # Remove dollar sign if present
    df[col] = df[col].str.replace('$', '', regex=False)

    # Convert to float
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Fill any NaN created during conversion
df[features] = df[features].fillna(0)


# Create cluster column using saved model
scaled_data = scaler.transform(df[features])
df["Cluster"] = model.predict(scaled_data)


# ---------------- TITLE ----------------
st.markdown(
    "<h1 style='text-align:center;'>🌍 Global Development Categorization Dashboard</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center;'>Interactive ML dashboard for global socio-economic analysis</p>",
    unsafe_allow_html=True
)

# ---------------- SIDEBAR ----------------
st.sidebar.header("📊 Dashboard Controls")

k = st.sidebar.slider("Number of Clusters (k)", 2, 6, 3)

country = st.sidebar.selectbox(
    "Select Country",
    df["Country"].unique()
)

selected_features = st.sidebar.multiselect(
    "Select Indicators",
    features,
    default=features[:4]
)

# ---------------- METRICS ROW ----------------
col1, col2, col3 = st.columns(3)

col1.metric("🌍 Countries", len(df))
col3.metric("📊 Silhouette Score", "0.2292")  # replace with your value



# ---------------- COUNTRY DETAILS ----------------
st.subheader(f"📌 Details for {country}")

country_data = df[df["Country"] == country]

st.dataframe(country_data[selected_features])

# ---------------- PREDICTION SECTION ----------------

st.subheader("🌍 Predict Country Category (Auto)")

country_data = df[df["Country"] == country]

if not country_data.empty:
    cluster = int(country_data["Cluster"].values[0])

    if cluster == 0:
        status = "Developed"
    elif cluster == 1:
        status = "Developing"
    else:
        status = "Underdeveloped"

    st.success(f"{country} is classified as: {status}")


    # ---------------- PIE CHART: COUNTRY DISTRIBUTION ----------------
st.subheader("🌍 Global Distribution of Countries by Development Status")

# Count number of countries in each category
status_counts = df["Development_Status"].value_counts().reset_index()
status_counts.columns = ["Development_Status", "Count"]

# Create pie chart
pie_fig = px.pie(
    status_counts,
    names="Development_Status",
    values="Count",
    color="Development_Status",
    color_discrete_map={
        "Developed": "#1f77b4",       # Blue
        "Developing": "#8c564b",      # Brown
        "Underdeveloped": "#17becf"   # Cyan
    },
    title="Country Distribution by Development Status"
)

pie_fig.update_traces(textinfo="percent+label")

st.plotly_chart(pie_fig, use_container_width=True)



# Load final clustered file from notebook
df = pd.read_excel("final_clustering_data.xlsx")


fig = px.choropleth(
    df,
    locations="Country",
    locationmode="country names",
    color="Development_Status",   # IMPORTANT COLUMN
    hover_name="Country",
    title="World Development Status (Clustering)",
    color_discrete_map={
        "Developed": "#1f77b4",        # Blue
        "Developing": "#8c564b",       # Brown
        "Underdeveloped": "#17becf"    # Cyan
    }
)

fig.update_layout(
    legend_title="Development Status",
    margin=dict(l=0, r=0, t=50, b=0)
)

st.plotly_chart(fig, use_container_width=True)


st.info("""
Cluster Meaning:
        
• Developed → High GDP, High Life Expectancy, Low Birth Rate  
• Developing → Medium indicators  
• Underdeveloped → Low GDP, High Infant Mortality
""")


st.subheader("📊 Suggestions for Improvement")

if status == "Underdeveloped":
    st.warning("""
    Underdeveloped Country Suggestions:
    
    • Increase investment in primary healthcare  
    • Improve education access and literacy rate  
    • Reduce infant mortality through medical support  
    • Improve internet and digital connectivity  
    • Support agriculture and basic infrastructure  
    • Create employment opportunities  
    """)

elif status == "Developing":
    st.info("""
   Developing Country Suggestions:
    
    • Improve industrialization and manufacturing  
    • Increase healthcare spending  
    • Promote startups and ease of doing business  
    • Improve higher education and skills training  
    • Expand digital economy and technology adoption  
    """)

else:
    st.success("""
    Developed Country Suggestions:
    
    • Focus on innovation and AI technology  
    • Reduce carbon emissions  
    • Invest in research and development  
    • Improve sustainability and green energy  
    """)
