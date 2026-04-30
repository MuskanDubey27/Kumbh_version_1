import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

import plotly.express as px

st.set_page_config(page_title="Kumbh AI Dashboard", layout="wide")

st.title("🕉️ Kumbh Mela AI Analytics Dashboard")


@st.cache_data
def load_data():
    return pd.read_csv("kumbh_final_dataset.csv")

df = load_data()

st.sidebar.title("Navigation")
section = st.sidebar.radio("Go to", [
    "Dataset Overview",
    "Topic Insights",
    "Timeline Analysis",
    "AI Clustering",
    "Predictions 2027",
    "Hidden Risks",
    "Recommendations"
])


if section == "Dataset Overview":
    st.subheader("Dataset Preview")
    st.dataframe(df.head(50))
    st.write("Total Articles:", len(df))

elif section == "Topic Insights":
    st.subheader("Topic Distribution")

    topic_counts = df["Topic"].value_counts()

    fig, ax = plt.subplots()
    topic_counts.plot(kind="bar", ax=ax)
    plt.xticks(rotation=45)

    st.pyplot(fig)

    st.markdown("### 📊 Insights")
    st.write("""
    - Crowd Management is the dominant issue  
    - Infrastructure problems occur mostly before event  
    - Health & sanitation increase during peak  
    """)


elif section == "Timeline Analysis":
    st.subheader("Phase vs Topic")

    timeline = pd.crosstab(df["Phase"], df["Topic"])

    fig, ax = plt.subplots()
    timeline.plot(kind="bar", stacked=True, ax=ax)

    st.pyplot(fig)

    st.markdown("### ⏳ Insights")
    st.write("""
    - Before → Infrastructure & planning  
    - During → Crowd & safety issues  
    - After → Sanitation challenges  
    """)

elif section == "AI Clustering":
    st.subheader("🤖 AI Clustering with Scatter Visualization")


    vectorizer = TfidfVectorizer(stop_words="english")
    X = vectorizer.fit_transform(df["Headline"])

    # KMeans clustering
    kmeans = KMeans(n_clusters=3, random_state=42)
    df["Cluster"] = kmeans.fit_predict(X)

    
    X_dense = X.toarray()

    
    pca = PCA(n_components=2)
    reduced_data = pca.fit_transform(X_dense)

    df["x"] = reduced_data[:, 0]
    df["y"] = reduced_data[:, 1]

    
    st.subheader("📍 Static Cluster Plot")

    fig, ax = plt.subplots()

    for cluster in sorted(df["Cluster"].unique()):
        cluster_data = df[df["Cluster"] == cluster]
        ax.scatter(cluster_data["x"], cluster_data["y"], label=f"Cluster {cluster}", alpha=0.6)

    ax.set_title("Cluster Visualization (PCA)")
    ax.legend()

    st.pyplot(fig)

  
    st.subheader("🔥 Interactive Cluster Plot")

    fig2 = px.scatter(
        df,
        x="x",
        y="y",
        color=df["Cluster"].astype(str),
        hover_data=["Headline"],
        title="Interactive Cluster Visualization"
    )

    st.plotly_chart(fig2, use_container_width=True)

    # Cluster counts
    st.subheader("Cluster Distribution")
    st.write(df["Cluster"].value_counts())

    # Interpretation
    st.markdown("### 📊 Cluster Meaning")
    st.write("""
    - Cluster 0 → Crowd & Safety  
    - Cluster 1 → Infrastructure & Governance  
    - Cluster 2 → Health & Sanitation  
    """)


elif section == "Predictions 2027":
    st.subheader("🔮 Predictions for Nashik Kumbh 2027")

    st.markdown("""
    ### ⚠️ High Risk Areas:
    - Crowd Overload (12+ crore expected)
    - Traffic congestion
    - Infrastructure stress

    ### 🌡️ Weather Risks:
    - Heatstroke
    - Dehydration
    - Water shortage

    ### 📊 Expected Pattern:
    - Before → Planning issues  
    - During → Peak chaos  
    - After → Waste overload  
    """)


elif section == "Hidden Risks":
    st.subheader("🚨 Critical Hidden Risk")

    st.markdown("""
    ### 🔥 Micro-Level Bottlenecks

    Small choke points can trigger:
    - Stampedes
    - Panic waves
    - Fatal crowd pressure

    📍 Examples:
    - Narrow lanes
    - Ghat entries
    - Temporary structures

    👉 Most dangerous because they are under-monitored.
    """)


elif section == "Recommendations":
    st.subheader("💡 Recommendations")

    st.markdown("""
    ### 🧠 AI Solutions
    - Real-time crowd monitoring
    - Predictive congestion alerts

    ### 🚧 Infrastructure
    - Expand entry/exit routes
    - Smart traffic systems

    ### 🚑 Health
    - Mobile hospitals
    - Hydration stations

    ### 🚽 Sanitation
    - Real-time waste tracking
    - Increase toilet capacity

    ### 🚨 Safety
    - AI surveillance
    - Emergency evacuation planning
    """)