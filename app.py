
import json
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
from catboost import CatBoostClassifier


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="LoanWise | Credit Intelligence",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "catboost_model.cbm"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"


# ==========================================
# 3. LOAD MODEL AND METADATA
# ==========================================

@st.cache_resource
def load_model():
    model = CatBoostClassifier()
    model.load_model(str(MODEL_PATH))
    return model


@st.cache_data
def load_metadata():
    with open(METADATA_PATH, "r") as file:
        metadata = json.load(file)
    return metadata


try:
    model = load_model()
    metadata = load_metadata()
    model_status = True

except Exception as e:
    model_status = False
    error_message = str(e)


# ==========================================
# 4. CUSTOM CSS - DARK THEME
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #263247;
}

[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #F8FAFC;
}

p {
    color: #CBD5E1;
}

div[data-testid="stMetric"] {
    background-color: #151F32;
    border: 1px solid #263247;
    padding: 18px;
    border-radius: 12px;
}

div[data-testid="stMetricLabel"] {
    color: #94A3B8;
}

div[data-testid="stMetricValue"] {
    color: #F8FAFC;
}

.stButton > button {
    background-color: #2563EB;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.5rem 1rem;
}

.stButton > button:hover {
    background-color: #1D4ED8;
    color: white;
}

hr {
    border-color: #263247;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 5. SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.markdown("# 💳 LoanWise")

    st.caption("CREDIT INTELLIGENCE PLATFORM")

    st.divider()

    selected_page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Prediction",
            "Model Performance",
            "Explainability",
            "Batch Prediction"
        ],
        label_visibility="visible"
    )

    st.divider()

    if model_status:
        st.success("CatBoost Model Loaded")
    else:
        st.error("Model Loading Failed")

    st.caption("Version 1.0.0")

    st.markdown("---")

    st.caption(
        "LoanWise is an educational machine learning project."
    )


# ==========================================
# 6. OVERVIEW PAGE
# ==========================================

if selected_page == "Overview":

    st.title("Credit Intelligence Dashboard")

    st.markdown(
        "Welcome to **LoanWise**, an explainable "
        "machine learning system for loan-related "
        "classification."
    )

    st.markdown("---")

    if not model_status:
        st.error(
            f"Unable to load model or metadata: {error_message}"
        )
        st.stop()

    # KPI SECTION

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Training Records",
        "58,645"
    )

    col2.metric(
        "Input Features",
        len(metadata["feature_columns"])
    )

    col3.metric(
        "Model",
        metadata["model_name"]
    )

    col4.metric(
        "Model Status",
        "Active"
    )

    st.markdown("---")

    # MODEL INFORMATION

    left_col, right_col = st.columns([1.3, 1])

    with left_col:

        st.subheader("About LoanWise")

        st.write(
            """
            LoanWise is a machine learning application
            designed to demonstrate loan-related
            classification using the CatBoost algorithm.

            The application integrates predictive modeling,
            model evaluation, and explainable AI to help
            users understand model outputs.
            """
        )

        st.info(
            "The dataset is synthetic and this application "
            "is an educational demonstration, not a real "
            "banking or credit approval system."
        )

    with right_col:

        st.subheader("Model Information")

        st.write("**Algorithm:** CatBoost Classifier")

        st.write(
            f"**Number of Features:** "
            f"{len(metadata['feature_columns'])}"
        )

        st.write(
            f"**Numerical Features:** "
            f"{len(metadata['numerical_features'])}"
        )

        st.write(
            f"**Categorical Features:** "
            f"{len(metadata['categorical_features'])}"
        )

        st.write(
            f"**Candidate Threshold:** "
            f"{metadata['threshold']:.2f}"
        )

    st.markdown("---")

    # TARGET DISTRIBUTION

    st.subheader("Training Target Distribution")

    target_data = pd.DataFrame({
        "Class": ["Class 0", "Class 1"],
        "Records": [50295, 8350]
    })

    chart_col, info_col = st.columns([1.4, 1])

    with chart_col:

        fig = px.pie(
            target_data,
            names="Class",
            values="Records",
            hole=0.65,
            color_discrete_sequence=[
                "#3B82F6",
                "#F59E0B"
            ]
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0B1120",
            plot_bgcolor="#0B1120",
            font_color="#E2E8F0",
            legend_title_text="Target Class"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with info_col:

        st.metric(
            "Class 0",
            "50,295",
            "85.76%"
        )

        st.metric(
            "Class 1",
            "8,350",
            "14.24%"
        )

        st.caption(
            "Target labels are displayed neutrally because "
            "their real-world semantics have not yet "
            "been independently verified."
        )


# ==========================================
# 7. OTHER PAGE PLACEHOLDERS
# ==========================================

elif selected_page == "Prediction":

    st.title("Loan Prediction")

    st.write(
        "Predict a classification result using the "
        "trained CatBoost model."
    )

    st.info(
        "The prediction form will be implemented "
        "in the next development stage."
    )


elif selected_page == "Model Performance":

    st.title("Model Performance")

    st.write(
        "Evaluate the performance of the trained "
        "CatBoost classification model."
    )

    st.info(
        "Performance metrics, confusion matrix, "
        "and ROC curve will be added here."
    )


elif selected_page == "Explainability":

    st.title("Explainable AI")

    st.write(
        "Understand how individual features contribute "
        "to model predictions."
    )

    st.info(
        "SHAP feature importance and individual "
        "prediction explanations will be implemented here."
    )


elif selected_page == "Batch Prediction":

    st.title("Batch Prediction")

    st.write(
        "Upload a CSV file to generate predictions "
        "for multiple records."
    )

    st.info(
        "CSV upload and downloadable prediction results "
        "will be implemented in the next stage."
    )


# ==========================================
# 8. FOOTER
# ==========================================

st.markdown("---")

st.caption(
    "LoanWise | Explainable Loan Classification System | "
    "Educational Project"
)
