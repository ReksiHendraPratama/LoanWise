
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

    st.markdown(
        "Enter applicant information to generate "
        "a prediction using the trained CatBoost model."
    )

    st.markdown("---")

    if not model_status:
        st.error("CatBoost model is not available.")
        st.stop()

    st.subheader("Applicant Information")

    with st.form("loan_prediction_form"):

        # PERSONAL INFORMATION
        st.markdown("### 1. Personal Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            person_age = st.number_input(
                "Age",
                min_value=18,
                max_value=100,
                value=25,
                step=1
            )

        with col2:
            person_income = st.number_input(
                "Annual Income ($)",
                min_value=0,
                value=50000,
                step=1000
            )

        with col3:
            person_emp_length = st.number_input(
                "Employment Length (Years)",
                min_value=0.0,
                max_value=50.0,
                value=3.0,
                step=0.5
            )

        st.markdown("---")

        # LOAN INFORMATION
        st.markdown("### 2. Loan Information")

        col1, col2 = st.columns(2)

        with col1:
            person_home_ownership = st.selectbox(
                "Home Ownership",
                ["RENT", "MORTGAGE", "OWN", "OTHER"]
            )

            loan_intent = st.selectbox(
                "Loan Intent",
                [
                    "PERSONAL",
                    "EDUCATION",
                    "MEDICAL",
                    "VENTURE",
                    "HOMEIMPROVEMENT",
                    "DEBTCONSOLIDATION"
                ]
            )

            loan_grade = st.selectbox(
                "Loan Grade",
                ["A", "B", "C", "D", "E", "F", "G"]
            )

        with col2:
            loan_amnt = st.number_input(
                "Loan Amount ($)",
                min_value=500,
                max_value=35000,
                value=10000,
                step=500
            )

            loan_int_rate = st.number_input(
                "Interest Rate (%)",
                min_value=0.0,
                max_value=30.0,
                value=10.0,
                step=0.1
            )

            loan_percent_income = st.number_input(
                "Loan-to-Income Ratio",
                min_value=0.0,
                max_value=1.0,
                value=0.20,
                step=0.01,
                format="%.2f"
            )

        st.markdown("---")

        # CREDIT HISTORY
        st.markdown("### 3. Credit History")

        col1, col2 = st.columns(2)

        with col1:
            cb_person_default_on_file = st.selectbox(
                "Previous Default on File",
                ["N", "Y"]
            )

        with col2:
            cb_person_cred_hist_length = st.number_input(
                "Credit History Length (Years)",
                min_value=2,
                max_value=30,
                value=4,
                step=1
            )

        st.markdown("---")

        submitted = st.form_submit_button(
            "Predict Loan Class",
            use_container_width=True
        )

    # PREDICTION PROCESS
    if submitted:

        input_data = {
            "person_age": person_age,
            "person_income": person_income,
            "person_home_ownership": person_home_ownership,
            "person_emp_length": person_emp_length,
            "loan_intent": loan_intent,
            "loan_grade": loan_grade,
            "loan_amnt": loan_amnt,
            "loan_int_rate": loan_int_rate,
            "loan_percent_income": loan_percent_income,
            "cb_person_default_on_file": cb_person_default_on_file,
            "cb_person_cred_hist_length": cb_person_cred_hist_length
        }

        # Apply the same cleaning rules as training
        if person_age > 100:
            input_data["person_age"] = float("nan")

        if person_emp_length > 50:
            input_data["person_emp_length"] = float("nan")

        # Follow the exact training feature order
        input_df = pd.DataFrame(
            [input_data],
            columns=metadata["feature_columns"]
        )

        try:
            probabilities = model.predict_proba(input_df)[0]

            class_0_probability = float(probabilities[0])
            class_1_probability = float(probabilities[1])

            threshold = metadata["threshold"]

            predicted_class = (
                1 if class_1_probability >= threshold else 0
            )

            st.markdown("---")
            st.subheader("Prediction Result")

            result_col, probability_col = st.columns(2)

            with result_col:
                st.metric(
                    "Predicted Class",
                    f"Class {predicted_class}"
                )

            with probability_col:
                st.metric(
                    "Class 1 Probability",
                    f"{class_1_probability * 100:.2f}%"
                )

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Class 0 Probability",
                    f"{class_0_probability * 100:.2f}%"
                )

            with col2:
                st.metric(
                    "Decision Threshold",
                    f"{threshold:.2f}"
                )

            st.markdown("### Prediction Probabilities")

            st.progress(class_0_probability)

            st.caption(
                f"Class 0: {class_0_probability * 100:.2f}%"
            )

            st.progress(class_1_probability)

            st.caption(
                f"Class 1: {class_1_probability * 100:.2f}%"
            )

            st.warning(
                "Class 0 and Class 1 are neutral labels. "
                "Their real-world meanings have not yet "
                "been independently verified. "
                "This result is for educational purposes only."
            )

        except Exception as e:
            st.error(f"Prediction failed: {str(e)}")




elif selected_page == "Model Performance":

    st.title("Model Performance")

    st.markdown(
        "Evaluation results of the trained CatBoost "
        "classification model."
    )

    st.markdown("---")

    # PERFORMANCE METRICS
    st.subheader("Evaluation Metrics")

    col1, col2, col3, col4, col5 = st.columns(5)

    metrics = {
        "Accuracy": 0.928,
        "Precision": 0.711,
        "Recall": 0.837,
        "F1-Score": 0.769,
        "ROC-AUC": 0.958
    }

    columns = [col1, col2, col3, col4, col5]

    for column, (name, value) in zip(
        columns, metrics.items()
    ):
        column.metric(name, f"{value * 100:.1f}%")

    st.markdown("---")

    # METRICS CHART
    st.subheader("Performance Overview")

    metrics_df = pd.DataFrame({
        "Metric": list(metrics.keys()),
        "Score": list(metrics.values())
    })

    fig_metrics = px.bar(
        metrics_df,
        x="Metric",
        y="Score",
        text=metrics_df["Score"].apply(
            lambda x: f"{x * 100:.1f}%"
        ),
        color="Score",
        color_continuous_scale="Blues",
        range_y=[0, 1]
    )

    fig_metrics.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0B1120",
        font_color="#E2E8F0",
        showlegend=False,
        yaxis_title="Score",
        xaxis_title=""
    )

    st.plotly_chart(
        fig_metrics,
        use_container_width=True
    )

    st.markdown("---")

    # CONFUSION MATRIX
    st.subheader("Confusion Matrix")

    confusion_matrix = [
        [9490, 569],
        [272, 1398]
    ]

    fig_cm = px.imshow(
        confusion_matrix,
        text_auto=True,
        x=["Predicted Class 0", "Predicted Class 1"],
        y=["Actual Class 0", "Actual Class 1"],
        color_continuous_scale="Blues",
        aspect="auto"
    )

    fig_cm.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0B1120",
        font_color="#E2E8F0",
        coloraxis_showscale=False
    )

    st.plotly_chart(
        fig_cm,
        use_container_width=True
    )

    st.markdown("---")

    # CLASSIFICATION REPORT
    st.subheader("Classification Report")

    report_df = pd.DataFrame({
        "Class": ["Class 0", "Class 1"],
        "Precision": [0.97, 0.71],
        "Recall": [0.94, 0.84],
        "F1-Score": [0.96, 0.77],
        "Support": [10059, 1670]
    })

    st.dataframe(
        report_df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    # INTERPRETATION
    st.subheader("Performance Interpretation")

    st.write(
        """
        **1. Accuracy**

        CatBoost achieved 92.8% accuracy on the
        validation dataset.

        **2. Precision**

        The model achieved 71.1% precision for
        Class 1 predictions.

        **3. Recall**

        The model achieved 83.7% recall for Class 1,
        indicating that it identified a large proportion
        of actual Class 1 observations.

        **4. ROC-AUC**

        The ROC-AUC score of 95.8% indicates strong
        discrimination between the two target classes.
        """
    )

    st.info(
        "All metrics are based on the validation dataset. "
        "Class 0 and Class 1 are neutral labels because "
        "their real-world meanings have not been verified."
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
