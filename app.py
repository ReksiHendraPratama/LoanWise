
import json
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
from catboost import CatBoostClassifier, Pool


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
        
        st.session_state["last_prediction_input"] = input_df.copy()

        try:
            probabilities = model.predict_proba(input_df)[0]

            class_0_probability = float(probabilities[0])
            class_1_probability = float(probabilities[1])

            threshold = metadata["threshold"]

            predicted_class = (
                1 if class_1_probability >= threshold else 0
            )
            st.session_state["last_predicted_class"] = predicted_class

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

    st.markdown(
        "Understand how CatBoost uses applicant features "
        "to generate its predictions."
    )

    st.markdown("---")

    if not model_status:
        st.error("CatBoost model is not available.")
        st.stop()

    # ======================================
    # GLOBAL FEATURE IMPORTANCE
    # ======================================

    st.subheader("Global Feature Importance")

    st.write(
        "This chart shows the relative importance "
        "of features across the trained CatBoost model."
    )

    importance_values = model.get_feature_importance(
        type="FeatureImportance"
    )

    importance_df = pd.DataFrame({
        "Feature": metadata["feature_columns"],
        "Importance": importance_values
    }).sort_values(
        "Importance",
        ascending=True
    )

    fig_importance = px.bar(
        importance_df,
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale="Blues"
    )

    fig_importance.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0B1120",
        font_color="#E2E8F0",
        coloraxis_showscale=False,
        yaxis_title="",
        xaxis_title="Feature Importance"
    )

    st.plotly_chart(
        fig_importance,
        use_container_width=True
    )

    st.caption(
        "Feature importance represents the model's "
        "relative feature importance. It does not "
        "indicate causation or the direction of influence."
    )

    st.markdown("---")

    # ======================================
    # INDIVIDUAL SHAP EXPLANATION
    # ======================================

    st.subheader("Individual Prediction Explanation")

    st.write(
        "SHAP values explain how each feature contributes "
        "to an individual prediction."
    )

    if "last_prediction_input" not in st.session_state:

        st.warning(
            "No prediction data found. "
            "Please make a prediction first on the "
            "Prediction page."
        )

    else:

        input_df = st.session_state[
            "last_prediction_input"
        ]

        try:

            shap_pool = Pool(
                data=input_df,
                cat_features=metadata["categorical_features"]
            )

            shap_values = model.get_feature_importance(
                data=shap_pool,
                type="ShapValues"
            )

            feature_contributions = shap_values[0][:-1]

            expected_value = shap_values[0][-1]

            shap_df = pd.DataFrame({
                "Feature": metadata["feature_columns"],
                "SHAP Value": feature_contributions
            })

            shap_df["Absolute SHAP"] = (
                shap_df["SHAP Value"].abs()
            )

            shap_df = shap_df.sort_values(
                "Absolute SHAP",
                ascending=True
            )

            # SHAP CONTRIBUTION CHART

            st.markdown("### Feature Contributions")

            fig_shap = px.bar(
                shap_df,
                x="SHAP Value",
                y="Feature",
                orientation="h",
                color="SHAP Value",
                color_continuous_scale=[
                    "#3B82F6",
                    "#94A3B8",
                    "#F59E0B"
                ],
                color_continuous_midpoint=0
            )

            fig_shap.update_layout(
                template="plotly_dark",
                paper_bgcolor="#0B1120",
                plot_bgcolor="#0B1120",
                font_color="#E2E8F0",
                coloraxis_showscale=False,
                xaxis_title="SHAP Contribution",
                yaxis_title=""
            )

            fig_shap.add_vline(
                x=0,
                line_dash="dash",
                line_color="white"
            )

            st.plotly_chart(
                fig_shap,
                use_container_width=True
            )

            # TOP CONTRIBUTING FEATURES

            st.markdown("### Top Contributing Features")

            top_features = shap_df.sort_values(
                "Absolute SHAP",
                ascending=False
            ).head(5).sort_values(
                "Absolute SHAP",
                ascending=True
            )

            for _, row in top_features.iterrows():

                direction = (
                    "Positive contribution"
                    if row["SHAP Value"] > 0
                    else "Negative contribution"
                )

                st.write(
                    f"**{row['Feature']}**: "
                    f"{row['SHAP Value']:.4f} "
                    f"({direction})"
                )

            st.markdown("---")

            st.markdown("### SHAP Base Value")

            st.metric(
                "Expected Model Output (Log Odds)",
                f"{expected_value:.4f}"
            )

            st.metric(
                "Model Output (Log Odds)",
                f"{shap_values[0][-1] + feature_contributions.sum():.4f}"
            )

            st.info(
                "Positive SHAP values increase the model's "
                "output toward Class 1, while negative SHAP "
                "values decrease it. These are contributions "
                "to the model output in log-odds space, "
                "not causal effects."
            )

        except Exception as e:

            st.error(
                f"Unable to calculate SHAP values: {str(e)}"
            )



elif selected_page == "Batch Prediction":

    st.title("Batch Prediction")

    st.markdown(
        "Upload a CSV file containing applicant records "
        "to generate predictions using CatBoost."
    )

    st.markdown("---")

    if not model_status:
        st.error("CatBoost model is not available.")
        st.stop()

    # REQUIRED FEATURES
    required_columns = metadata["feature_columns"]

    # DOWNLOAD CSV TEMPLATE
    st.subheader("1. Download CSV Template")

    template_data = {
        "person_age": [25],
        "person_income": [50000],
        "person_home_ownership": ["RENT"],
        "person_emp_length": [3],
        "loan_intent": ["PERSONAL"],
        "loan_grade": ["B"],
        "loan_amnt": [10000],
        "loan_int_rate": [10.0],
        "loan_percent_income": [0.20],
        "cb_person_default_on_file": ["N"],
        "cb_person_cred_hist_length": [4]
    }

    template_df = pd.DataFrame(
        template_data,
        columns=required_columns
    )

    st.download_button(
        label="Download CSV Template",
        data=template_df.to_csv(index=False),
        file_name="loanwise_template.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.caption(
        "Use the template to ensure that your CSV "
        "contains all required feature columns."
    )

    st.markdown("---")

    # UPLOAD CSV
    st.subheader("2. Upload Applicant Data")

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            batch_df = pd.read_csv(uploaded_file)

            st.success("CSV uploaded successfully!")

            st.markdown("### Uploaded Data Preview")

            st.dataframe(
                batch_df.head(10),
                use_container_width=True
            )

            st.write(
                f"Total records: **{len(batch_df):,}**"
            )

            # VALIDATE COLUMNS
            missing_columns = [
                col for col in required_columns
                if col not in batch_df.columns
            ]

            if missing_columns:

                st.error(
                    "Missing required columns: "
                    + ", ".join(missing_columns)
                )

            elif len(batch_df) == 0:

                st.error("The uploaded CSV is empty.")

            else:

                # KEEP ORIGINAL DATA
                prediction_input = batch_df[
                    required_columns
                ].copy()

                # NUMERIC CONVERSION
                for col in metadata["numerical_features"]:

                    prediction_input[col] = pd.to_numeric(
                        prediction_input[col],
                        errors="coerce"
                    )

                # CATEGORICAL CONVERSION
                for col in metadata["categorical_features"]:

                    prediction_input[col] = (
                        prediction_input[col]
                        .fillna("nan")
                        .astype(str)
                    )

                # APPLY TRAINING CLEANING RULES
                prediction_input.loc[
                    prediction_input["person_age"] > 100,
                    "person_age"
                ] = float("nan")

                prediction_input.loc[
                    prediction_input["person_emp_length"] > 50,
                    "person_emp_length"
                ] = float("nan")

                st.markdown("---")

                # RUN BATCH PREDICTION
                if st.button(
                    "Run Batch Prediction",
                    use_container_width=True
                ):

                    try:

                        with st.spinner(
                            "Processing applicant records..."
                        ):

                            probabilities = (
                                model.predict_proba(
                                    prediction_input
                                )
                            )

                            threshold = metadata["threshold"]

                            predicted_classes = (
                                probabilities[:, 1] >= threshold
                            ).astype(int)

                            results_df = batch_df.copy()

                            results_df["predicted_class"] = (
                                predicted_classes
                            )

                            results_df["class_0_probability"] = (
                                probabilities[:, 0]
                            )

                            results_df["class_1_probability"] = (
                                probabilities[:, 1]
                            )

                            results_df["threshold"] = threshold

                        st.session_state[
                            "batch_prediction_results"
                        ] = results_df

                        st.success(
                            "Batch prediction completed successfully!"
                        )

                    except Exception as e:

                        st.error(
                            f"Batch prediction failed: {str(e)}"
                        )

                # DISPLAY RESULTS
                if "batch_prediction_results" in st.session_state:

                    results_df = st.session_state[
                        "batch_prediction_results"
                    ]

                    st.markdown("---")

                    st.subheader("3. Prediction Results")

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Total Records",
                        f"{len(results_df):,}"
                    )

                    col2.metric(
                        "Class 0",
                        f"{(results_df['predicted_class'] == 0).sum():,}"
                    )

                    col3.metric(
                        "Class 1",
                        f"{(results_df['predicted_class'] == 1).sum():,}"
                    )

                    st.dataframe(
                        results_df.head(20),
                        use_container_width=True
                    )

                    st.markdown("---")

                    # DOWNLOAD RESULTS
                    st.subheader("4. Download Results")

                    csv_results = results_df.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="Download Prediction Results",
                        data=csv_results,
                        file_name="loanwise_predictions.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

                    st.caption(
                        "Predictions are educational outputs. "
                        "Class 0 and Class 1 do not represent "
                        "verified real-world loan decisions."
                    )
        except Exception as e:
            st.error(
                f"Unable to read CSV: {str(e)}"
            )


# ==========================================
# 8. FOOTER
# ==========================================

st.markdown("---")

st.caption(
    "LoanWise | Explainable Loan Classification System | "
    "Educational Project"
)
