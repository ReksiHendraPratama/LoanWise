# LoanWise
### Explainable Loan Classification System Using CatBoost

LoanWise is an interactive machine learning application designed to demonstrate loan-related classification using CatBoost and Explainable AI (XAI).

The application integrates predictive modeling, model performance evaluation, SHAP-based explanations, and batch prediction in a Streamlit dashboard.

> **Disclaimer:** This project is an educational machine learning demonstration. The dataset is synthetic and the application is not intended for actual banking, lending, or credit approval decisions.

---

## Project Overview

LoanWise demonstrates how machine learning can be used to analyze loan-related applicant data and generate classification predictions.

The system provides:
- Interactive applicant prediction.
- Model performance evaluation.
- Global feature importance.
- Individual SHAP explanations.
- Batch prediction through CSV uploads.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| CatBoost | Classification model |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Streamlit | Web application |
| Plotly | Interactive visualization |
| SHAP | Explainable AI |
| Scikit-learn | Machine learning evaluation |

## Dataset

**Source:** Kaggle Playground Series - Season 4, Episode 10 (2024).

The dataset contains synthetic loan-related applicant records.

Training dataset:
- 58,645 records
- 11 input features
- 1 target variable

Test dataset:
- 39,098 records

The target distribution in the training dataset:

| Target | Records | Percentage |
|---|---:|---:|
| Class 0 | 50,295 | 85.76% |
| Class 1 | 8,350 | 14.24% |

Target labels are presented as Class 0 and Class 1 because their real-world semantics have not been independently verified.

## Machine Learning Model

The primary classification algorithm is CatBoost Classifier.

Model configuration:
- Iterations: 1,000 (early stopping selected the final model)
- Learning rate: 0.05
- Depth: 6
- Loss function: Logloss
- Evaluation metric: AUC
- Class weights: Balanced

The model was trained and evaluated using a stratified training-validation split.

## Model Performance

Validation results:

| Metric | Score |
|---|---:|
| Accuracy | 92.8% |
| Precision | 71.1% |
| Recall | 83.7% |
| F1-Score | 76.9% |
| ROC-AUC | 95.8% |

The candidate classification threshold is 0.70, selected based on validation threshold analysis.

## Explainable AI

LoanWise integrates model explainability through CatBoost SHAP values.

The explainability module includes:
- Global feature importance.
- Individual feature contributions.
- Positive and negative SHAP contributions.

SHAP values describe model behavior and do not establish causal relationships.

## Application Features

### 1. Overview
Displays project information, dataset distribution, and model information.

### 2. Prediction
Accepts applicant information and generates a classification prediction.

### 3. Model Performance
Displays evaluation metrics, confusion matrix, and classification report.

### 4. Explainability
Visualizes feature importance and individual SHAP contributions.

### 5. Batch Prediction
Accepts CSV files and generates downloadable prediction results.

## Project Structure

```text
LoanWise/
│
├── app.py
├── requirements.txt
├── README.md
│
└── models/
    ├── catboost_model.cbm
    └── model_metadata.json
```

## Installation

Clone the repository:

```bash
git clone https://github.com/ReksiHendraPratama/LoanWise.git
```

Navigate to the project directory:

```bash
cd LoanWise
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Deployment

The application is designed for deployment using Streamlit Community Cloud.

1. Connect your GitHub account.
2. Select the LoanWise repository.
3. Select the main branch.
4. Set the main file path to `app.py`.
5. Deploy the application.

## Project Limitations

- The dataset is synthetic.
- Target class semantics have not been independently verified.
- Model predictions are not actual loan approval or default decisions.
- The model has not been validated for real-world financial use.
- SHAP explanations represent model contributions, not causal effects.

## Author

**Reksi Hendra Pratama**

GitHub: [ReksiHendraPratama](https://github.com/ReksiHendraPratama)

---

*LoanWise | Explainable Machine Learning Project*
