# Planetary Defense & NEO Analytics

Interactive Streamlit app for Near-Earth Object (NEO) analysis, **Case 1: PHA Classification** (balanced models + threshold tuning), and **Case 2: Diameter Regression (km)** using low-memory scikit-learn pipelines and Plotly charts.

- **Live App:** `https://planetary-defense-analytics-8k9dtaajf7zsnsbiiptidu.streamlit.app/`

## Pipeline & Results
- Preprocesses numeric (`SimpleImputer` + `StandardScaler` in `float32`) and categorical (`SimpleImputer` + `OneHotEncoder(handle_unknown="ignore")`) features via `ColumnTransformer`, with IQR outlier handling and input validation.
- Saved models (`best_pha_classifier.joblib`, `best_diameter_regressor.joblib`) evaluated using F1/ROC-AUC (classification) and R²/MAE (regression).

## How to Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
