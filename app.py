import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Adult Income Prediction",
    layout="wide"
)

st.title("Adult Income Prediction using PCA")

# Load artifacts
model = joblib.load("model/pca_logistic_model.pkl")
pca = joblib.load("model/pca_transformer.pkl")
scaler = joblib.load("model/scaler.pkl")

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        st.subheader("Dataset Preview")
        st.dataframe(df.head())

        if "income" in df.columns:
            df = df.drop("income", axis=1)

        categorical = [
            'workclass',
            'education',
            'marital.status',
            'occupation',
            'relationship',
            'race',
            'sex',
            'native.country'
        ]

        for col in categorical:
            df[col] = pd.factorize(df[col])[0]

        X_scaled = scaler.transform(df)

        X_pca = pca.transform(X_scaled)

        predictions = model.predict(X_pca)

        result = df.copy()
        result["Predicted Income"] = predictions

        st.subheader("Predictions")
        st.dataframe(result)

        st.subheader("Prediction Distribution")
        st.bar_chart(
            pd.Series(predictions).value_counts()
        )

        csv = result.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Predictions",
            csv,
            "predictions.csv",
            "text/csv"
        )

    except Exception as e:
        st.error(f"Error : {e}")