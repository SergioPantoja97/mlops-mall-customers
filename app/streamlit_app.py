import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/") + "/predict"

st.set_page_config(page_title="Segmentos de clientes", page_icon="🛍️")
st.title("Clasificador de segmentos de clientes")
st.write(
    "Completa los datos para consultar el modelo. Los IDs de segmento son etiquetas "
    "generadas por KMeans y no representan por si solos categorias comerciales."
)

with st.form("customer_form"):
    gender = st.selectbox("Genero", ["Male", "Female"])
    age = st.slider("Edad", min_value=18, max_value=80, value=30)
    annual_income_k = st.slider(
        "Ingreso anual (miles de dolares)", min_value=1, max_value=200, value=60
    )
    spending_score = st.slider("Spending score", min_value=1, max_value=100, value=50)
    submitted = st.form_submit_button("Predecir segmento")

if submitted:
    payload = {
        "gender": gender,
        "age": age,
        "annual_income_k": annual_income_k,
        "spending_score": spending_score,
    }
    try:
        response = requests.post(API_URL, json=payload, timeout=10)
        response.raise_for_status()
    except requests.RequestException as error:
        st.error(f"No fue posible consultar la API: {error}")
    else:
        result = response.json()
        st.success(result["message"])
        st.json(result)
