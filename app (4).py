
import streamlit as st
import joblib
import numpy as np
import pandas as pd

st.set_page_config(page_title="Water Quality Monitor")

model = joblib.load("rf_water_model.pkl")
scaler = joblib.load("minmax_scaler.pkl")
cols = joblib.load("model_features.pkl")

st.title("🚰 Smart Water Quality Predictor")

st.markdown("### Enter Chemical Parameters")

user_vals = []

for c in cols:
    val = st.number_input(f"{c}", min_value=0.0, step=0.01)
    user_vals.append(val)

input_arr = np.array(user_vals).reshape(1,-1)

scaled = scaler.transform(input_arr)

if st.button("Analyze Water"):

    pred = model.predict(scaled)[0]
    prob = model.predict_proba(scaled)[0][1]

    score = round(prob*100,2)

    if pred == 1:
        st.success("Water is Drinkable ✔")
    else:
        st.error("Water is Not Safe ✖")

    st.info(f"Health Score: {score}%")

    df_plot = pd.DataFrame(input_arr, columns=cols)

    st.line_chart(df_plot.T)
