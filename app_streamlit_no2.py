import streamlit as st
import numpy as np
import joblib
import pandas as pd
import matplotlib.pyplot as plt

# ======================
# LOAD MODEL & SCALER
# ======================
model = joblib.load("model_rf_multioutput.joblib")
scaler_X = joblib.load("scaler_X.joblib")
scaler_y = joblib.load("scaler_y.joblib")

st.title("🌫️ Prediksi NO₂ - 7 Hari ke Depan")
st.write("Masukkan 14 nilai lag (lag_1 sampai lag_14) untuk memprediksi kadar NO₂ selama 7 hari ke depan.")

# ======================
# INPUT FORM
# ======================
lags = []
cols = st.columns(7)

for i in range(14):
    with cols[i % 7]:
        val = st.number_input(f"Lag {i+1}", value=0.0, step=0.1, format="%.3f")
        lags.append(val)

if st.button("🔍 Prediksi"):
    if len(lags) == 14:
        X_input = np.array(lags).reshape(1, -1)
        X_scaled = scaler_X.transform(X_input)

        pred_scaled = model.predict(X_scaled)
        pred = scaler_y.inverse_transform(pred_scaled)[0]

        future_days = [f"Hari {i+1}" for i in range(7)]
        df_result = pd.DataFrame({"Hari": future_days, "Prediksi NO2": pred})

        st.success("✅ Prediksi berhasil!")
        st.dataframe(df_result)

        # ======================
        # VISUALISASI GRAFIK
        # ======================
        plt.figure(figsize=(8,4))
        plt.plot(future_days, pred, marker="o")
        plt.xlabel("Hari ke-")
        plt.ylabel("Kadar NO₂ (µg/m³)")
        plt.title("Prediksi NO₂ untuk 7 Hari ke Depan")
        st.pyplot(plt)

    else:
        st.error("❌ Input tidak lengkap. Harus ada 14 nilai lag!")

st.caption("Model: Random Forest MultiOutput | Scaler: MinMaxScaler")