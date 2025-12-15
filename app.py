import streamlit as st
import numpy as np
import pandas as pd
import joblib
import tempfile
from scipy.io import arff

# =========================
# Load model & scaler
# =========================
model = joblib.load("model_phoneme.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Klasifikasi Fonem – PhonemeSpectra")
st.write("Upload file ARFF PhonemeSpectra (TRAIN / TEST)")

uploaded_file = st.file_uploader("Upload file .arff", type=["arff"])

if uploaded_file is not None:
    try:
        # =========================
        # SIMPAN KE FILE SEMENTARA
        # =========================
        with tempfile.NamedTemporaryFile(delete=False, suffix=".arff") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        # =========================
        # LOAD ARFF (RELATIONAL OK)
        # =========================
        data, meta = arff.loadarff(tmp_path)
        df = pd.DataFrame(data)

        st.success("File berhasil dibaca")
        st.write("Jumlah data:", df.shape[0])
        st.dataframe(df.head())

        # =========================
        # VALIDASI STRUKTUR
        # =========================
        if "Phoneme" not in df.columns:
            st.error("Kolom 'Phoneme' tidak ditemukan")
        else:
            # =========================
            # EKSTRAK TIME SERIES
            # =========================
            X = np.vstack(
                df["Phoneme"].apply(lambda ts: np.asarray(ts, dtype=np.float64))
            )

            st.write("Shape time series:", X.shape)

            # =========================
            # SCALING & PREDIKSI
            # =========================
            X_scaled = scaler.transform(X)
            y_pred = model.predict(X_scaled)

            df_result = pd.DataFrame({
                "Predicted_Phoneme": y_pred
            })

            st.subheader("Hasil Prediksi")
            st.dataframe(df_result)

    except Exception as e:
        st.error(f"Terjadi error: {e}")