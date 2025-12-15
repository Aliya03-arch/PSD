import streamlit as st
import numpy as np
import librosa
import joblib

# === Load Model dan Encoder ===
model = joblib.load("best_model_voice_combined.pkl")   # 4-class model
scaler = joblib.load("scaler_voice.pkl")
enc_combined = joblib.load("combined_encoder.pkl")     # ex: speakerA_open
enc_speaker = joblib.load("speaker_encoder.pkl")       # speakerA / speakerB
enc_label = joblib.load("label_encoder.pkl")           # open / close

st.title("🎙️ Identifikasi Suara Speaker")

uploaded_file = st.file_uploader("Unggah file audio (.wav)", type=["wav"])


# === ekstraksi fitur baru (MFCC + spectral) ===
def extract_features_file(path, sr=16000, n_mfcc=20):
    y, sr = librosa.load(path, sr=sr, mono=True)
    if y.shape[0] < 1024:
        y = np.pad(y, (0, 1024 - y.shape[0]))

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)

    spec_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    spec_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    spec_contrast = np.mean(librosa.feature.spectral_contrast(y=y, sr=sr))
    spec_rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    rms = np.mean(librosa.feature.rms(y=y))

    return np.hstack([
        mfcc_mean, mfcc_std, chroma_mean,
        spec_centroid, spec_bandwidth, spec_contrast, spec_rolloff,
        zcr, rms
    ]).reshape(1, -1)


if uploaded_file is not None:
    st.audio(uploaded_file, format="audio/wav")

    feat = extract_features_file(uploaded_file)
    feat_scaled = scaler.transform(feat)

    # ===============================
    # 🔹 Bagian tambahan kamu di sini
    # ===============================
    proba = model.predict_proba(feat_scaled)
    conf = np.max(proba)
    pred = enc_combined.inverse_transform(model.predict(feat_scaled))[0]

    if conf < 0.6:
        st.warning("❌ Suara tidak dikenal (unknown)")
    else:
        st.success(f"✅ Terdeteksi: {pred} (confidence={conf:.2f})")

    # ===============================
    # 🔹 Bagian asli tetap berjalan
    # ===============================
    probs = model.predict_proba(feat_scaled)[0]
    confidence = np.max(probs)
    pred_class = np.argmax(probs)
    pred_label_full = enc_combined.inverse_transform([pred_class])[0]

    CONF_THRESHOLD = 0.55  # turunkan dari 0.7

    if confidence < CONF_THRESHOLD:
        st.warning("⚠️ Suara kurang jelas (confidence rendah). Coba rekam ulang.")
    else:
        speaker, status = pred_label_full.split("_")

        allowed_speakers = list(enc_speaker.classes_)
        if speaker not in allowed_speakers:
            st.error("❌ Suara tidak dikenali. Sistem hanya menerima speakerA dan speakerB.")
        else:
            st.success(f"🔊 Speaker terdeteksi: **{speaker}** (Confidence: {confidence:.2f})")
            st.info(f"📌 Status suara: **{status.upper()}**")
