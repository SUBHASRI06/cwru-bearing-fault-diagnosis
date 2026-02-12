import streamlit as st
import numpy as np
import pandas as pd
import joblib
from scipy.io import loadmat
import base64
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import os
from collections import Counter
import time

st.markdown("""
<style>
span[translate="no"] {
  font-family: 'Material Symbols Rounded' !important;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    """
    <link href="https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded" rel="stylesheet" />
    <style>
        .material-symbols-rounded {
            font-family: 'Material Symbols Rounded', sans-serif !important;
            font-variation-settings: 'FILL' 1, 'wght' 400, 'GRAD' 0, 'opsz' 48;
            font-size: 36px;
            vertical-align: middle;
        }
    </style>
    """, unsafe_allow_html=True
)

st.set_page_config(page_title="AI Motor Fault Detection Dashboard", layout="wide", page_icon="⚙️")

def get_base64_of_bin_file(bin_file):
    with open(bin_file, 'rb') as f:
        data = f.read()
    return base64.b64encode(data).decode()

if os.path.exists('background.jpeg'):
    image_base64 = get_base64_of_bin_file('background.jpeg')
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Times+New+Roman&display=swap');
        * {{ font-family: 'Times New Roman', serif !important; }}
        .stApp {{
            background-image: url("data:image/jpg;base64,{image_base64}");
            background-size: cover;
            background-attachment: fixed;
            background-repeat: no-repeat;
            background-position: center;
            color: #f0f0f0 !important;
        }}
        h1,h2,h3,h4,h5,h6 {{ color: #f7f7ff !important; }}
        .stButton>button {{
            background-color: #005f99;
            color: white;
            border-radius: 8px;
            padding: 10px 20px;
            font-size: 16px;
            transition: 0.3s;
        }}
        .stButton>button:hover {{
            background-color: #0077b6;
            transform: scale(1.05);
        }}
        .big-font {{
            font-size:24px !important;
            color:#00B4D8;
        }}
        .small-font {{
            font-size:16px !important;
            color:#ADB5BD;
        }}
        </style>
        """, unsafe_allow_html=True,
    )

MODEL_PATH = "XGBoost_model.pkl"
SCALER_PATH = "scaler.joblib"
ENCODER_PATH = "label_encoder.joblib"

@st.cache_resource
def load_model_files():
    if not all(os.path.exists(p) for p in [MODEL_PATH, SCALER_PATH, ENCODER_PATH]):
        st.error("❌ Missing model or scaler files! Please ensure all three are in the same folder as this app.")
        st.stop()
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    le = joblib.load(ENCODER_PATH)
    return model, scaler, le

model, scaler, le = load_model_files()

def extract_features(signal):
    arr = np.array(signal)
    mean = np.mean(arr)
    std = np.std(arr) or 1e-10
    skew = np.mean(((arr - mean) / std) ** 3)
    kurtosis_val = np.mean(((arr - mean) / std) ** 4) - 3
    rms = np.sqrt(np.mean(arr ** 2))
    ptp = np.ptp(arr)
    fft_vals = np.fft.fft(arr)
    abs_fft = np.abs(fft_vals)
    fft_mean = np.mean(abs_fft)
    fft_std = np.std(abs_fft)
    fft_max = np.max(abs_fft)
    fft_rms = np.sqrt(np.mean(abs_fft ** 2))
    features = pd.DataFrame([{
        'mean': mean,
        'std': std,
        'skew': skew,
        'kurtosis': kurtosis_val,
        'rms': rms,
        'ptp': ptp,
        'fft_mean': fft_mean,
        'fft_std': fft_std,
        'fft_max': fft_max,
        'fft_rms': fft_rms
    }])
    return features

def motor_health_index(signal, confidence):
    vib_level = np.mean(np.abs(signal))
    score = 100 - (vib_level * 100) - ((1 - confidence) * 50)
    return max(0, min(100, score))

def predict_fault_full(signal):
    features = extract_features(signal)
    features_scaled = scaler.transform(features)
    pred = model.predict(features_scaled)
    conf = np.max(model.predict_proba(features_scaled)) if hasattr(model, "predict_proba") else 1.0
    return le.inverse_transform(pred)[0], conf

def predict_fault_rolling(signal, window_size=2048, step=512):
    predictions, confidences = [], []
    for start in range(0, len(signal) - window_size + 1, step):
        window = signal[start:start + window_size]
        features = extract_features(window)
        try:
            features_scaled = scaler.transform(features)
            pred_label = model.predict(features_scaled)[0]
            predictions.append(pred_label)
            if hasattr(model, "predict_proba"):
                confidences.append(np.max(model.predict_proba(features_scaled)))
        except Exception as e:
            st.warning(f"Skipping window: {e}")
    if not predictions:
        return None, {}, 0
    final_pred = Counter(predictions).most_common(1)[0][0]
    window_counts = Counter(predictions)
    avg_confidence = np.mean(confidences) if confidences else 0
    return final_pred, window_counts, avg_confidence

def load_cwru_file(file):
    try:
        mat = loadmat(file)
        for key in mat:
            if isinstance(mat[key], np.ndarray) and mat[key].ndim == 2:
                return mat[key].flatten()
        return None
    except Exception as e:
        st.error(f"Error reading .mat file: {e}")
        return None

def generate_signal_fault_class(length=2048, class_type="Ball_Fault"):
    t = np.linspace(0, 1, length)
    if class_type == "Ball_Fault":
        mean_val = np.random.uniform(0.0144, 0.0157)
        std_val = np.random.uniform(0.133, 0.147)
        freq_1 = 164
        freq_2 = 328
        ptp = np.random.uniform(0.84, 1.07)
    elif class_type == "Inner_Race_Fault":
        mean_val = np.random.uniform(0.29, 0.34)
        std_val = np.random.uniform(0.30, 0.34)
        freq_1 = 236
        freq_2 = 472
        ptp = np.random.uniform(1.9, 2.8)
    elif class_type == "Outer_Race_Fault":
        mean_val = np.random.uniform(0.0033, 0.0075)
        std_val = np.random.uniform(0.45, 0.65)
        freq_1 = 108
        freq_2 = 216
        ptp = np.random.uniform(18, 28)
    else:
        mean_val = np.random.uniform(0.011, 0.018)
        std_val = np.random.uniform(0.068, 0.08)
        freq_1 = 50
        freq_2 = 0
        ptp = np.random.uniform(0.37, 0.48)

    signal = np.sin(2 * np.pi * freq_1 * t)
    if freq_2:
        signal += 0.5 * np.sin(2 * np.pi * freq_2 * t)

    noise = np.random.normal(0, std_val, length)
    signal = mean_val + signal * std_val + noise
    signal = signal / (np.ptp(signal)/ptp)
    return signal

st.title("⚙️ AI-Based Motor Fault Detection Dashboard")
st.markdown("Upload a `.mat` file for real vibration data or run a realistic simulation for each fault type.")

st.sidebar.header("Input Selection")
mode = st.sidebar.radio("Mode:", ["Upload .mat File", "Simulate Signal"])

signal = None
signal_source = None

if mode == "Upload .mat File":
    uploaded_file = st.sidebar.file_uploader("📂 Upload .mat file", type=["mat"])
    if uploaded_file:
        signal = load_cwru_file(uploaded_file)
        signal_source = "file"
elif mode == "Simulate Signal":
    fault_type = st.sidebar.selectbox("Fault Type:", ["Ball_Fault", "Inner_Race_Fault", "Outer_Race_Fault", "Normal"])
    signal_length = st.sidebar.slider("Signal Length", 1024, 4096, 2048, step=256)
    if st.sidebar.button("▶️ Run Simulation"):
        signal = generate_signal_fault_class(length=signal_length, class_type=fault_type)
        signal_source = "sim"

if signal is not None:
    st.success("✅ Signal Loaded Successfully!")
    col1, col2 = st.columns(2)
    with col1:
        if signal_source == "file" and len(signal) > 4096:
            pred_enc, window_counts_enc, avg_conf = predict_fault_rolling(signal)
            final_pred = le.inverse_transform([pred_enc])[0] if pred_enc is not None else "Unknown"
            health_score = motor_health_index(signal, avg_conf)
        else:
            final_pred, avg_conf = predict_fault_full(signal)
            health_score = motor_health_index(signal, avg_conf)
        st.metric("🩺 Motor Health Index", f"{health_score:.1f}%")
        st.info(f"Prediction: {final_pred}")
        st.info(f"Confidence: {avg_conf*100:.2f}%")
        table_data = extract_features(signal)
        st.dataframe(table_data.T.rename(columns={0: 'Value'}), use_container_width=True)
        if final_pred != "Normal":
            st.error(f"⚠️ Fault Detected: **{final_pred}**")
            st.toast(f"🚨 Fault Alert: {final_pred} detected!", icon="🚨")
            time.sleep(0.5)
            st.snow()
        else:
            st.success("✅ Motor Operating Normally")

        if health_score > 80:
            st.success("✅ Motor in Good Condition")
        elif health_score > 50:
            st.warning("⚠️ Maintenance Recommended")
        else:
            st.error("🚨 Immediate Maintenance Required")

        if signal_source == "file" and len(signal) > 4096:
            window_counts = {le.inverse_transform([k])[0]: v for k, v in window_counts_enc.items()}
            st.subheader("📋 Detected Faults in Windows")
            total_windows = sum(window_counts.values())
            fault_data = []
            for fault, count in window_counts.items():
                conf = (count / total_windows) * 100
                fault_data.append({
                    "Fault Type": fault,
                    "Windows Detected": count,
                    "Confidence (%)": f"{conf:.2f}"
                })
            st.table(fault_data)
            st.bar_chart(window_counts)

    with col2:
        st.markdown("### 📈 Signal Visualization")
        fig, ax = plt.subplots(2, 1, figsize=(10, 7))
        ax[0].plot(signal, color='cyan')
        ax[0].set_title("Time Domain Signal", fontsize=13, color='white')
        ax[0].set_xlabel("Sample Points", color='white')
        ax[0].set_ylabel("Amplitude", color='white')
        ax[1].magnitude_spectrum(signal, Fs=12000, color='orange')
        ax[1].set_title("FFT Spectrum", fontsize=13, color='white')
        ax[1].set_xlabel("Frequency (Hz)", color='white')
        ax[1].set_ylabel("Magnitude", color='white')
        plt.tight_layout()
        st.pyplot(fig)

        gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=health_score,
            title={'text': "Motor Health", 'font': {'size': 24, 'color': 'white'}},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "cyan"},
                'steps': [
                    {'range': [0, 20], 'color': "red"},
                    {'range': [20, 50], 'color': "orange"},
                    {'range': [50, 80], 'color': "yellow"},
                    {'range': [80, 100], 'color': "green"},
                ],
            }
        ))
        st.plotly_chart(gauge, use_container_width=True)
    st.subheader("📊 Motor Health Reference Table")
    health_data = {
        "Health Index (%)": ["0–20", "21–50", "51–80", "81–100"],
        "Condition": ["🔴 Very Bad", "🟠 Poor", "🟡 Moderate", "🟢 Good"],
        "Description": [
            "Critical fault, motor must be stopped immediately",
            "Heavy vibrations, urgent maintenance needed",
            "Motor functional but showing abnormal behavior",
            "Motor running normally with safe vibration levels"
        ]
    }
    st.table(health_data)
else:
    st.info("Select mode and upload/simulate signal to begin analysis.")
