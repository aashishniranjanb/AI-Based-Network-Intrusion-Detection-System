import streamlit as st
import pandas as pd
import numpy as np
import os
import shap
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, IsolationForest
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import google.generativeai as genai

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="AI-Based Network Intrusion Detection System",
    layout="wide"
)

st.markdown("""
# 🛡️ AI-Based Network Intrusion Detection System
**VOIS–AICTE Student Project**

This system detects malicious network traffic using Machine Learning  
and explains decisions using Explainable AI and an AI SOC Analyst.
""")
st.markdown("---")

# --------------------------------------------------
# CONSTANTS
# --------------------------------------------------
DATA_PATH = "data/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"

# --------------------------------------------------
# DATA LOADING MODULE
# --------------------------------------------------
@st.cache_data
def load_dataset(path):
    if not os.path.exists(path):
        return None

    df = pd.read_csv(path, nrows=15000)

    # Clean column names
    df.columns = df.columns.str.strip()

    # Replace infinite values with NaN
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Drop rows with missing values
    df.dropna(inplace=True)

    return df

# --------------------------------------------------
# SIDEBAR: CONTROL PANEL
# --------------------------------------------------
st.sidebar.title("⚙️ Control Panel")

st.sidebar.markdown("### Step 1: Dataset")
if st.sidebar.button("Load Dataset"):
    df = load_dataset(DATA_PATH)

    if df is None:
        st.error("❌ Dataset file not found. Check /data folder.")
    else:
        st.session_state["data"] = df
        st.sidebar.success("✅ Dataset loaded successfully!")

# --------------------------------------------------
# MAIN VIEW
# --------------------------------------------------
if "data" in st.session_state:
    df = st.session_state["data"]

    st.subheader("Dataset Overview")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Rows", df.shape[0])
    col2.metric("Total Features", df.shape[1])
    col3.metric("Attack Types", df["Label"].nunique())

    st.markdown("### Sample Records")
    st.dataframe(df.head(), use_container_width=True)

    st.markdown("### Label Distribution")
    st.bar_chart(df["Label"].value_counts())

else:
    st.info("Click **Load Dataset** from the sidebar to begin.")

# --------------------------------------------------
# FEATURE SELECTION & PREPROCESSING
# --------------------------------------------------
FEATURE_COLUMNS = [
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Fwd Packet Length Max",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow Packets/s"
]

TARGET_COLUMN = "Label"

def preprocess_data(df):
    missing = [col for col in FEATURE_COLUMNS + [TARGET_COLUMN] if col not in df.columns]
    if missing:
        st.error(f"Missing required columns: {missing}")
        return None

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test

# --------------------------------------------------
# MODEL TRAINING FUNCTIONS
# --------------------------------------------------
def train_random_forest(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42
    )
    model.fit(X_train, y_train)
    return model


def train_gradient_boosting(X_train, y_train):
    model = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    )
    model.fit(X_train, y_train)
    return model


def train_isolation_forest(X_train):
    model = IsolationForest(
        n_estimators=100,
        contamination='auto',
        random_state=42
    )
    model.fit(X_train)
    return model

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)

    # Convert numpy array from confusion_matrix to a list for JSON serialization
    cm = confusion_matrix(y_test, y_pred).tolist()
    labels = y_test.unique().tolist()

    cm_dict = {
        "labels": labels,
        "matrix": cm
    }

    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "F1-Score": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "Confusion Matrix": cm_dict
    }

# --------------------------------------------------
# LIVE PACKET SIMULATION
# --------------------------------------------------
def simulate_packet(X_test, y_test=None):
    idx = np.random.randint(0, len(X_test))
    packet = X_test.iloc[idx]

    true_label = None
    if y_test is not None:
        true_label = y_test.iloc[idx]

    return packet, true_label


def predict_packet(packet):
    packet_df = pd.DataFrame([packet])

    # Priority: Supervised model if available
    if "gb_model" in st.session_state:
        model = st.session_state["gb_model"]
        prediction = model.predict(packet_df)[0]
        method = "Gradient Boosting"

    elif "rf_model" in st.session_state:
        model = st.session_state["rf_model"]
        prediction = model.predict(packet_df)[0]
        method = "Random Forest"

    else:
        # Fallback: Isolation Forest
        iso = st.session_state["iso_model"]
        iso_pred = iso.predict(packet_df)[0]
        prediction = "ANOMALOUS" if iso_pred == -1 else "NORMAL"
        method = "Isolation Forest"

    return prediction, method

# --------------------------------------------------
# SHAP EXPLAINER
# --------------------------------------------------
@st.cache_resource
def get_shap_explainer(model, X_train):
    return shap.TreeExplainer(model)


def explain_packet_shap(model, explainer, packet):
    packet_df = pd.DataFrame([packet])
    shap_values = explainer.shap_values(packet_df)
    return shap_values

# --------------------------------------------------
# SIDEBAR: PREPROCESSING
# --------------------------------------------------
st.sidebar.markdown("### Step 2: Preprocessing")

if "data" in st.session_state:
    if st.sidebar.button("Prepare Data for Training"):
        result = preprocess_data(st.session_state["data"])

        if result:
            X_train, X_test, y_train, y_test = result

            st.session_state["X_train"] = X_train
            st.session_state["X_test"] = X_test
            st.session_state["y_train"] = y_train
            st.session_state["y_test"] = y_test

            st.sidebar.success("✅ Data preprocessing completed!")

# --------------------------------------------------
# SIDEBAR: MODEL TRAINING
# --------------------------------------------------
st.sidebar.markdown("### Step 3: Model Training")

if "X_train" in st.session_state:
    if st.sidebar.button("Train Models"):
        y_unique = st.session_state["y_train"].nunique()

        # Always train Isolation Forest
        with st.spinner("Training Isolation Forest..."):
            iso_model = train_isolation_forest(st.session_state["X_train"])
            st.session_state["iso_model"] = iso_model

        if y_unique < 2:
            st.warning(
                "Only one class found in dataset. "
                "Supervised models skipped. Isolation Forest enabled."
            )
        else:
            with st.spinner("Training Random Forest..."):
                rf_model = train_random_forest(
                    st.session_state["X_train"],
                    st.session_state["y_train"]
                )
                st.session_state["rf_model"] = rf_model
                st.session_state["rf_metrics"] = evaluate_model(
                    rf_model,
                    st.session_state["X_test"],
                    st.session_state["y_test"]
                )

            with st.spinner("Training Gradient Boosting..."):
                gb_model = train_gradient_boosting(
                    st.session_state["X_train"],
                    st.session_state["y_train"]
                )
                st.session_state["gb_model"] = gb_model
                st.session_state["gb_metrics"] = evaluate_model(
                    gb_model,
                    st.session_state["X_test"],
                    st.session_state["y_test"]
                )
st.sidebar.success("✅ Model training completed.")

# --------------------------------------------------
# SIDEBAR: LIVE TRAFFIC SIMULATION
# --------------------------------------------------
st.sidebar.markdown("### Step 4: Live Simulation")

if "X_test" in st.session_state and "iso_model" in st.session_state:
    if st.sidebar.button("Capture Live Packet"):
        packet, true_label = simulate_packet(
            st.session_state["X_test"],
            st.session_state.get("y_test")
        )

        st.session_state["current_packet"] = packet
        st.session_state["true_label"] = true_label

# --------------------------------------------------
# SIDEBAR: AI SOC ANALYST
# --------------------------------------------------
st.sidebar.markdown("### Step 5: AI SOC Analyst (Google Gemini)")

google_api_key = st.sidebar.text_input(
    "Google API Key",
    type="password",
    help="Paste your Google Gemini / Google AI Studio API key"
)

if google_api_key:
    genai.configure(api_key=google_api_key)

# --------------------------------------------------
# MAIN VIEW: SYSTEM STATUS
# --------------------------------------------------
st.subheader("System Status")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Dataset", "Loaded" if "data" in st.session_state else "Not Loaded")
col2.metric("Preprocessing", "Done" if "X_train" in st.session_state else "Pending")
col3.metric("Models", "Trained" if "iso_model" in st.session_state else "Not Trained")
col4.metric("Live Packet", "Captured" if "current_packet" in st.session_state else "Waiting")

st.markdown("---")

# --------------------------------------------------
# MAIN VIEW: PREPROCESSING SUMMARY
# --------------------------------------------------
if "X_train" in st.session_state:
    st.subheader("Preprocessing Summary")

    col1, col2, col3 = st.columns(3)
    col1.metric("Training Samples", st.session_state["X_train"].shape[0])
    col2.metric("Testing Samples", st.session_state["X_test"].shape[0])
    col3.metric("Selected Features", len(FEATURE_COLUMNS))

    st.markdown("### Selected Features")
    st.code("\n".join(FEATURE_COLUMNS))

# --------------------------------------------------
# MAIN VIEW: SHOW RESULTS
# --------------------------------------------------
if "iso_model" in st.session_state:
    st.subheader("Model Training Results")

    if "rf_metrics" in st.session_state:
        col_rf, col_gb = st.columns(2)
        
        with col_rf:
            st.markdown("### Random Forest Performance")
            rf = st.session_state["rf_metrics"]
            st.metric("Accuracy", f"{rf['Accuracy']:.4f}")
            st.metric("Precision", f"{rf['Precision']:.4f}")
            st.metric("Recall", f"{rf['Recall']:.4f}")
            st.metric("F1-Score", f"{rf['F1-Score']:.4f}")

        with col_gb:
            st.markdown("### Gradient Boosting Performance")
            gb = st.session_state["gb_metrics"]
            st.metric("Accuracy", f"{gb['Accuracy']:.4f}")
            st.metric("Precision", f"{gb['Precision']:.4f}")
            st.metric("Recall", f"{gb['Recall']:.4f}")
            st.metric("F1-Score", f"{gb['F1-Score']:.4f}")
    else:
        st.info(
            "Supervised models not trained due to single-class dataset. "
            "Isolation Forest will be used for anomaly detection."
        )

# --------------------------------------------------
# MAIN VIEW: LIVE PACKET ANALYSIS
# --------------------------------------------------
if "current_packet" in st.session_state:
    st.subheader("🚨 Live Network Traffic Analysis")
    st.caption("Simulated real-time packet inspection from unseen network traffic")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Packet Feature Snapshot")
        st.dataframe(
            st.session_state["current_packet"].to_frame("Value"),
            use_container_width=True
        )

    with col2:
        st.markdown("#### Intrusion Detection Decision")

        prediction, method = predict_packet(
            st.session_state["current_packet"]
        )

        st.session_state["last_prediction"] = prediction
        st.session_state["prediction_method"] = method

        if prediction in ["BENIGN", "NORMAL"]:
            st.success(f"STATUS: SAFE ({prediction})")
        else:
            st.error(f"ALERT: {prediction} DETECTED")

        st.caption(f"Detection Method: {method}")

        if st.session_state.get("true_label") is not None:
            st.caption(f"Ground Truth Label: {st.session_state['true_label']}")

# --------------------------------------------------
# MAIN VIEW: EXPLAINABLE AI (SHAP)
# --------------------------------------------------
if "current_packet" in st.session_state and "gb_model" in st.session_state:
    st.subheader("🔍 Explainable AI (Feature Contribution Analysis)")

    try:
        explainer = get_shap_explainer(
            st.session_state["gb_model"],
            st.session_state["X_train"]
        )

        shap_values = explain_packet_shap(
            st.session_state["gb_model"],
            explainer,
            st.session_state["current_packet"]
        )

        fig, ax = plt.subplots()
        shap.bar_plot(
            shap_values[1][0] if isinstance(shap_values, list) else shap_values[0],
            feature_names=st.session_state["X_train"].columns,
            max_display=8,
            show=False
        )

        st.pyplot(fig)
        st.caption("Features with largest positive values push toward attack detection; negative values push toward benign classification.")

    except Exception as e:
        st.warning(f"SHAP visualization unavailable: {e}")

# --------------------------------------------------
# MAIN VIEW: AI SOC ANALYST EXPLANATION
# --------------------------------------------------
if (
    "current_packet" in st.session_state
    and google_api_key
    and "last_prediction" in st.session_state
):
    st.subheader("🤖 AI SOC Analyst Report")
    st.caption("Human-readable explanation generated from AI model outputs")
    
    if st.button("Generate SOC Analyst Explanation"):
        try:
            # Most stable Gemini text model
            model = genai.GenerativeModel("gemini-1.0-pro")

            packet = st.session_state["current_packet"]
            prediction = st.session_state["last_prediction"]
            method = st.session_state["prediction_method"]

            prompt = f"""You are a cybersecurity SOC analyst.

A network packet was classified as: {prediction}
Detection method used: {method}

Packet features:
{packet.to_string()}

Explain in simple student-friendly terms:
1. Why this traffic looks {prediction}
2. Which features are most important
3. Whether this could indicate a DDoS attack
"""

            with st.spinner("AI SOC Analyst is analyzing..."):
                response = model.generate_content(prompt)

            st.info(response.text)

        except Exception as e:
            st.error("AI SOC Analyst is unavailable with this API key.")
            st.caption(
                "This Google API key does not have Gemini enabled. "
                "Use a Google AI Studio (Gemini) API key from https://aistudio.google.com"
            )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.markdown("---")
st.caption(
    "AI-Based Network Intrusion Detection System | "
    "Built using CIC-IDS2017, Machine Learning, Explainable AI, and LLMs"
)
