import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.config import (
    REPORT_DIR,
    MODEL_PATH,
    DT_MODEL_PATH,
    NB_MODEL_PATH
)
from src.features import FEATURE_NAMES, normalize
from src.model_io import load_bundle, attack_probability


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="AI-Based DDoS Detection",
    page_icon="🛡️",
    layout="wide"
)


# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------

@st.cache_resource
def load_models():

    paths = {
        "Decision Tree": DT_MODEL_PATH,
        "Naive Bayes": NB_MODEL_PATH,
        "Federated Learning": MODEL_PATH
    }

    models = {}

    for name, path in paths.items():

        if not path.exists():
            raise FileNotFoundError(f"Model not found: {path}")

        bundle = load_bundle(path)
        models[name] = bundle["model"]

    return models


# --------------------------------------------------
# LOAD EVALUATION RESULTS
# --------------------------------------------------

@st.cache_data
def load_evaluation():

    path = REPORT_DIR / "evaluation_results.json"

    if not path.exists():
        return {}

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("🛡️ DDoS Detection")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "DDoS Detection",
        "Model Comparison",
        "Performance Analysis",
        "Dataset Visualization"
    ]
)


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

if page == "Home":

    st.title("🛡️ AI-Based DDoS Detection for IoT")

    st.subheader(
        "Machine Learning and Federated Learning Based Intrusion Detection"
    )

    st.markdown("""
    This project detects Distributed Denial of Service (DDoS)
    attacks in Internet of Things network traffic using
    Machine Learning and Federated Learning.
    """)

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric("ML Models", "3")
    col2.metric("Input Features", "10")
    col3.metric("Dataset", "Edge-IIoTset")

    st.subheader("Project Objectives")

    st.markdown("""
    - Detect Normal and DDoS network traffic.
    - Train centralized Machine Learning models.
    - Implement Federated Learning using FedAvg.
    - Compare model performance.
    - Analyze detection accuracy and false alarms.
    """)

    st.subheader("Implemented Models")

    st.write("""
    1. Decision Tree Classifier
    2. Gaussian Naive Bayes
    3. Federated Learning (FedAvg with MLP)
    """)

    st.info(
        "This dashboard currently performs manual feature-based "
        "predictions. It does not capture live network traffic."
    )


# --------------------------------------------------
# DDOS DETECTION PAGE
# --------------------------------------------------

elif page == "DDoS Detection":

    st.title("🚨 DDoS Attack Detection")

    st.write(
        "Enter network traffic feature values to predict "
        "whether the traffic is Normal or DDoS."
    )

    st.subheader("Network Traffic Features")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            tcp_syn = st.selectbox("TCP SYN", [0, 1])
            tcp_ack = st.selectbox("TCP ACK", [0, 1])
            tcp_rst = st.selectbox("TCP RST", [0, 1])
            tcp_fin = st.selectbox("TCP FIN", [0, 1])
            tcp_len = st.number_input(
                "TCP Length",
                min_value=0.0,
                max_value=100000.0,
                value=100.0
            )

        with col2:

            udp_present = st.selectbox("UDP Present", [0, 1])
            icmp_present = st.selectbox("ICMP Present", [0, 1])
            http_present = st.selectbox("HTTP Present", [0, 1])

            mqtt_msgtype = st.number_input(
                "MQTT Message Type",
                min_value=0.0,
                max_value=100.0,
                value=0.0
            )

            mqtt_len = st.number_input(
                "MQTT Length",
                min_value=0.0,
                max_value=100000.0,
                value=0.0
            )

        submitted = st.form_submit_button("🔍 Detect Traffic")

    if submitted:

        raw_features = [[
            tcp_syn,
            tcp_ack,
            tcp_rst,
            tcp_fin,
            tcp_len,
            udp_present,
            icmp_present,
            http_present,
            mqtt_msgtype,
            mqtt_len
        ]]

        # Apply the same normalization used during training
        X = normalize(raw_features)

        try:

            models = load_models()

            st.subheader("Prediction Results")

            for name, model in models.items():

                probability = float(
                    attack_probability(model, X)[0]
                )

                prediction = (
                    "DDoS ATTACK"
                    if probability >= 0.5
                    else "NORMAL TRAFFIC"
                )

                col1, col2 = st.columns(2)

                with col1:
                    st.write(f"**{name}**")

                    if prediction == "DDoS ATTACK":
                        st.error(prediction)
                    else:
                        st.success(prediction)

                with col2:
                    st.metric(
                        "DDoS Probability",
                        f"{probability * 100:.2f}%"
                    )

        except Exception as error:
            st.error(f"Prediction error: {error}")


# --------------------------------------------------
# MODEL COMPARISON PAGE
# --------------------------------------------------

elif page == "Model Comparison":

    st.title("📊 Model Performance Comparison")

    results = load_evaluation()

    if results:

        df = pd.DataFrame(results).T

        columns = [
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "false_positive_rate"
        ]

        available = [c for c in columns if c in df.columns]

        st.dataframe(
            df[available].style.format("{:.4f}"),
            use_container_width=True
        )

        st.subheader("Accuracy Comparison")

        st.bar_chart(df["accuracy"])

    else:

        st.warning("Evaluation results not found.")


# --------------------------------------------------
# PERFORMANCE ANALYSIS PAGE
# --------------------------------------------------

elif page == "Performance Analysis":

    st.title("📈 Performance Analysis")

    results = load_evaluation()

    if results:

        for name, metrics in results.items():

            with st.expander(name, expanded=True):

                c1, c2, c3, c4 = st.columns(4)

                c1.metric(
                    "Accuracy",
                    f"{metrics['accuracy'] * 100:.2f}%"
                )

                c2.metric(
                    "Precision",
                    f"{metrics['precision'] * 100:.2f}%"
                )

                c3.metric(
                    "Recall",
                    f"{metrics['recall'] * 100:.2f}%"
                )

                c4.metric(
                    "F1-score",
                    f"{metrics['f1'] * 100:.2f}%"
                )

                st.write("Confusion Matrix")

                cm = pd.DataFrame(
                    metrics["confusion_matrix"],
                    index=["Actual Normal", "Actual DDoS"],
                    columns=["Predicted Normal", "Predicted DDoS"]
                )

                st.dataframe(cm)

                st.write("Per-Class Detection")

                st.json(metrics["per_class_detection"])

    else:

        st.warning("Evaluation results not found.")


# --------------------------------------------------
# DATASET VISUALIZATION PAGE
# --------------------------------------------------

elif page == "Dataset Visualization":

    st.title("📁 Edge-IIoTset Dataset Analysis")

    images = {
        "Class Distribution": "class_distribution.png",
        "Feature Means by Class": "feature_means_by_class.png",
        "Federated Learning Convergence": "fl_convergence.png",
        "Decision Tree Confusion Matrix":
            "decision_tree_confusion_matrix.png",
        "Naive Bayes Confusion Matrix":
            "naive_bayes_confusion_matrix.png",
        "Federated Learning Confusion Matrix":
            "federated_learning_confusion_matrix.png",
        "Accuracy Comparison": "accuracy_comparison.png",
        "Metric Comparison": "metric_comparison.png"
    }

    for title, filename in images.items():

        path = REPORT_DIR / filename

        if path.exists():

            st.subheader(title)
            st.image(str(path), use_container_width=True)

        else:

            st.warning(f"{filename} not found.")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.sidebar.divider()

st.sidebar.caption(
    "AI-Based DDoS Detection for IoT | MCA Project"
)

st.sidebar.caption(
    "Machine Learning + Federated Learning"
)