# app/app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import os

# Page configuration
st.set_page_config(
    page_title="Credit Card Fraud Detection", page_icon="🔒", layout="wide"
)

# Custom CSS
st.markdown(
    """
    <style>
    .main { padding: 0rem 1rem; }
    .stAlert { border-radius: 10px; }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
        text-align: center;
        font-size: 24px;
        font-weight: bold;
    }
    .fraud {
        background-color: #ff6b6b;
        color: white;
        border: 2px solid #c0392b;
    }
    .legitimate {
        background-color: #51cf66;
        color: white;
        border: 2px solid #2d8a4e;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    </style>
""",
    unsafe_allow_html=True,
)


# Load models
@st.cache_resource
def load_models():
    """Load trained model and scaler"""
    try:
        # Try different paths
        model_paths = [
            "../models/best_fraud_detection_model.pkl",
            "models/best_fraud_detection_model.pkl",
            "../models/best_fraud_detection_model.pickle",
            "models/best_fraud_detection_model.pickle",
        ]

        scaler_paths = [
            "../models/scaler.pkl",
            "models/scaler.pkl",
            "../models/scaler.pickle",
            "models/scaler.pickle",
        ]

        model = None
        scaler = None

        for path in model_paths:
            if os.path.exists(path):
                model = joblib.load(path)
                print(f"✅ Model loaded from: {path}")
                break

        for path in scaler_paths:
            if os.path.exists(path):
                scaler = joblib.load(path)
                print(f"✅ Scaler loaded from: {path}")
                break

        if model is None or scaler is None:
            st.error("❌ Model or scaler not found! Please check file paths.")
            return None, None

        return model, scaler
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        return None, None


def main():
    st.title("🔒 Credit Card Fraud Detection System")
    st.markdown("---")

    # Sidebar
    with st.sidebar:
        st.header("📊 Model Information")
        st.info("""
        **Model:** Random Forest (Tuned)
        **Dataset:** Kaggle Credit Card Fraud
        **F1 Score:** 0.8140
        **Precision:** 0.9091
        **Recall:** 0.7368
        """)

        st.header("⚙️ Input Method")
        input_method = st.radio("Select input method:", ["Manual Input", "Upload CSV"])

    # Load models
    model, scaler = load_models()

    if model is None or scaler is None:
        st.stop()

    if input_method == "Manual Input":
        st.header("📝 Enter Transaction Details")
        st.markdown("Please enter the transaction features below:")

        # Create tabs for better organization
        tab1, tab2, tab3 = st.tabs(
            [
                "Principal Components (1-10)",
                "Principal Components (11-20)",
                "Additional Features",
            ]
        )

        with tab1:
            col1, col2 = st.columns(2)
            with col1:
                v1 = st.number_input("V1", value=0.0, format="%.6f")
                v2 = st.number_input("V2", value=0.0, format="%.6f")
                v3 = st.number_input("V3", value=0.0, format="%.6f")
                v4 = st.number_input("V4", value=0.0, format="%.6f")
                v5 = st.number_input("V5", value=0.0, format="%.6f")
            with col2:
                v6 = st.number_input("V6", value=0.0, format="%.6f")
                v7 = st.number_input("V7", value=0.0, format="%.6f")
                v8 = st.number_input("V8", value=0.0, format="%.6f")
                v9 = st.number_input("V9", value=0.0, format="%.6f")
                v10 = st.number_input("V10", value=0.0, format="%.6f")

        with tab2:
            col1, col2 = st.columns(2)
            with col1:
                v11 = st.number_input("V11", value=0.0, format="%.6f")
                v12 = st.number_input("V12", value=0.0, format="%.6f")
                v13 = st.number_input("V13", value=0.0, format="%.6f")
                v14 = st.number_input("V14", value=0.0, format="%.6f")
                v15 = st.number_input("V15", value=0.0, format="%.6f")
            with col2:
                v16 = st.number_input("V16", value=0.0, format="%.6f")
                v17 = st.number_input("V17", value=0.0, format="%.6f")
                v18 = st.number_input("V18", value=0.0, format="%.6f")
                v19 = st.number_input("V19", value=0.0, format="%.6f")
                v20 = st.number_input("V20", value=0.0, format="%.6f")

        with tab3:
            col1, col2 = st.columns(2)
            with col1:
                v21 = st.number_input("V21", value=0.0, format="%.6f")
                v22 = st.number_input("V22", value=0.0, format="%.6f")
                v23 = st.number_input("V23", value=0.0, format="%.6f")
                v24 = st.number_input("V24", value=0.0, format="%.6f")
                v25 = st.number_input("V25", value=0.0, format="%.6f")
            with col2:
                v26 = st.number_input("V26", value=0.0, format="%.6f")
                v27 = st.number_input("V27", value=0.0, format="%.6f")
                v28 = st.number_input("V28", value=0.0, format="%.6f")
                amount = st.number_input(
                    "💰 Amount", value=0.0, min_value=0.0, step=1.0
                )
                time = st.number_input("⏰ Time", value=0.0, min_value=0.0, step=1.0)

        # Predict button
        if st.button("🔍 Predict Fraud", type="primary", use_container_width=True):
            # Prepare input data
            input_data = np.array(
                [
                    [
                        time,
                        v1,
                        v2,
                        v3,
                        v4,
                        v5,
                        v6,
                        v7,
                        v8,
                        v9,
                        v10,
                        v11,
                        v12,
                        v13,
                        v14,
                        v15,
                        v16,
                        v17,
                        v18,
                        v19,
                        v20,
                        v21,
                        v22,
                        v23,
                        v24,
                        v25,
                        v26,
                        v27,
                        v28,
                        amount,
                    ]
                ]
            )

            # Scale the input
            input_scaled = scaler.transform(input_data)

            # Make prediction
            prediction = model.predict(input_scaled)
            probability = model.predict_proba(input_scaled)[0]
            confidence = np.max(probability)

            # Display results
            st.markdown("---")
            st.header("📊 Prediction Results")

            col1, col2, col3 = st.columns(3)

            with col1:
                if prediction[0] == 1:
                    st.markdown(
                        """
                        <div class="prediction-box fraud">
                            ⚠️ FRAUD<br>
                            <span style="font-size: 16px;">Transaction is likely fraudulent</span>
                        </div>
                    """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        """
                        <div class="prediction-box legitimate">
                            ✅ LEGITIMATE<br>
                            <span style="font-size: 16px;">Transaction appears legitimate</span>
                        </div>
                    """,
                        unsafe_allow_html=True,
                    )

            with col2:
                st.metric("Fraud Probability", f"{probability[1]*100:.2f}%")
                st.metric("Confidence Score", f"{confidence*100:.2f}%")

            with col3:
                # Gauge chart
                fig = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=probability[1] * 100,
                        title={"text": "Fraud Risk"},
                        domain={"x": [0, 1], "y": [0, 1]},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {
                                "color": (
                                    "#ff6b6b" if probability[1] > 0.5 else "#51cf66"
                                )
                            },
                            "steps": [
                                {"range": [0, 30], "color": "#51cf66"},
                                {"range": [30, 70], "color": "#f1c40f"},
                                {"range": [70, 100], "color": "#ff6b6b"},
                            ],
                            "threshold": {
                                "line": {"color": "red", "width": 4},
                                "thickness": 0.75,
                                "value": 50,
                            },
                        },
                    )
                )
                fig.update_layout(height=250, margin=dict(l=20, r=20, t=30, b=20))
                st.plotly_chart(fig, use_container_width=True)

            # Additional details
            with st.expander("📋 Detailed Prediction Information"):
                st.write("**Prediction Probabilities:**")
                prob_df = pd.DataFrame(
                    {"Class": ["Legitimate", "Fraud"], "Probability": probability}
                )
                col1, col2 = st.columns(2)
                with col1:
                    st.dataframe(prob_df)
                with col2:
                    fig2 = px.bar(
                        prob_df,
                        x="Class",
                        y="Probability",
                        color="Class",
                        color_discrete_map={
                            "Legitimate": "#51cf66",
                            "Fraud": "#ff6b6b",
                        },
                        title="Prediction Probabilities",
                    )
                    st.plotly_chart(fig2, use_container_width=True)

    else:  # Upload CSV
        st.header("📤 Upload CSV File")
        st.markdown(
            "Upload a CSV file containing multiple transactions for batch prediction."
        )
        st.info("⚠️ CSV must contain all 30 features (V1-V28, Time, Amount)")

        uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.write("**Preview of uploaded data:**")
                st.dataframe(df.head())

                if st.button(
                    "🔍 Run Batch Prediction", type="primary", use_container_width=True
                ):
                    # Check if all required columns exist
                    # (hardcoded instead of model.feature_names_in_, since the
                    # model was trained on data without named columns and does
                    # not expose this attribute)
                    required_cols = (
                        ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
                    )
                    missing_cols = [
                        col for col in required_cols if col not in df.columns
                    ]

                    if missing_cols:
                        st.error(f"❌ Missing columns: {missing_cols}")
                    else:
                        # Prepare data
                        X_batch = df[required_cols]
                        X_batch_scaled = scaler.transform(X_batch)

                        # Make predictions
                        predictions = model.predict(X_batch_scaled)
                        probabilities = model.predict_proba(X_batch_scaled)

                        # Add predictions to dataframe
                        df["Prediction"] = [
                            "Fraud" if p == 1 else "Legitimate" for p in predictions
                        ]
                        df["Fraud_Probability"] = probabilities[:, 1]
                        df["Confidence"] = np.max(probabilities, axis=1)

                        st.success("✅ Batch prediction completed!")

                        # Display results
                        st.dataframe(df)

                        # Summary statistics
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Total Transactions", len(df))
                        with col2:
                            fraud_count = (df["Prediction"] == "Fraud").sum()
                            st.metric("🚨 Fraud Detected", fraud_count)
                        with col3:
                            fraud_rate = fraud_count / len(df) * 100
                            st.metric("Fraud Rate", f"{fraud_rate:.2f}%")
                        with col4:
                            avg_confidence = df["Confidence"].mean()
                            st.metric("Avg Confidence", f"{avg_confidence:.2%}")

                        # Download results
                        csv = df.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Predictions",
                            data=csv,
                            file_name="fraud_predictions.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )

            except Exception as e:
                st.error(f"❌ Error processing file: {e}")

    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style="text-align: center; color: #666; padding: 20px;">
            <p>🔒 Credit Card Fraud Detection System | ML Internship Project</p>
            <p>Developed with ❤️ using Random Forest</p>
        </div>
    """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
