
import streamlit as st
import joblib
import os
import pandas as pd 
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
# -------------------------------
# 1. Page Configuration
# -------------------------------

st.set_page_config(
    page_title="Botnet Traffic Detection",
    page_icon="🛡️",
    layout="wide"
)

# -------------------------------
# 2. Application Title
# -------------------------------

st.title("🛡️ ML-Based Botnet Traffic Detection")

st.write(
    "A machine learning application that detects "
    "botnet and normal network traffic."
)

st.divider()

# -------------------------------
# 3. Load Trained Model
# -------------------------------

model_path = "models/botnet_detection_model.joblib"

@st.cache_resource
def load_model():
    return joblib.load(model_path)

if os.path.exists(model_path):

    model_bundle = load_model()

    model = model_bundle["model"]
    feature_columns = model_bundle["feature_columns"]

    st.success("Random Forest model loaded successfully!")

    st.metric(
        "Total Model Features",
        len(feature_columns)
    )

else:
    st.error("Model file not found. Check your models folder.")

st.divider()

# -------------------------------
# 4. CSV Upload Section
# -------------------------------

st.subheader("📂 Upload Network Traffic Dataset")

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"]
)

if uploaded_file is not None:
    st.success("CSV file uploaded successfully!")


# -------------------------------
# 5. Preprocess Uploaded Data
# -------------------------------

def preprocess_data(data, feature_columns, training_medians):

    data = data.copy()

    # Remove columns not used for prediction
    columns_to_drop = [
        "StartTime",
        "SrcAddr",
        "DstAddr",
        "Label",
        "Target"
    ]

    data = data.drop(
        columns=columns_to_drop,
        errors="ignore"
    )

    # Convert port numbers into numeric values
    for col in ["Sport", "Dport"]:
        if col in data.columns:
            data[col] = pd.to_numeric(
                data[col],
                errors="coerce"
            )

    # Identify categorical and numerical columns
    categorical_cols = ["Proto", "Dir", "State"]

    numeric_cols = [
        "Dur", "Sport", "Dport", "sTos",
        "dTos", "TotPkts", "TotBytes", "SrcBytes"
    ]

    # Handle missing categorical values
    for col in categorical_cols:
        if col in data.columns:
            data[col] = data[col].fillna("Unknown")

    # Handle missing numerical values
    for col in numeric_cols:
        if col in data.columns:
            data[col] = pd.to_numeric(
                data[col],
                errors="coerce"
            )

            data[col] = data[col].fillna(
                training_medians[col]
            )

    # One-hot encode categorical columns
    data = pd.get_dummies(
        data,
        columns=categorical_cols,
        dtype=int
    )

    # Match the exact training feature columns
    data = data.reindex(
        columns=feature_columns,
        fill_value=0
    )

    return data


# -------------------------------
# 6. Generate Predictions
# -------------------------------
if uploaded_file is not None and os.path.exists(model_path):
    try:
        uploaded_data = pd.read_csv(uploaded_file)

        st.subheader("📊 Uploaded Dataset Preview")
        st.dataframe(uploaded_data.head())

        processed_data = preprocess_data(
            uploaded_data,
            feature_columns,
            model_bundle["training_medians"]
        )

        predictions = model.predict(processed_data)

        # Evaluation
        if "Target" in uploaded_data.columns:
            actual = uploaded_data["Target"]

            accuracy = accuracy_score(actual, predictions)

            st.subheader("📈 Model Performance")
            st.metric("Prediction Accuracy", f"{accuracy * 100:.2f}%")

            report = classification_report(
                actual,
                predictions,
                target_names=["Normal", "Botnet"],
                output_dict=True
            )

            st.dataframe(pd.DataFrame(report).transpose())

            cm = confusion_matrix(actual, predictions)

            st.write("Confusion Matrix")
            st.dataframe(
                pd.DataFrame(
                    cm,
                    index=["Actual Normal", "Actual Botnet"],
                    columns=["Predicted Normal", "Predicted Botnet"]
                )
            )

        # Keep your existing detection results code here
        # Display detection results
        results = uploaded_data.copy()

        results["Prediction"] = [
            "Botnet" if value == 1 else "Normal"
            for value in predictions
        ]

        st.subheader("🔍 Detection Results")
        st.dataframe(results.head(20))

        # Count detected traffic
        botnet_count = (predictions == 1).sum()
        normal_count = (predictions == 0).sum()

        col1, col2 = st.columns(2)

        col1.metric("Botnet Records", int(botnet_count))
        col2.metric("Normal Records", int(normal_count))

        # Traffic Distribution Chart
        st.subheader("📊 Network Traffic Distribution")
        
        traffic_data = pd.DataFrame({
            "Traffic Type": ["Botnet", "Normal"],
            "Number of Records": [int(botnet_count), int(normal_count)]
        })
        
        st.bar_chart(
            traffic_data,
            x="Traffic Type",
            y="Number of Records"
        )

        st.subheader("📌 Detection Summary")
        
        total_records = len(predictions)
        
        st.write(f"Total Records Analyzed: {total_records}")
        
        botnet_percentage = (botnet_count / total_records) * 100
        normal_percentage = (normal_count / total_records) * 100
        
        st.write(f"Botnet Traffic: {botnet_percentage:.2f}%")
        st.write(f"Normal Traffic: {normal_percentage:.2f}%")

        # Feature Importance Visualization
        st.subheader("🌟 Important Features for Detection")
        
        importance = model.feature_importances_
        
        importance_df = pd.DataFrame({
            "Feature": feature_columns,
            "Importance": importance
        })
        
        # Select top 10 important features
        top_features = importance_df.sort_values(
            by="Importance",
            ascending=False
        ).head(10)
        
        st.bar_chart(
            top_features.set_index("Feature")
        )
        
        st.dataframe(top_features, hide_index=True)

        if botnet_count > 0:
            st.error(f"⚠️ {botnet_count} botnet records detected!")
        else:
            st.success("No botnet records detected!")

        # Download results
        csv_output = results.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Detection Results",
            data=csv_output,
            file_name="botnet_detection_results.csv",
            mime="text/csv"
        )
    except Exception as e:
      st.error(f"Error processing dataset: {e}")