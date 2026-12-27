import io
import textwrap
from pathlib import Path
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.tree import DecisionTreeClassifier

# =========================================================
# 1. PAGE CONFIGURATION AND CYBERSECURITY THEME
# =========================================================

st.set_page_config(
    page_title="Botnet Traffic Detection | Network Security",
    page_icon="🛡️",
    layout="wide"
)

import ui
ui.start()
import extras
extras.boot()
import cat
cat.play()
import roam
roam.roam()

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
CTU_MODEL_PATH = MODELS / "botnet_detection_model.joblib"
UNSW_MODEL_PATH = MODELS / "final_unsw_model.joblib"

CTU_NUMERIC = ["Dur", "Sport", "Dport", "sTos", "dTos",
               "TotPkts", "TotBytes", "SrcBytes"]
CTU_CATEGORICAL = ["Proto", "Dir", "State"]
CTU_REQUIRED = CTU_NUMERIC + CTU_CATEGORICAL

if "detection_history" not in st.session_state:
    st.session_state.detection_history = []
if "last_history_id" not in st.session_state:
    st.session_state.last_history_id = None

# =========================================================
# 2. MODEL LOADING
# =========================================================

@st.cache_resource
def load_model(path):
    return joblib.load(path)

ui.banner()
if not CTU_MODEL_PATH.exists() or not UNSW_MODEL_PATH.exists():
    missing = []
    if not CTU_MODEL_PATH.exists():
        missing.append(str(CTU_MODEL_PATH))
    if not UNSW_MODEL_PATH.exists():
        missing.append(str(UNSW_MODEL_PATH))
    st.error("Required model file(s) not found:\n\n" + "\n".join(missing))
    st.stop()

try:
    ctu_bundle = load_model(str(CTU_MODEL_PATH))
    unsw_bundle = load_model(str(UNSW_MODEL_PATH))
    UNSW_REQUIRED = list(unsw_bundle["preprocessor"].feature_names_in_)
except Exception as exc:
    st.error(f"Unable to load model bundle: {exc}")
    st.stop()

# =========================================================
# 3. DATASET UPLOAD AND AUTOMATIC DATASET DETECTION
# =========================================================

st.sidebar.title("⚙️ Security Console")
uploaded_file = st.sidebar.file_uploader(
    "Upload a supported network traffic CSV",
    type=["csv"],
    help="Supported schemas: CTU-13 and UNSW-NB15."
)

uploaded_data = None
detected_type = None
dataset_error = None

if uploaded_file is not None:
    try:
        uploaded_file.seek(0)
        uploaded_data = pd.read_csv(uploaded_file, low_memory=False)
        if uploaded_data.empty:
            dataset_error = "The uploaded CSV is empty."
        else:
            columns = set(uploaded_data.columns)
            ctu_match = set(CTU_REQUIRED).issubset(columns)
            unsw_match = set(UNSW_REQUIRED).issubset(columns)

            if ctu_match and not unsw_match:
                detected_type = "CTU"
            elif unsw_match and not ctu_match:
                detected_type = "UNSW"
            elif ctu_match and unsw_match:
                dataset_error = "Dataset schema is ambiguous: it matches both supported schemas."
            else:
                dataset_error = (
                    "Unsupported or incomplete dataset. Required CTU-13 or UNSW-NB15 "
                    "feature columns were not found."
                )
    except Exception as exc:
        dataset_error = f"Unable to read CSV: {exc}"
    finally:
        uploaded_file.seek(0)

if detected_type == "CTU":
    model_type, model_bundle = "CTU", ctu_bundle
    st.sidebar.success("Automatically detected: CTU-13")
elif detected_type == "UNSW":
    model_type, model_bundle = "UNSW", unsw_bundle
    st.sidebar.success("Automatically detected: UNSW-NB15")
else:
    model_choice = st.sidebar.selectbox(
        "Model for manual prediction",
        ["CTU-13 Botnet Detection", "UNSW-NB15 Intrusion Detection"]
    )
    if model_choice.startswith("CTU"):
        model_type, model_bundle = "CTU", ctu_bundle
    else:
        model_type, model_bundle = "UNSW", unsw_bundle

if model_type == "CTU":
    model = model_bundle["model"]
    feature_columns = list(model_bundle["feature_columns"])
    training_medians = model_bundle.get("training_medians", {})
    preprocessor = None
    selected_indices = None
    selected_features = None
    positive_name = "Botnet"
    actual_column = "Target"
else:
    model = model_bundle["model"]
    preprocessor = model_bundle["preprocessor"]
    selected_indices = model_bundle["selected_indices"]
    selected_features = list(model_bundle["selected_features"])
    feature_columns = None
    training_medians = None
    positive_name = "Attack"
    actual_column = "label"

st.sidebar.caption(f"Active model: {model_type}")
st.sidebar.caption("CSV mode supports the two validated dataset schemas.")

st.sidebar.markdown("### 🧭 NAVIGATION")
selected_page = st.sidebar.radio(
    "Choose a section",
    [
        "🏠 Overview", "🎯 Prediction", "🚨 Threat Center",
        "🌐 Traffic Insights", "🧪 Model Lab", "🧠 Explainable AI",
        "📄 Reports & History", "🛰️ Live Intel", "🎮 Game"
    ],
    label_visibility="collapsed"
)
page_name = selected_page.split(" ", 1)[1] if " " in selected_page else selected_page

# =========================================================
# 4. PREPROCESSING FUNCTIONS
# =========================================================

def preprocess_ctu(data):
    data = data.copy()
    missing = [c for c in CTU_REQUIRED if c not in data.columns]
    if missing:
        raise ValueError(f"CTU-13 columns missing: {missing}")

    data = data.drop(
        columns=["StartTime", "SrcAddr", "DstAddr", "Label", "Target"],
        errors="ignore"
    )
    for col in CTU_NUMERIC:
        data[col] = pd.to_numeric(data[col], errors="coerce")
        data[col] = data[col].fillna(training_medians.get(col, 0.0))
    for col in CTU_CATEGORICAL:
        data[col] = data[col].fillna("Unknown").astype(str)

    data = pd.get_dummies(data, columns=CTU_CATEGORICAL, dtype="int8")
    return data.reindex(columns=feature_columns, fill_value=0)


def preprocess_unsw(data):
    data = data.copy()
    missing = [c for c in UNSW_REQUIRED if c not in data.columns]
    if missing:
        raise ValueError(f"UNSW-NB15 columns missing: {missing}")

    data = data.drop(columns=["id", "attack_cat", "label"], errors="ignore")
    numeric_columns = [c for c in data.columns if c not in ["proto", "service", "state"]]
    for col in numeric_columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    encoded = preprocessor.transform(data)
    return encoded[:, selected_indices]


def preprocess_active(data, selected_type):
    return preprocess_ctu(data) if selected_type == "CTU" else preprocess_unsw(data)


# =========================================================
if selected_page.startswith("🎯 Prediction"):
    # 5. SINGLE RECORD PREDICTION
    # =========================================================

    st.divider()
    st.header("🔎 Single Network Traffic Prediction")

    with st.form("manual_prediction_form"):
        manual_data = {}
        if model_type == "CTU":
            st.subheader("CTU-13 features")
            c1, c2 = st.columns(2)
            with c1:
                manual_data["Dur"] = st.number_input("Duration", min_value=0.0, value=1.0)
                manual_data["Sport"] = st.number_input("Source Port", min_value=0, value=443)
                manual_data["Dport"] = st.number_input("Destination Port", min_value=0, value=80)
                manual_data["sTos"] = st.number_input("Source TOS", min_value=0, value=0)
                manual_data["dTos"] = st.number_input("Destination TOS", min_value=0, value=0)
            with c2:
                manual_data["TotPkts"] = st.number_input("Total Packets", min_value=0, value=10)
                manual_data["TotBytes"] = st.number_input("Total Bytes", min_value=0, value=1000)
                manual_data["SrcBytes"] = st.number_input("Source Bytes", min_value=0, value=500)
                manual_data["Proto"] = st.text_input("Protocol", value="tcp")
                manual_data["Dir"] = st.text_input("Direction", value="->")
                manual_data["State"] = st.text_input("Connection State", value="SF")
        else:
            st.caption("Unentered UNSW features are imputed by the saved training preprocessor; this manual prediction is approximate.")
            manual_data["proto"] = st.selectbox("Protocol", ["tcp", "udp", "arp", "ospf", "icmp"])
            manual_data["service"] = st.selectbox("Service", ["-", "http", "ftp", "ftp-data", "smtp", "ssh", "dns", "dhcp", "irc", "pop3", "ssl"])
            manual_data["state"] = st.selectbox("Connection State", ["FIN", "INT", "CON", "REQ", "RST"])
            c1, c2 = st.columns(2)
            with c1:
                manual_data["dur"] = st.number_input("Duration (seconds)", min_value=0.0, value=1.0)
                manual_data["spkts"] = st.number_input("Source Packets", min_value=0, value=10)
                manual_data["sbytes"] = st.number_input("Source Bytes", min_value=0, value=500)
                manual_data["sttl"] = st.number_input("Source TTL", min_value=0, value=64)
            with c2:
                manual_data["dpkts"] = st.number_input("Destination Packets", min_value=0, value=8)
                manual_data["dbytes"] = st.number_input("Destination Bytes", min_value=0, value=400)
                manual_data["dttl"] = st.number_input("Destination TTL", min_value=0, value=64)
        manual_submit = st.form_submit_button("🔍 Predict")

    if manual_submit:
        try:
            manual_df = pd.DataFrame([manual_data])
            if model_type == "UNSW":
                manual_df = manual_df.reindex(columns=UNSW_REQUIRED)
            manual_processed = preprocess_active(manual_df, model_type)
            manual_prediction = int(model.predict(manual_processed)[0])
            manual_label = positive_name if manual_prediction == 1 else "Normal"
            if manual_prediction == 1:
                st.error(f"🚨 {manual_label} traffic predicted")
            else:
                st.success(f"🟢 {manual_label} traffic predicted")
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(manual_processed)[0]
                positive_idx = list(model.classes_).index(1)
                st.metric(f"Model score for {positive_name}", f"{probs[positive_idx] * 100:.2f}%")
            st.dataframe(manual_df, use_container_width=True)
            st.caption("A model prediction is an indicator for investigation, not proof of malicious activity.")
        except Exception as exc:
            st.error(f"Manual prediction failed: {exc}")

    # =========================================================
# 6. CSV ANALYSIS
# =========================================================

if uploaded_file is None:
    st.info("Upload a supported CTU-13 or UNSW-NB15 CSV to run dataset analysis.")
elif dataset_error:
    st.error(f"Dataset detection failed: {dataset_error}")
else:
    try:
        dataset_name = "CTU-13" if detected_type == "CTU" else "UNSW-NB15"
        processed_data = preprocess_active(uploaded_data, detected_type)
        with extras.scanning(uploaded_file.name):
            predictions = np.asarray(model.predict(processed_data)).astype(int)
        positive_name = "Botnet" if detected_type == "CTU" else "Attack"
        actual_column = "Target" if detected_type == "CTU" else "label"

        results = uploaded_data.copy()
        results["Prediction"] = np.where(predictions == 1, positive_name, "Normal")

        positive_count = int((predictions == 1).sum())
        ui.counter(positive_count)
        extras.show(selected_page, uploaded_data, predictions, positive_name)
        import game
        game.play(selected_page, uploaded_data, predictions, uploaded_file.name)
        normal_count = int((predictions == 0).sum())
        total_count = len(predictions)
        positive_percentage = positive_count / total_count * 100 if total_count else 0.0
        normal_percentage = normal_count / total_count * 100 if total_count else 0.0

        # Session detection history (avoid duplicate on Streamlit reruns)
        history_id = (uploaded_file.name, uploaded_file.size, detected_type)
        if st.session_state.last_history_id != history_id:
            st.session_state.detection_history.append({
                "Date & Time": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
                "Dataset": dataset_name,
                "File Name": uploaded_file.name,
                "Total Records": total_count,
                "Botnet/Attack": positive_count,
                "Normal": normal_count
            })
            st.session_state.last_history_id = history_id


        has_valid_labels = False
        actual = None
        predicted_valid = None
        if actual_column in uploaded_data.columns:
            actual_numeric = pd.to_numeric(uploaded_data[actual_column], errors="coerce")
            valid_mask = actual_numeric.notna() & actual_numeric.isin([0, 1])
            actual = actual_numeric[valid_mask].astype(int)
            predicted_valid = predictions[valid_mask.to_numpy()]
            has_valid_labels = len(actual) > 0
        accuracy = precision = recall = f1 = None
        if has_valid_labels:
            accuracy = accuracy_score(actual, predicted_valid)
            precision = precision_score(actual, predicted_valid, zero_division=0)
            recall = recall_score(actual, predicted_valid, zero_division=0)
            f1 = f1_score(actual, predicted_valid, zero_division=0)

        if selected_page.startswith("🏠 Overview"):
            st.divider()
            st.header("📊 Network Security Dashboard")
            dataset_name = "CTU-13" if detected_type == "CTU" else "UNSW-NB15"
            st.success(f"{dataset_name} detected — matching model selected automatically.")
            st.write(f"**File:** {uploaded_file.name}  |  **Rows:** {len(uploaded_data):,}  |  **Columns:** {len(uploaded_data.columns)}")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Records", f"{total_count:,}")
            m2.metric(f"{positive_name} Records", f"{positive_count:,}")
            m3.metric("Normal Records", f"{normal_count:,}")
            m4.metric("Suspicious Traffic", f"{positive_percentage:.2f}%")

            with st.expander("Preview predictions", expanded=True):
                st.dataframe(results.head(25), use_container_width=True)

            # Traffic distribution
            st.subheader("📈 Traffic Distribution")
            traffic_df = pd.DataFrame({
                "Traffic Type": [positive_name, "Normal"],
                "Records": [positive_count, normal_count]
            })
            st.bar_chart(traffic_df, x="Traffic Type", y="Records")

            # =================================================
        alert_threshold = st.sidebar.slider(
            "Alert threshold (%)", min_value=1, max_value=50, value=5,
            help="Configurable project threshold; not a validated real-world severity standard."
        )
        if positive_count == 0:
            threat_level = "Low"
            security_status = "No suspicious traffic was flagged by the model."
        elif positive_percentage >= 20:
            threat_level = "High"
            security_status = "A high proportion of traffic was flagged for investigation."
        elif positive_percentage >= alert_threshold:
            threat_level = "Medium"
            security_status = "Suspicious traffic exceeded the configured alert threshold."
        else:
            threat_level = "Low"
            security_status = "Some traffic was flagged, but it is below the configured alert threshold."

        if selected_page.startswith("🚨 Threat Center"):
            # FEATURE 1: THREAT ALERT SYSTEM
            # =================================================
            st.divider()
            st.header("🚨 Threat Alert Center")
            if threat_level == "High":
                st.error(f"🔴 HIGH ALERT — {positive_count:,} {positive_name} records ({positive_percentage:.2f}%).")
            elif threat_level == "Medium":
                st.warning(f"🟠 MEDIUM ALERT — {positive_count:,} {positive_name} records ({positive_percentage:.2f}%).")
            elif positive_count == 0:
                st.success("🟢 No suspicious traffic flagged. No alert generated.")
            else:
                st.info(f"🟡 LOW ALERT — {positive_count:,} records flagged ({positive_percentage:.2f}%).")

            st.caption("Severity is assigned using the percentage of model-flagged records. It is not confirmation of an actual attack.")
            suspicious_records = results.loc[predictions == 1]
            with st.expander(f"Investigate flagged records ({positive_count:,})"):
                if not suspicious_records.empty:
                    st.dataframe(suspicious_records.head(500), use_container_width=True)
                    st.caption("Showing at most 500 flagged rows in this preview.")
                else:
                    st.info("No records were flagged by the model.")

            st.subheader("💡 Security Recommendations")
            if threat_level == "High":
                st.write("- Prioritize review of flagged records.\n- Check source and destination endpoints.\n- Correlate with firewall and endpoint logs before taking action.")
            elif threat_level == "Medium":
                st.write("- Review flagged connections.\n- Monitor repeated communication patterns.\n- Validate alerts against other security evidence.")
            else:
                st.write("- Continue routine network monitoring.\n- Review any individually flagged records.\n- A low score does not guarantee the network is safe.")

            # =================================================
        if selected_page.startswith("🌐 Traffic Insights"):
            # FEATURE 2: PROTOCOL ANALYSIS
            # =================================================
            st.divider()
            st.header("🌐 Protocol Analysis")
            protocol_col = "Proto" if detected_type == "CTU" else "proto"
            if protocol_col in uploaded_data.columns:
                protocol_values = uploaded_data[protocol_col].fillna("Unknown").astype(str).str.upper()
                protocol_summary = (
                    pd.DataFrame({"Protocol": protocol_values, "Prediction": results["Prediction"]})
                    .groupby(["Protocol", "Prediction"]).size()
                    .unstack(fill_value=0)
                )
                st.write("Traffic records grouped by network protocol and model prediction.")
                st.bar_chart(protocol_summary)
                st.dataframe(protocol_summary.reset_index(), use_container_width=True)
            else:
                st.info(f"Protocol column '{protocol_col}' was not found in this file.")

            # =================================================
            # FEATURE 3: DETECTION TIMELINE
            # =================================================
            st.divider()
            st.header("📈 Detection Timeline")
            time_candidates = ["StartTime", "stime", "Stime", "Timestamp", "timestamp", "ts", "Time"]
            time_col = next((c for c in time_candidates if c in uploaded_data.columns), None)
            if time_col:
                timeline = pd.DataFrame({
                    "Time": pd.to_datetime(uploaded_data[time_col], errors="coerce"),
                    "Suspicious": (predictions == 1).astype(int)
                }).dropna(subset=["Time"])
                if not timeline.empty:
                    timeline = timeline.set_index("Time").sort_index()
                    timeline = timeline.resample("1min")["Suspicious"].sum().to_frame()
                    timeline.columns = ["Flagged Records"]
                    st.line_chart(timeline)
                    st.caption(f"Counts of model-flagged records per minute, using '{time_col}'.")
                else:
                    st.info(f"Column '{time_col}' exists but could not be parsed as a date/time.")
            else:
                st.info("No recognized timestamp column was found. Showing an ordered-record trend instead; this is not a clock-time timeline.")
                chunk_size = max(1, int(np.ceil(total_count / 50)))
                trend_rows = []
                for start in range(0, total_count, chunk_size):
                    stop = min(start + chunk_size, total_count)
                    trend_rows.append({
                        "Record group": f"{start + 1}-{stop}",
                        "Flagged records": int((predictions[start:stop] == 1).sum())
                    })
                if trend_rows:
                    st.line_chart(pd.DataFrame(trend_rows).set_index("Record group"))

            # =================================================
        if selected_page.startswith("🧪 Model Lab"):
            # MODEL EVALUATION
            # =================================================
            st.divider()
            st.header("📊 Model Performance Evaluation")
            if has_valid_labels:
                a, b, c, d = st.columns(4)
                a.metric("Accuracy", f"{accuracy * 100:.2f}%")
                b.metric("Precision", f"{precision * 100:.2f}%")
                c.metric("Recall", f"{recall * 100:.2f}%")
                d.metric("F1 Score", f"{f1 * 100:.2f}%")
                cm = confusion_matrix(actual, predicted_valid, labels=[0, 1])
                st.subheader("Confusion Matrix")
                st.dataframe(pd.DataFrame(
                    cm,
                    index=["Actual Normal", f"Actual {positive_name}"],
                    columns=["Predicted Normal", f"Predicted {positive_name}"]
                ))
                report = classification_report(
                    actual, predicted_valid, labels=[0, 1],
                    target_names=["Normal", positive_name],
                    output_dict=True, zero_division=0
                )
                st.subheader("Classification Report")
                st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)
            else:
                st.info(f"No valid binary '{actual_column}' labels found. Evaluation metrics require actual 0/1 labels.")

            # Feature importance from the saved model
            st.divider()
            st.header("⭐ Model Feature Importance")
            if hasattr(model, "feature_importances_"):
                importance_names = feature_columns if detected_type == "CTU" else selected_features
                importance_df = pd.DataFrame({
                    "Feature": importance_names,
                    "Importance": model.feature_importances_
                }).sort_values("Importance", ascending=False).head(15)
                st.bar_chart(importance_df.set_index("Feature"))
                st.dataframe(importance_df, hide_index=True, use_container_width=True)
            else:
                st.info("The selected model does not expose built-in feature importance.")

            # =================================================
        if selected_page.startswith("🧠 Explainable AI"):
            # FEATURE 4: EXPLAINABLE AI (SHAP)
            # =================================================
            st.divider()
            st.header("🧠 Explainable AI — SHAP")
            st.write("SHAP explanations estimate how input features contribute to a model prediction.")
            explain_rows = min(5, processed_data.shape[0])
            if st.button("Generate SHAP explanation for sample records"):
                try:
                    import shap
                    sample_x = processed_data[:explain_rows]
                    if hasattr(sample_x, "toarray"):
                        sample_x = sample_x.toarray()
                    sample_x = np.asarray(sample_x)
                    explainer = shap.TreeExplainer(model)
                    shap_values = explainer.shap_values(sample_x)
                    if isinstance(shap_values, list):
                        positive_shap = np.asarray(shap_values[-1])
                    else:
                        positive_shap = np.asarray(shap_values)
                        if positive_shap.ndim == 3:
                            positive_shap = positive_shap[:, :, -1]
                    if positive_shap.ndim == 1:
                        positive_shap = positive_shap.reshape(1, -1)
                    mean_abs = np.mean(np.abs(positive_shap), axis=0)
                    shap_names = feature_columns if detected_type == "CTU" else selected_features
                    if len(shap_names) != len(mean_abs):
                        raise ValueError(
                            f"Feature mismatch: {len(shap_names)} names but {len(mean_abs)} SHAP values."
                        )
                    shap_df = pd.DataFrame({
                        "Feature": shap_names,
                        "Mean |SHAP value|": mean_abs
                    }).sort_values("Mean |SHAP value|", ascending=False).head(15)
                    st.subheader("Most influential features in this sample")
                    st.bar_chart(shap_df.set_index("Feature"))
                    st.dataframe(shap_df, hide_index=True, use_container_width=True)
                    st.caption("This is a sample-level global summary for the selected records, not a causal explanation.")
                except ImportError:
                    st.warning("SHAP is not installed. Install it with: pip install shap")
                except Exception as exc:
                    st.error(f"Unable to generate SHAP explanation: {exc}")
            st.caption("SHAP is optional. Install the package to enable this section.")

            # =================================================
        if selected_page.startswith("🧪 Model Lab"):
            # FEATURE 5: MODEL COMPARISON DASHBOARD
            # =================================================
            st.divider()
            st.header("🤖 Model Comparison Dashboard")
            st.write("Compares baseline classifiers on a held-out split of the uploaded dataset, when valid labels are available.")
            if has_valid_labels:
                if st.button("Run model comparison"):
                    try:
                        X_compare = processed_data
                        y_compare = pd.to_numeric(uploaded_data[actual_column], errors="coerce")
                        valid_all = y_compare.notna() & y_compare.isin([0, 1])
                        X_compare = X_compare[valid_all.to_numpy()]
                        y_compare = y_compare[valid_all].astype(int).to_numpy()
                        if len(y_compare) > 20000:
                            rng = np.random.RandomState(42)
                            chosen = rng.choice(len(y_compare), 20000, replace=False)
                            if isinstance(X_compare, pd.DataFrame):
                                X_compare = X_compare.iloc[chosen]
                            else:
                                X_compare = X_compare[chosen]
                            y_compare = y_compare[chosen]
                        if len(np.unique(y_compare)) < 2 or np.min(np.bincount(y_compare)) < 2:
                            st.warning("Need at least two examples from each class to compare models.")
                        else:
                            X_train, X_test, y_train, y_test = train_test_split(
                                X_compare, y_compare, test_size=0.25,
                                random_state=42, stratify=y_compare
                            )
                            candidates = {
                                "Random Forest": RandomForestClassifier(
                                    n_estimators=100, random_state=42,
                                    n_jobs=-1, class_weight="balanced"
                                ),
                                "Extra Trees": ExtraTreesClassifier(
                                    n_estimators=100, random_state=42,
                                    n_jobs=-1, class_weight="balanced"
                                ),
                                "Decision Tree": DecisionTreeClassifier(
                                    random_state=42, class_weight="balanced"
                                )
                            }
                            comparison_rows = []
                            progress = st.progress(0)
                            for i, (name, candidate) in enumerate(candidates.items(), start=1):
                                candidate.fit(X_train, y_train)
                                pred = candidate.predict(X_test)
                                comparison_rows.append({
                                    "Model": name,
                                    "Accuracy": accuracy_score(y_test, pred),
                                    "Precision": precision_score(y_test, pred, zero_division=0),
                                    "Recall": recall_score(y_test, pred, zero_division=0),
                                    "F1 Score": f1_score(y_test, pred, zero_division=0)
                                })
                                progress.progress(i / len(candidates))
                            comparison_df = pd.DataFrame(comparison_rows).set_index("Model")
                            st.dataframe((comparison_df * 100).round(2), use_container_width=True)
                            st.bar_chart(comparison_df[["Accuracy", "Precision", "Recall", "F1 Score"]])
                            st.caption("These are fresh baseline results on a split of this uploaded file. They are not the official test results of the saved production model.")
                    except Exception as exc:
                        st.error(f"Model comparison failed: {exc}")
            else:
                st.info("Upload a dataset containing valid actual 0/1 labels to run a fair model comparison.")

            # =================================================
        if selected_page.startswith("📄 Reports & History"):
            # FEATURE 6: PDF SECURITY REPORT
            # =================================================
            st.divider()
            st.header("📄 PDF Security Report")

            def build_pdf_report():
                from reportlab.lib.pagesizes import A4
                from reportlab.lib import colors
                from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
                from reportlab.lib.units import mm
                from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
                buffer = io.BytesIO()
                doc = SimpleDocTemplate(
                    buffer, pagesize=A4,
                    rightMargin=18*mm, leftMargin=18*mm,
                    topMargin=18*mm, bottomMargin=18*mm
                )
                styles = getSampleStyleSheet()
                styles.add(ParagraphStyle(
                    name="ReportTitle", parent=styles["Title"],
                    textColor=colors.HexColor("#087f5b"), fontSize=19, spaceAfter=10
                ))
                story = [
                    Paragraph("BOTNET TRAFFIC DETECTION — NETWORK SECURITY REPORT", styles["ReportTitle"]),
                    Paragraph(f"Generated: {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}", styles["Normal"]),
                    Paragraph(f"Dataset: {dataset_name}", styles["Normal"]),
                    Paragraph(f"File: {uploaded_file.name}", styles["Normal"]),
                    Spacer(1, 10),
                    Paragraph("Traffic Summary", styles["Heading2"])
                ]
                table_data = [
                    ["Metric", "Value"],
                    ["Total records", f"{total_count:,}"],
                    [f"{positive_name} records", f"{positive_count:,}"],
                    ["Normal records", f"{normal_count:,}"],
                    [f"{positive_name} traffic", f"{positive_percentage:.2f}%"],
                    ["Normal traffic", f"{normal_percentage:.2f}%"],
                    ["Threat level", threat_level],
                    ["Security status", security_status],
                ]
                table = Table(table_data, colWidths=[75*mm, 85*mm])
                table.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#123047")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#9aaeb8")),
                    ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f2f7f8")),
                    ("PADDING", (0, 0), (-1, -1), 7),
                ]))
                story.extend([table, Spacer(1, 12)])
                if has_valid_labels:
                    story.append(Paragraph("Model Evaluation", styles["Heading2"]))
                    eval_table = [
                        ["Metric", "Score"],
                        ["Accuracy", f"{accuracy * 100:.2f}%"],
                        ["Precision", f"{precision * 100:.2f}%"],
                        ["Recall", f"{recall * 100:.2f}%"],
                        ["F1 Score", f"{f1 * 100:.2f}%"],
                    ]
                    et = Table(eval_table, colWidths=[75*mm, 85*mm])
                    et.setStyle(TableStyle([
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#123047")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#9aaeb8")),
                        ("PADDING", (0, 0), (-1, -1), 7),
                    ]))
                    story.append(et)
                story.extend([
                    Spacer(1, 12),
                    Paragraph("Recommendation", styles["Heading2"]),
                    Paragraph(
                        "Review model-flagged records and corroborate findings with network, endpoint, "
                        "and security logs before taking action.", styles["BodyText"]
                    ),
                    Spacer(1, 8),
                    Paragraph(
                        "Disclaimer: Predictions are generated by a machine-learning model and do not "
                        "prove malicious activity or guarantee network safety.", styles["Italic"]
                    )
                ])
                doc.build(story)
                buffer.seek(0)
                return buffer.getvalue()

            try:
                pdf_bytes = build_pdf_report()
                st.download_button(
                    "⬇️ Download PDF Security Report",
                    data=pdf_bytes,
                    file_name="cyberguard_security_report.pdf",
                    mime="application/pdf"
                )
            except ImportError:
                st.warning("PDF report dependency missing. Install it with: pip install reportlab")
            except Exception as exc:
                st.error(f"Could not generate PDF report: {exc}")

            # Existing TXT report and CSV results
            txt_report = f"""BOTNET TRAFFIC DETECTION - NETWORK SECURITY REPORT
    Generated: {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}
    Dataset: {dataset_name}
    File: {uploaded_file.name}

    Total records: {total_count}
    {positive_name} records: {positive_count}
    Normal records: {normal_count}
    {positive_name} traffic: {positive_percentage:.2f}%
    Normal traffic: {normal_percentage:.2f}%
    Threat level: {threat_level}
    Security status: {security_status}

    Note: Model predictions should be verified using other security evidence.
    """
            st.download_button(
                "⬇️ Download TXT Security Report",
                data=txt_report,
                file_name="network_security_report.txt",
                mime="text/plain"
            )
            st.download_button(
                "⬇️ Download Detection Results CSV",
                data=results.to_csv(index=False).encode("utf-8"),
                file_name="network_detection_results.csv",
                mime="text/csv"
            )

    except Exception as exc:
        st.error(f"Error processing dataset: {exc}")

if selected_page.startswith("📄 Reports & History"):
    # =========================================================
    # 7. DETECTION HISTORY
    # =========================================================

    st.divider()
    st.header("🕒 Detection History")
    if st.session_state.detection_history:
        history_df = pd.DataFrame(st.session_state.detection_history)
        st.dataframe(history_df, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download Detection History CSV",
            data=history_df.to_csv(index=False).encode("utf-8"),
            file_name="detection_history.csv",
            mime="text/csv"
        )
        if st.button("🗑️ Clear Detection History"):
            st.session_state.detection_history = []
            st.session_state.last_history_id = None
            st.rerun()
    else:
        st.info("No detection history yet. Upload a supported dataset to begin.")

st.sidebar.divider()
st.sidebar.caption("Botnet Traffic Detection | Research / academic prototype")
