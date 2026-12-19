import os
import joblib
import pandas as pd
import streamlit as st

from train_knn import FEATURES, TARGET, prepare_dataframe, build_model

st.set_page_config(page_title="Lung Cancer KNN App", page_icon="🫁", layout="centered")
st.title("🫁 Lung Cancer Survey – KNN App")
st.write("Upload the survey CSV, train the KNN model, and try a sample prediction.")
st.warning(
    "Educational project only. This model is not a medical test and cannot diagnose "
    "or rule out lung cancer. Please consult a qualified healthcare professional "
    "for symptoms or medical concerns."
)

MODEL_PATH = "lung_cancer_knn.pkl"

@st.cache_resource
def load_saved_model(path, modified_time):
    saved = joblib.load(path)
    return saved["model"] if isinstance(saved, dict) else saved

model = None
if os.path.exists(MODEL_PATH):
    try:
        model = load_saved_model(MODEL_PATH, os.path.getmtime(MODEL_PATH))
        st.success("Saved KNN model loaded.")
    except Exception as exc:
        st.error(f"Could not load {MODEL_PATH}: {exc}")

st.subheader("1. Train model (CSV upload)")
uploaded = st.file_uploader("Upload survey lung cancer.csv", type=["csv"])

if uploaded is not None:
    try:
        raw_df = pd.read_csv(uploaded)
        clean_df = prepare_dataframe(raw_df)
        st.write(f"Dataset ready: **{len(clean_df)} rows**")
        st.dataframe(clean_df.head(), use_container_width=True)

        if st.button("Train KNN model", type="primary"):
            X = clean_df[FEATURES]
            y = clean_df[TARGET].astype(int)
            trained_model = build_model()
            trained_model.fit(X, y)
            joblib.dump({"model": trained_model, "features": FEATURES}, MODEL_PATH)
            st.cache_resource.clear()
            model = trained_model
            st.session_state["trained_model"] = trained_model
            st.success("Training completed. Model saved as lung_cancer_knn.pkl.")
    except Exception as exc:
        st.error(f"Dataset error: {exc}")

if "trained_model" in st.session_state:
    model = st.session_state["trained_model"]

st.divider()
st.subheader("2. Enter survey details")
st.caption("For Yes/No questions, choose the answer that matches the survey record.")

with st.form("prediction_form"):
    gender = st.selectbox("Gender", ["Male", "Female"])
    age = st.number_input("Age", min_value=1, max_value=110, value=45, step=1)

    c1, c2 = st.columns(2)
    answers = {}
    questions = [
        ("SMOKING", "Smoking"),
        ("YELLOW_FINGERS", "Yellow Fingers"),
        ("ANXIETY", "Anxiety"),
        ("PEER_PRESSURE", "Peer Pressure"),
        ("CHRONIC DISEASE", "Chronic Disease"),
        ("FATIGUE", "Fatigue"),
        ("ALLERGY", "Allergy"),
        ("WHEEZING", "Wheezing"),
        ("ALCOHOL CONSUMING", "Alcohol Consuming"),
        ("COUGHING", "Coughing"),
        ("SHORTNESS OF BREATH", "Shortness of Breath"),
        ("SWALLOWING DIFFICULTY", "Swallowing Difficulty"),
        ("CHEST PAIN", "Chest Pain"),
    ]
    for index, (column, label) in enumerate(questions):
        with (c1 if index % 2 == 0 else c2):
            answers[column] = 2 if st.selectbox(label, ["No", "Yes"], key=column) == "Yes" else 1

    submitted = st.form_submit_button("Predict", use_container_width=True)

if submitted:
    if model is None:
        st.error("Please upload the CSV and click 'Train KNN model' first, or place a trained lung_cancer_knn.pkl file beside app.py.")
    else:
        row = {"GENDER": gender, "AGE": age, **answers}
        input_df = pd.DataFrame([row], columns=FEATURES)
        try:
            result = int(model.predict(input_df)[0])
            if hasattr(model, "predict_proba"):
                probability = model.predict_proba(input_df)[0]
                yes_index = list(model.classes_).index(1)
                st.metric("Model-estimated YES probability", f"{probability[yes_index] * 100:.1f}%")
            if result == 1:
                st.error("KNN model output: YES")
            else:
                st.success("KNN model output: NO")
            st.caption("This is only the model's classification of survey data, not a medical diagnosis.")
        except Exception as exc:
            st.error(f"Prediction error: {exc}")

st.caption("Algorithm: K-Nearest Neighbors (KNN), n_neighbors=2.")
