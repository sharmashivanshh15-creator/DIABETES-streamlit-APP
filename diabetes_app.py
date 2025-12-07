import streamlit as st
import numpy as np
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_curve, roc_auc_score

# 1) LOAD MODEL, SCALER, FEATURE NAMES
model = joblib.load("diabetes_model.pkl")
scaler = joblib.load("diabetes_scaler.pkl")
feature_names = joblib.load("diabetes_features.pkl")

# 2) LOAD DATA AGAIN TO COMPUTE ACCURACY + ROC AUC
url = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
df = pd.read_csv(url)

# same cleaning as training
cols_to_fix = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
for col in cols_to_fix:
    median_value = df[col].median()
    df[col] = df[col].replace(0, median_value)

X = df[feature_names].values
y = df["Outcome"].values

# same split as training
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# scale using the SAME scaler we trained earlier
X_test_scaled = scaler.transform(X_test)

# predictions on test set
y_pred_test = model.predict(X_test_scaled)
test_acc = accuracy_score(y_test, y_pred_test)

# probabilities for ROC
y_proba_test = model.predict_proba(X_test_scaled)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_proba_test)
auc = roc_auc_score(y_test, y_proba_test)

# 3) PAGE CONFIG
st.set_page_config(
    page_title="Diabetes Risk Predictor",
    page_icon="🩺",
    layout="wide"
)

# 4) TITLE + DESCRIPTION
st.markdown("""
    <h1 style='text-align: center; color: #FF4B4B;'>
        🩺 Diabetes Risk Predictor
    </h1>
    <p style='text-align: center; font-size: 18px;'>
        Enter patient details in the sidebar to estimate the risk of diabetes.
    </p>
""", unsafe_allow_html=True)

st.write("---")

# 5) SIDEBAR INPUTS
st.sidebar.header("⚙️ Patient Information")
st.sidebar.write("Fill in all the values below:")

pregnancies = st.sidebar.number_input("Pregnancies", min_value=0, max_value=20, value=1)
glucose = st.sidebar.number_input("Glucose", min_value=0, max_value=300, value=120)
blood_pressure = st.sidebar.number_input("Blood Pressure", min_value=0, max_value=200, value=70)
skin_thickness = st.sidebar.number_input("Skin Thickness", min_value=0, max_value=100, value=20)
insulin = st.sidebar.number_input("Insulin", min_value=0, max_value=900, value=80)
bmi = st.sidebar.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0, format="%.1f")
dpf = st.sidebar.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5, format="%.3f")
age = st.sidebar.number_input("Age", min_value=1, max_value=120, value=33)

# 6) PACK INPUT + SCALE
input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness,
                        insulin, bmi, dpf, age]])
input_scaled = scaler.transform(input_data)

# 7) LAYOUT: 2 MAIN COLUMNS
left_col, right_col = st.columns([2, 1])

with left_col:
    st.markdown("## 🔍 Prediction")
    if st.button("🚀 Predict Diabetes Risk", use_container_width=True):
        pred_class = model.predict(input_scaled)[0]
        pred_proba = model.predict_proba(input_scaled)[0, 1]

        if pred_class == 1:
            st.error(
                f"### ⚠️ High Risk of Diabetes\nProbability: **{pred_proba:.2f}**",
                icon="🚨"
            )
        else:
            st.success(
                f"### ✅ Low Risk of Diabetes\nProbability: **{pred_proba:.2f}**",
                icon="🟢"
            )

        st.write("---")
        st.markdown("### 📊 Model Prediction Details")
        st.write(f"- Predicted class: **{int(pred_class)}** (1 = diabetic, 0 = non-diabetic)")
        st.write(f"- Predicted probability of diabetes: **{pred_proba:.3f}**")

with right_col:
    st.markdown("## 📈 Model Performance")
    st.write(f"- **Test Accuracy:** `{test_acc:.3f}`")
    st.write(f"- **ROC AUC:** `{auc:.3f}`")

    show_roc = st.button("📉 Show ROC Curve")
    if show_roc:
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.plot(fpr, tpr, label=f"ROC Curve (AUC = {auc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", label="Random Classifier")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve")
        ax.legend()
        ax.grid(True)
        st.pyplot(fig)