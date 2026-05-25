import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

# Page config
st.set_page_config("Logistic Regression with Diabetes Dataset", layout="centered")

# Load CSS
def load_css(file):
    with open(file) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css("style.css")

# Title
st.markdown(
    """
<div class="card">
<h1>Logistic Regression with Diabetes Dataset</h1>
<p>Predict whether a patient has diabetes using clinical measurements from the Pima Indians dataset.</p>
</div>
""",
    unsafe_allow_html=True,
)

# Load data
@st.cache_data
def load_data():
    return pd.read_csv("diabetes.csv")


df = load_data()

df.columns = df.columns.str.lower()

# Clean missing values encoded as zeros for some medical features
def fill_missing_values(dataset):
    missing_cols = ["glucose", "bloodpressure", "skinthickness", "insulin", "bmi"]
    for col in missing_cols:
        dataset[col] = dataset[col].replace(0, np.nan)
        dataset[col] = dataset[col].fillna(dataset[col].median())
    return dataset


df = fill_missing_values(df)

# Dataset preview
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Dataset Preview")
st.dataframe(df.head())
st.markdown(
    f"<p>The dataset contains {df.shape[0]} records and predicts <b>Outcome</b> where 1 means diabetes and 0 means no diabetes.</p>",
    unsafe_allow_html=True,
)
st.markdown("</div>", unsafe_allow_html=True)

# Target distribution
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Outcome Distribution")
fig0, ax0 = plt.subplots()
sns.countplot(x=df["outcome"].map({0: "No Diabetes", 1: "Diabetes"}), palette="Set2", ax=ax0)
ax0.set_xlabel("")
ax0.set_ylabel("Count")
ax0.set_title("Diabetes Outcome Distribution")
st.pyplot(fig0)
st.markdown("</div>", unsafe_allow_html=True)

# Prepare features and labels
feature_columns = [col for col in df.columns if col != "outcome"]
X = df[feature_columns]
y = df["outcome"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = LogisticRegression(solver="liblinear", random_state=42)
model.fit(X_train_scaled, y_train)

# Predictions
y_pred = model.predict(X_test_scaled)
y_proba = model.predict_proba(X_test_scaled)[:, 1]

# Metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_proba)

st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Model Performance")

c1, c2, c3 = st.columns(3)
c1.metric("Accuracy", f"{accuracy:.3f}")
c2.metric("Precision", f"{precision:.3f}")
c3.metric("Recall", f"{recall:.3f}")

c4, c5 = st.columns(2)
c4.metric("F1 Score", f"{f1:.3f}")
c5.metric("ROC AUC", f"{roc_auc:.3f}")

st.markdown("</div>", unsafe_allow_html=True)

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Confusion Matrix")
fig1, ax1 = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["No Diabetes", "Diabetes"], yticklabels=["No Diabetes", "Diabetes"], ax=ax1)
ax1.set_xlabel("Predicted")
ax1.set_ylabel("Actual")
st.pyplot(fig1)
st.markdown("</div>", unsafe_allow_html=True)

# Feature coefficients
feature_names = feature_columns
coeff_text = ""
for i, name in enumerate(feature_names):
    coeff_text += f"<b>{name.replace('_', ' ').title()}:</b> {model.coef_[0][i]:.3f}<br>"

st.markdown(
    f"""
<div class="card">
<h3>Model Coefficients</h3>
<p>
{coeff_text}<br>
<b>Intercept:</b> {model.intercept_[0]:.3f}
</p>
</div>
""",
    unsafe_allow_html=True,
)

# Prediction interface
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Predict Diabetes Outcome")

pregnancies = st.slider("Pregnancies", int(df["pregnancies"].min()), int(df["pregnancies"].max()), 1)
glucose = st.slider("Glucose", float(df["glucose"].min()), float(df["glucose"].max()), float(df["glucose"].median()))
bloodpressure = st.slider("Blood Pressure", float(df["bloodpressure"].min()), float(df["bloodpressure"].max()), float(df["bloodpressure"].median()))
skinthickness = st.slider("Skin Thickness", float(df["skinthickness"].min()), float(df["skinthickness"].max()), float(df["skinthickness"].median()))
insulin = st.slider("Insulin", float(df["insulin"].min()), float(df["insulin"].max()), float(df["insulin"].median()))
bmi = st.slider("BMI", float(df["bmi"].min()), float(df["bmi"].max()), float(df["bmi"].median()))
dpf = st.slider("Diabetes Pedigree Function", float(df["diabetespedigreefunction"].min()), float(df["diabetespedigreefunction"].max()), float(df["diabetespedigreefunction"].median()))
age = st.slider("Age", float(df["age"].min()), float(df["age"].max()), float(df["age"].median()))

input_data = pd.DataFrame(
    [[pregnancies, glucose, bloodpressure, skinthickness, insulin, bmi, dpf, age]],
    columns=feature_columns,
)
input_scaled = scaler.transform(input_data)
prob_diabetes = model.predict_proba(input_scaled)[0, 1]
pred_class = model.predict(input_scaled)[0]

result_label = "Diabetes" if pred_class == 1 else "No Diabetes"
prob_percent = prob_diabetes * 100

st.markdown(
    f'<div class="prediction-box"><b>Prediction:</b> {result_label}<br><b>Probability:</b> {prob_percent:.1f}%</div>',
    unsafe_allow_html=True,
)
st.markdown("</div>", unsafe_allow_html=True)

st.markdown(
    """
<div class="card">
<h4>How this model works</h4>
<p>The logistic regression model uses health metrics to estimate the probability that a patient has diabetes.</p>
<p>Adjust the inputs above to see how different clinical values affect the predicted risk.</p>
</div>
""",
    unsafe_allow_html=True,
)
