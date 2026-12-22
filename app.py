import pandas as pd
import streamlit as st
from sklearn.compose import make_column_transformer
from sklearn.ensemble import (RandomForestClassifier,
    GradientBoostingClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
       "master/data/Telco-Customer-Churn.csv")

@st.cache_resource
def train():
    df = pd.read_csv(URL).drop(columns="customerID")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    X, y = df.drop(columns="Churn"), df["Churn"]
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    cat = X.select_dtypes(exclude="number").columns
    num = X.select_dtypes(include="number").columns
    prep = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), cat),
        (StandardScaler(), num))
    vote = VotingClassifier([
        ("lr", LogisticRegression(max_iter=1000)),
        ("rf", RandomForestClassifier(n_estimators=200, random_state=42)),
        ("gb", GradientBoostingClassifier(random_state=42))], voting="soft")
    return make_pipeline(prep, vote).fit(X_train, y_train), X_train.iloc[[0]]

st.title("Customer Churn Prediction")
st.write("Ensemble learning model for telecom customers")
model, sample = train()

tenure = st.slider("Tenure (months)", 0, 72, 12)
monthly = st.slider("Monthly charges", 18, 120, 70)
contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

if st.button("Predict"):
    row = sample.copy()
    row["tenure"] = tenure
    row["MonthlyCharges"] = monthly
    row["TotalCharges"] = tenure * monthly
    row["Contract"] = contract
    p = model.predict_proba(row)[0, 1]
    st.metric("Churn probability", f"{p:.0%}")
    if p >= 0.5:
        st.warning("This customer is likely to leave.")
    else:
        st.success("This customer is likely to stay.")
