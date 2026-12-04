import streamlit as st
import pandas as pd
import joblib

FEATURES = ["pclass", "sex", "age", "fare"]

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

st.title("Titanic Survival Prediction")
st.write("Predict the estimated survival chance of a Titanic passenger.")

pclass = st.selectbox("Ticket Class", [1, 2, 3])
sex = st.radio("Sex", ["Female", "Male"])
age = st.slider("Age", 1, 80, 30)
fare = st.slider("Fare", 0, 500, 30)

if st.button("Predict"):
    try:
        model = load_model()
        row = pd.DataFrame(
            [[pclass, 1 if sex == "Female" else 0, age, fare]],
            columns=FEATURES
        )
        chance = model.predict_proba(row)[0][1]
        st.metric("Estimated Survival Chance", f"{chance:.0%}")
    except FileNotFoundError:
        st.error("Model file is missing. Please add model.joblib.")

st.caption("Educational example based on historical Titanic data. Not advice.")
