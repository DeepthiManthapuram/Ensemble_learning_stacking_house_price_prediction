import streamlit as st
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.metrics import r2_score

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="🏠 Smart House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

# Load CSS
with open("styles.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# -----------------------------
# TITLE & DESCRIPTION
# -----------------------------
st.markdown("<h1>🏠 Smart House Price Prediction – Stacking Model</h1>", unsafe_allow_html=True)
st.markdown(
    """
    <p class='desc'>
    This application uses a <b>Stacking Ensemble Regression Model</b> to predict
    house prices by combining multiple regression models for higher accuracy.
    </p>
    """,
    unsafe_allow_html=True
)

# -----------------------------
# LOAD DATASET
# -----------------------------
df = pd.read_csv("house_data.csv")

# Use a fixed set of features present in the CSV
FEATURES = ["sqft_living", "bedrooms", "bathrooms", "floors", "sqft_lot"]
X = df[FEATURES]
y = df["price"]

# -----------------------------
# TRAIN TEST SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------
# BASE MODELS
# -----------------------------
base_models = [
    ("lr", LinearRegression()),
    ("dt", DecisionTreeRegressor(random_state=42)),
    ("rf", RandomForestRegressor(random_state=42))
]

meta_model = LinearRegression()

stack_model = StackingRegressor(
    estimators=base_models,
    final_estimator=meta_model,
    cv=5
)

stack_model.fit(X_train, y_train)

# -----------------------------
# SIDEBAR INPUTS
# -----------------------------
st.sidebar.header("🏡 House Features")

sqft_living = st.sidebar.number_input("Living Area (sq ft)", min_value=200)
bedrooms = st.sidebar.number_input("Bedrooms", min_value=0, step=1)
bathrooms = st.sidebar.number_input("Bathrooms", min_value=0.0, step=0.25)
floors = st.sidebar.number_input("Floors", min_value=1.0, step=0.5)
sqft_lot = st.sidebar.number_input("Lot Area (sq ft)", min_value=100)

user_input = np.array([[sqft_living, bedrooms, bathrooms, floors, sqft_lot]])
user_input_scaled = scaler.transform(user_input)

# -----------------------------
# MODEL ARCHITECTURE
# -----------------------------
st.markdown("## 🧠 Model Architecture (Stacking Regressor)")
st.info(
    """
    **Base Models Used**
    - Linear Regression  
    - Decision Tree Regressor  
    - Random Forest Regressor  

    **Meta Model Used**
    - Linear Regression  

    Predictions from base models are combined and passed to the meta-model
    to produce the final house price.
    """
)

# -----------------------------
# PREDICTION BUTTON
# -----------------------------
if st.button("🔘 Predict House Price (Stacking Model)"):

    lr_pred = stack_model.named_estimators_["lr"].predict(user_input_scaled)[0]
    dt_pred = stack_model.named_estimators_["dt"].predict(user_input_scaled)[0]
    rf_pred = stack_model.named_estimators_["rf"].predict(user_input_scaled)[0]

    final_pred = stack_model.predict(user_input_scaled)[0]
    model_score = r2_score(y_test, stack_model.predict(X_test))

    # -----------------------------
    # OUTPUT
    # -----------------------------
    st.markdown("## 💰 Predicted House Price")
    st.success(f"₹ {final_pred:,.2f}")

    st.markdown("### 📊 Base Model Predictions")
    st.write(f"**Linear Regression:** ₹ {lr_pred:,.2f}")
    st.write(f"**Decision Tree:** ₹ {dt_pred:,.2f}")
    st.write(f"**Random Forest:** ₹ {rf_pred:,.2f}")

    st.markdown("### 🧠 Final Stacking Output")
    st.write(f"📈 **Model R² Score:** {model_score:.2f}")

    # -----------------------------
    # BUSINESS EXPLANATION
    # -----------------------------
    st.markdown("## 💼 Business Explanation")
    st.info(
        """
        Based on property size, number of rooms, parking availability,
        and combined predictions from multiple machine learning models,
        the stacking model estimates a realistic market value for the house.

        Using ensemble learning improves price stability and prediction accuracy
        compared to individual models.
        """
    )
