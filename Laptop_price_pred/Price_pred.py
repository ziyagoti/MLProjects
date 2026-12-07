# Regression Project
import streamlit as st
import pandas as pd
import joblib

# Load Dataset
df = pd.read_csv("laptop_price.csv", encoding="latin1")

# Convert Data
df["Ram"] = df["Ram"].str.replace("GB", "").astype(float)
df["Weight"] = df["Weight"].str.replace("kg", "").astype(float)

# Load Saved Model
model_data = joblib.load("C:\\TOPS\\Projects\\LaptopPricePred\\best_pred_model.pkl")

model = model_data["model"]
scaler = model_data["scaler"]
feature_columns = model_data["feature_columns"]

# App Title
st.title("Laptop Price Prediction 💻")
st.write("Select Laptop Details to Predict Its Price")

st.header("Laptop Specifications")

# User Inputs
company = st.selectbox("Company", sorted(df["Company"].unique()))

product = st.selectbox("Product", sorted(df["Product"].unique()))

typename = st.selectbox("Laptop Type", sorted(df["TypeName"].unique()))

inches = st.selectbox("Screen Size (Inches)", sorted(df["Inches"].unique()))

screen = st.selectbox("Screen Resolution", sorted(df["ScreenResolution"].unique()))

cpu = st.selectbox("CPU", sorted(df["Cpu"].unique()))

ram = st.selectbox("RAM (GB)", sorted(df["Ram"].unique()))

memory = st.selectbox("Memory", sorted(df["Memory"].unique()))

gpu = st.selectbox("GPU", sorted(df["Gpu"].unique()))

opsys = st.selectbox("Operating System", sorted(df["OpSys"].unique()))

weight = st.selectbox("Weight (kg)", sorted(df["Weight"].unique()))

# Prediction Button
if st.button("Predict Laptop Price"):

    # Create Input Data
    input_data = pd.DataFrame([{
        "Company": company,
        "Product": product,
        "TypeName": typename,
        "Inches": inches,
        "ScreenResolution": screen,
        "Cpu": cpu,
        "Ram": ram,
        "Memory": memory,
        "Gpu": gpu,
        "OpSys": opsys,
        "Weight": weight
    }])

    # One Hot Encoding
    input_encoded = pd.get_dummies(
        input_data,
        drop_first=False,
        dtype=int
    )

    # Match Training Columns
    input_encoded = input_encoded.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Scaling
    input_scaled = scaler.transform(input_encoded)

    # Predict Price
    prediction = model.predict(input_scaled)[0]

    # Display Result
    st.success(f"Predicted Laptop Price: €{prediction:,.2f}")
