import streamlit as st
import joblib
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

lr_model = joblib.load("house_price_model.pkl")

data = {
    'Area': [1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500],
    'Rooms': [2, 3, 3, 4, 4, 5, 5, 6],
    'Bathrooms': [1, 2, 2, 3, 3, 4, 4, 5],
    'Price': [150000, 200000, 250000, 320000, 400000, 450000, 500000, 600000]
}
df = pd.DataFrame(data)

st.sidebar.title("⚙️ Settings")
model_choice = st.sidebar.selectbox("Choose Model", ["Linear Regression"])

st.title("🏡 Advanced House Price Prediction App")
st.write("This app predicts house prices based on Area, Rooms, and Bathrooms.")

col1, col2, col3 = st.columns(3)
with col1:
    area = st.number_input("Area (sqft)", min_value=500, max_value=10000, value=2000)
with col2:
    rooms = st.number_input("Rooms", min_value=1, max_value=10, value=3)
with col3:
    bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10, value=2)

if st.button("🔮 Predict Price"):
    features = np.array([[area, rooms, bathrooms]])
    
    if model_choice == "Linear Regression":
        prediction = lr_model.predict(features)
   

    st.success(f"💰 Estimated House Price: ${prediction[0]:,.2f}")

   
    st.subheader("📊 Prediction vs Actual (Sample Data)")

 
    df["Predicted"] = lr_model.predict(df[['Area', 'Rooms', 'Bathrooms']])

    fig, ax = plt.subplots()
    ax.plot(df.index, df["Price"], label="Actual Price", marker='o')
    ax.plot(df.index, df["Predicted"], label="Predicted Price", marker='x')
    ax.set_xlabel("Sample Houses")
    ax.set_ylabel("Price ($)")
    ax.legend()
    st.pyplot(fig)