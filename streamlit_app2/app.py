import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import os

st.title("Diabetes Prediction - MSE and R2 Score")

file_path = os.path.join(os.path.dirname(__file__), "diabetes.csv")
data = pd.read_csv(file_path)
X = data.drop("Outcome", axis=1)
y = data["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
st.subheader("Model Performance")

st.write("Mean Squared Error (MSE):")
st.write(mse)

st.write("R2 Score:")
st.write(r2)

