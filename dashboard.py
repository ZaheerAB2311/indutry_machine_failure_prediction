import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
from streamlit_autorefresh import st_autorefresh
import matplotlib.pyplot as plt

# Auto-refresh every 5 seconds
st_autorefresh(interval=5000, key="refresh")

# Load ML model
model = joblib.load("machine_failure_model.pkl")
df = pd.read_csv("machines_data.csv")

# Generate sensor data
def generate_new_sensor_data():
    if np.random.rand() < 0.20:  # 20% anomaly
        return {
            "Timestamp": datetime.now(),
            "Temperature": np.random.normal(df["Temperature"].mean() + 15, 3),
            "Pressure": np.random.normal(df["Pressure"].mean() + 20, 4),
            "Vibration": np.random.normal(df["Vibration"].mean() + 2, 0.5),
            "Humidity": np.random.normal(df["Humidity"].mean() + 10, 3)
        }
    else:
        return {
            "Timestamp": datetime.now(),
            "Temperature": np.random.normal(df["Temperature"].mean(), 2),
            "Pressure": np.random.normal(df["Pressure"].mean(), 3),
            "Vibration": np.random.normal(df["Vibration"].mean(), 0.6),
            "Humidity": np.random.normal(df["Humidity"].mean(), 4)
        }

# Page setup
st.set_page_config(page_title="Machine Monitoring Dashboard", layout="wide")
st.title("🛠 Real-Time Machine Health Monitoring (Matplotlib Line Graphs)")

# Store history
if "history" not in st.session_state:
    st.session_state["history"] = pd.DataFrame(columns=["Timestamp","Temperature","Pressure","Vibration","Humidity"])

# Add new data
new_data = generate_new_sensor_data()
st.session_state["history"] = pd.concat([st.session_state["history"], pd.DataFrame([new_data])], ignore_index=True)

# Predict
x = [[new_data["Temperature"], new_data["Pressure"], new_data["Vibration"], new_data["Humidity"]]]
prediction = model.predict(x)[0]
status = "SAFE" if prediction == 0 else "⚠ FAILURE RISK"

# Show metrics
col1, col2, col3, col4 = st.columns(4)
col1.metric("🌡 Temperature", round(new_data["Temperature"], 2))
col2.metric("🛢 Pressure", round(new_data["Pressure"], 2))
col3.metric("⚙ Vibration", round(new_data["Vibration"], 2))
col4.metric("💧 Humidity", round(new_data["Humidity"], 2))

# Status
if prediction == 0:
    st.success("🟢 MACHINE SAFE")
else:
    st.error("🔴 FAILURE RISK DETECTED!")

st.write("Last Updated:", new_data["Timestamp"])

# ============================
# REAL LINE GRAPHS (Matplotlib)
# ============================
history = st.session_state["history"].tail(50)

st.subheader("📈 Real-Time Sensor Line Graphs (Matplotlib)")

# -------- Temperature --------
fig1, ax1 = plt.subplots()
ax1.plot(history["Timestamp"], history["Temperature"], color="red")
ax1.set_title("Temperature Trend")
ax1.set_xlabel("Time")
ax1.set_ylabel("Temperature (°C)")
plt.xticks(rotation=45)
st.pyplot(fig1)

# -------- Pressure --------
fig2, ax2 = plt.subplots()
ax2.plot(history["Timestamp"], history["Pressure"], color="blue")
ax2.set_title("Pressure Trend")
ax2.set_xlabel("Time")
ax2.set_ylabel("Pressure (kPa)")
plt.xticks(rotation=45)
st.pyplot(fig2)

# -------- Vibration --------
fig3, ax3 = plt.subplots()
ax3.plot(history["Timestamp"], history["Vibration"], color="green")
ax3.set_title("Vibration Trend")
ax3.set_xlabel("Time")
ax3.set_ylabel("Vibration (mm/s)")
plt.xticks(rotation=45)
st.pyplot(fig3)

# -------- Humidity --------
fig4, ax4 = plt.subplots()
ax4.plot(history["Timestamp"], history["Humidity"], color="purple")
ax4.set_title("Humidity Trend")
ax4.set_xlabel("Time")
ax4.set_ylabel("Humidity (%)")
plt.xticks(rotation=45)
st.pyplot(fig4)
