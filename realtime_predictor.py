import pandas as pd
import time
import joblib
import numpy as np
from datetime import datetime, timedelta

# Load ML model
model = joblib.load("machine_failure_model.pkl")

# Load original dataset for value ranges
df = pd.read_csv("machines_data.csv")

# Function to generate 5-minute new noisy data
def generate_new_sensor_data():

    anomaly_chance = np.random.rand()
    if anomaly_chance < 0.20:   # 20% chance for abnormal spike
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


print("Real-time monitoring started (every 5 minutes)...")

while True:
    new_data = generate_new_sensor_data()

    features = [[
        new_data["Temperature"],
        new_data["Pressure"],
        new_data["Vibration"],
        new_data["Humidity"]
    ]]

    prediction = model.predict(features)[0]

    status = "SAFE" if prediction == 0 else "⚠ FAILURE RISK"

    print("\n-------------------------------------")
    print("Time:", new_data["Timestamp"])
    print("Temperature:", round(new_data["Temperature"], 2))
    print("Pressure:", round(new_data["Pressure"], 2))
    print("Vibration:", round(new_data["Vibration"], 2))
    print("Humidity:", round(new_data["Humidity"], 2))
    print("Status:", status)
    print("-------------------------------------")

    # Wait 5 minutes (use 5 seconds for testing)
    time.sleep(5)  # change to 300 for 5 minutes
