import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load dataset
df = pd.read_csv("machines_data.csv")

X = df[["Temperature", "Pressure", "Vibration", "Humidity"]]
y = df["Failure"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Random Forest
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Save ML model
joblib.dump(model, "machine_failure_model.pkl")

print("Model training complete. Saved as machine_failure_model.pkl")
