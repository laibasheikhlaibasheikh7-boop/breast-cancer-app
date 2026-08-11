import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


# Load Dataset
df = pd.read_csv("breast_cancer_dataset.csv")
df = pd.read_csv("breast_cancer_dataset.csv")

df = df.apply(pd.to_numeric, errors="coerce")
df = df.dropna()

print(df.head())
print(df.dtypes)


# Features and Target
X = df.drop("target", axis=1)
y = df["target"]


# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)


# Training
model.fit(X_train, y_train)


# Testing
prediction = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    prediction
)


print("Model Accuracy:", accuracy)


# Save Model
joblib.dump(model, "breast_cancer_model.pkl")

# Save Scaler
joblib.dump(scaler, "scaler.pkl")


print("Model and Scaler Saved Successfully")