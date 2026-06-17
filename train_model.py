import pandas as pd
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("radio_dataset.csv")
print(df.columns)

# Create encoders
segment_encoder = LabelEncoder()
topic_encoder = LabelEncoder()
time_encoder = LabelEncoder()
engagement_encoder = LabelEncoder()


# Encode categorical columns
df["Segment_Type"] = segment_encoder.fit_transform(df["Segment_Type"])
df["Topic"] = topic_encoder.fit_transform(df["Topic"])
df["Time_of_Day"] = time_encoder.fit_transform(df["Time_of_Day"])
df["Engagement_Level"] = engagement_encoder.fit_transform(df["Engagement_Level"])

# Input features
X = df.drop("Engagement_Level", axis=1)

# Target variable
y = df["Engagement_Level"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create model
model = RandomForestClassifier(random_state=42)

# Train model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print(f"Model Accuracy: {accuracy * 100:.2f}%")

# Save model
joblib.dump(model, "saved_model.pkl")

# Save encoders
encoders = {
    "segment_encoder": segment_encoder,
    "topic_encoder": topic_encoder,
    "time_encoder": time_encoder,
    "engagement_encoder": engagement_encoder
}

joblib.dump(encoders, "label_encoders.pkl")

print("Model saved successfully!")
print("Encoders saved successfully!")