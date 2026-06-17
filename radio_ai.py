import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("radio_dataset.csv")

# Create separate encoders
segment_encoder = LabelEncoder()
topic_encoder = LabelEncoder()
time_encoder = LabelEncoder()
engagement_encoder = LabelEncoder()

# Encode columns
df["Segment_Type"] = segment_encoder.fit_transform(df["Segment_Type"])
df["Topic"] = topic_encoder.fit_transform(df["Topic"])
df["Time_of_Day"] = time_encoder.fit_transform(df["Time_of_Day"])
df["Engagement_Level"] = engagement_encoder.fit_transform(df["Engagement_Level"])

# Features and target
X = df.drop("Engagement_Level", axis=1)
y = df["Engagement_Level"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Create and train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Test accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\nAI Radio Programming Assistant")
print("--------------------------------")
print(f"Model Accuracy: {accuracy:.2f}")

# Example prediction
new_segment = [[
    segment_encoder.transform(["Music"])[0],
    topic_encoder.transform(["Afrobeat"])[0],
    time_encoder.transform(["Evening"])[0],
    15,   # Duration
    9,    # Host popularity
    70,   # Listener calls
    100,  # SMS count
    180   # Social media mentions
]]

prediction = model.predict(new_segment)

result = engagement_encoder.inverse_transform(prediction)

print("\nPrediction Example")
print("------------------")
print("Segment Type: Music")
print("Topic: Afrobeat")
print("Time: Evening")
print("Predicted Engagement:", result[0])

# Recommendations
if result[0] == "High":
    print("\nRecommendations:")
    print("- This content is highly engaging.")
    print("- Evening broadcast is recommended.")
    print("- Maintain similar segment duration and style.")

elif result[0] == "Medium":
    print("\nRecommendations:")
    print("- Moderate engagement expected.")
    print("- Improve audience interaction.")

else:
    print("\nRecommendations:")
    print("- Low engagement predicted.")
    print("- Consider changing topic or broadcast time.")