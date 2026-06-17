import joblib
import pandas as pd

# Load model and encoders
model = joblib.load("saved_model.pkl")
encoders = joblib.load("label_encoders.pkl")

segment_encoder = encoders["segment_encoder"]
topic_encoder = encoders["topic_encoder"]
time_encoder = encoders["time_encoder"]
engagement_encoder = encoders["engagement_encoder"]

# Example program
new_data = pd.DataFrame({
    "Segment_Type": [
        segment_encoder.transform(["Music"])[0]
    ],
    "Topic": [
        topic_encoder.transform(["Afrobeat"])[0]
    ],
    "Time_of_Day": [
        time_encoder.transform(["Evening"])[0]
    ],
    "Duration": [15],
    "Host_Popularity": [9],
    "Listener_Calls": [70],
    "SMS_Count": [100],
    "Social_Media_Mentions": [180]
})

# Make prediction
prediction = model.predict(new_data)

# Convert number back to text
engagement = engagement_encoder.inverse_transform(prediction)

print("Predicted Engagement:", engagement[0])

# Recommendation engine
if engagement[0] == "High":
    print("Recommendation:")
    print("- Maintain similar content.")
    print("- Continue current schedule.")
    print("- Encourage audience interaction.")

elif engagement[0] == "Medium":
    print("Recommendation:")
    print("- Improve audience participation.")
    print("- Increase promotions.")
    print("- Review content quality.")

else:
    print("Recommendation:")
    print("- Consider changing topics.")
    print("- Adjust broadcast time.")
    print("- Increase audience engagement strategies.")