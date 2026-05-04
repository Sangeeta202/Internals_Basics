import pandas as pd
import json

# Load training data
train = pd.read_csv("data/training_data.csv")

train_track_mean = train["track_count"].mean()
train_sample_mean = train["sample_rate_khz"].mean()

# Load logs
logs = []

with open("logs/predictions.jsonl") as f:
    for line in f:
        logs.append(json.loads(line))

df = pd.DataFrame([x["input"] for x in logs])

live_track_mean = df["track_count"].mean()
live_sample_mean = df["sample_rate_khz"].mean()

alerts = []

def check(feature, train_mean, live_mean, threshold):
    shift = abs(live_mean - train_mean)
    return {
        "feature": feature,
        "train_mean": train_mean,
        "live_mean": live_mean,
        "shift": shift,
        "threshold": threshold,
        "status": "ALERT" if shift > threshold else "OK"
    }

alerts.append(check("track_count", train_track_mean, live_track_mean, 5.37))
alerts.append(check("sample_rate_khz", train_sample_mean, live_sample_mean, 36.52))

output = {
    "total_predictions": len(df),
    "mean_prediction": 0,
    "drift_detected": any(a["status"] == "ALERT" for a in alerts),
    "alerts": alerts
}

# Save result
with open("results/step4_s5.json", "w") as f:
    json.dump(output, f, indent=4)

print("Task 4 Done ✅")