import argparse
import joblib
import numpy as np
import json

# Load model
model = joblib.load("models/best_model.pkl")

parser = argparse.ArgumentParser()

parser.add_argument("--track_count", type=int, required=True)
parser.add_argument("--sample_rate_khz", type=float, required=True)
parser.add_argument("--dynamic_range_db", type=float, required=True)
parser.add_argument("--is_mastered", type=int, required=True)

args = parser.parse_args()

features = np.array([[ 
    args.track_count,
    args.sample_rate_khz,
    args.dynamic_range_db,
    args.is_mastered
]])

prediction = model.predict(features)[0]

print(prediction)

# Save JSON result
output = {
    "image_name": "soundforge-predictor",
    "image_tag": "v1",
    "base_image": "python:3.12-slim",
    "test_input": vars(args),
    "prediction": float(prediction)
}

with open("results/step2_s3.json", "w") as f:
    json.dump(output, f, indent=4)