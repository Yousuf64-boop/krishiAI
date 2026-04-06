"""
train_model.py
==============
Run this ONCE to train the crop recommendation model and save it as a pickle file.

Usage:
    python train_model.py

This creates:
    crop_model.pkl      — trained RandomForestClassifier
    label_encoder.pkl   — LabelEncoder for crop names
"""

import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ─────────────────────────────────────────────────────────────────────────────
# TRAINING DATA
# Each row: [N, P, K, pH, temperature, rainfall, humidity]
# In production, replace with a real dataset (e.g., Kaggle Crop Recommendation)
# ─────────────────────────────────────────────────────────────────────────────

TRAINING_DATA = [
    # N,   P,   K,   pH,  temp, rain, humidity, crop
    [90,  42,  43,  6.5,  21,   200,  82, "Rice"],
    [85,  58,  41,  7.0,  23,   220,  80, "Rice"],
    [60,  55,  44,  6.0,  23,   180,  82, "Rice"],
    [74,  52,  40,  6.5,  22,   190,  81, "Rice"],
    [78,  42,  42,  6.5,  23,   210,  80, "Rice"],

    [20,  67,  20,  7.0,  28,    55,  65, "Wheat"],
    [24,  56,  25,  7.0,  29,    60,  64, "Wheat"],
    [39,  67,  24,  7.5,  27,    58,  66, "Wheat"],
    [28,  51,  21,  7.0,  29,    62,  65, "Wheat"],
    [30,  52,  35,  7.0,  28,    57,  63, "Wheat"],

    [37, 132,  98,  6.0,  27,   150,  65, "Maize"],
    [40, 130, 105,  6.3,  26,   145,  64, "Maize"],
    [35, 128,  99,  6.0,  28,   148,  66, "Maize"],
    [42, 125, 100,  6.2,  27,   150,  65, "Maize"],
    [38, 130, 102,  6.1,  26,   152,  64, "Maize"],

    [20,  27, 100,  5.5,  38,   175,  90, "Sugarcane"],
    [22,  30,  95,  5.8,  36,   180,  88, "Sugarcane"],
    [18,  28,  98,  5.5,  38,   172,  90, "Sugarcane"],
    [21,  25, 100,  5.7,  37,   178,  89, "Sugarcane"],
    [19,  29,  97,  5.6,  38,   175,  90, "Sugarcane"],

    [19,  65,  17,  7.5,  28,    55,  65, "Chickpea"],
    [21,  67,  20,  7.0,  27,    52,  66, "Chickpea"],
    [15,  68,  18,  7.3,  29,    58,  64, "Chickpea"],
    [20,  66,  19,  7.2,  28,    56,  65, "Chickpea"],
    [18,  65,  20,  7.0,  27,    54,  63, "Chickpea"],

    [22,  62,  20,  6.5,  28,    65,  67, "Lentil"],
    [24,  60,  22,  6.8,  29,    68,  65, "Lentil"],
    [20,  63,  21,  6.5,  27,    66,  66, "Lentil"],
    [23,  61,  20,  6.7,  28,    64,  65, "Lentil"],
    [21,  62,  22,  6.6,  29,    67,  64, "Lentil"],

    [25,  60,  60,  6.5,  24,   150,  88, "Coconut"],
    [27,  62,  65,  6.3,  25,   155,  87, "Coconut"],
    [23,  58,  62,  6.5,  24,   148,  89, "Coconut"],
    [26,  61,  63,  6.4,  25,   152,  88, "Coconut"],
    [24,  60,  61,  6.5,  24,   150,  87, "Coconut"],

    [20,  72,  17,  5.8,  27,   150,  85, "Cotton"],
    [23,  75,  18,  6.0,  28,   145,  84, "Cotton"],
    [18,  70,  16,  5.8,  27,   148,  85, "Cotton"],
    [22,  73,  17,  5.9,  28,   152,  84, "Cotton"],
    [21,  71,  18,  5.8,  27,   150,  85, "Cotton"],

    [100, 48,  38,  6.5,  27,   200,  82, "Jute"],
    [102, 45,  40,  6.3,  28,   195,  81, "Jute"],
    [98,  50,  37,  6.5,  27,   202,  83, "Jute"],
    [101, 47,  39,  6.4,  28,   198,  82, "Jute"],
    [99,  48,  38,  6.5,  27,   200,  81, "Jute"],

    [17,  19,  35,  5.0,  36,   170,  92, "Groundnut"],
    [19,  20,  37,  5.2,  35,   168,  91, "Groundnut"],
    [16,  18,  36,  5.0,  36,   172,  93, "Groundnut"],
    [18,  21,  36,  5.1,  35,   170,  92, "Groundnut"],
    [17,  19,  35,  5.0,  36,   171,  91, "Groundnut"],

    [20,  130,  7,  5.8,  25,   250,  90, "Banana"],
    [22,  135,  8,  6.0,  26,   245,  89, "Banana"],
    [18,  128,  7,  5.8,  25,   252,  91, "Banana"],
    [21,  132,  8,  5.9,  26,   248,  90, "Banana"],
    [19,  130,  7,  5.8,  25,   250,  89, "Banana"],

    [16,  68,  25,  6.0,  30,    70,  65, "Soybean"],
    [18,  65,  27,  6.2,  29,    72,  66, "Soybean"],
    [15,  70,  24,  6.0,  30,    68,  64, "Soybean"],
    [17,  67,  26,  6.1,  29,    71,  65, "Soybean"],
    [16,  68,  25,  6.0,  30,    70,  65, "Soybean"],
]

# ─────────────────────────────────────────────────────────────────────────────
# PREPARE DATA
# ─────────────────────────────────────────────────────────────────────────────

X = np.array([[row[0], row[1], row[2], row[3], row[4], row[5], row[6]] for row in TRAINING_DATA])
y_raw = [row[7] for row in TRAINING_DATA]

le = LabelEncoder()
y = le.fit_transform(y_raw)

# ─────────────────────────────────────────────────────────────────────────────
# TRAIN MODEL
# ─────────────────────────────────────────────────────────────────────────────

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    class_weight="balanced"
)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"✅ Model trained — Accuracy: {acc*100:.1f}%")
print(f"   Classes: {list(le.classes_)}")

# ─────────────────────────────────────────────────────────────────────────────
# SAVE MODEL + ENCODER
# ─────────────────────────────────────────────────────────────────────────────

with open("crop_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

print("✅ Saved: crop_model.pkl")
print("✅ Saved: label_encoder.pkl")
print("\nNext step: python manage.py runserver")
