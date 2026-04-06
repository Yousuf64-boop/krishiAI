"""
predictor/views.py
==================
Django view that exposes the /predict endpoint.

POST /predict
    Body (JSON): {
        "N": 60, "P": 45, "K": 80, "pH": 6.5,
        "temperature": 28, "rainfall": 180, "humidity": 70
    }
    Response (JSON): {
        "crop": "Wheat",
        "confidence": 87.4,
        "alternatives": [
            {"crop": "Chickpea", "confidence": 6.2},
            {"crop": "Lentil",   "confidence": 4.1}
        ],
        "feature_importance": {
            "N": 0.18, "P": 0.14, "K": 0.12,
            "pH": 0.10, "temperature": 0.22,
            "rainfall": 0.16, "humidity": 0.08
        }
    }
"""

import os
import pickle
import numpy as np
import json

from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods

# ─────────────────────────────────────────────────────────────────────────────
# Load model + encoder once at startup (module-level, not per-request)
# ─────────────────────────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH   = os.path.join(BASE_DIR, "crop_model.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "label_encoder.pkl")

def _load_pickle(path):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)

model   = _load_pickle(MODEL_PATH)
encoder = _load_pickle(ENCODER_PATH)

FEATURE_NAMES = ["N", "P", "K", "pH", "temperature", "rainfall", "humidity"]

# ─────────────────────────────────────────────────────────────────────────────
# Helper: build response dict from model probabilities
# ─────────────────────────────────────────────────────────────────────────────

def _build_prediction(features: list) -> dict:
    """Run inference and return structured prediction dict."""
    X = np.array([features])
    proba = model.predict_proba(X)[0]          # shape: (n_classes,)
    classes = encoder.classes_                  # array of crop name strings

    # Sort by probability descending
    ranked = sorted(zip(classes, proba), key=lambda x: x[1], reverse=True)

    primary_crop, primary_conf = ranked[0]
    alternatives = [
        {"crop": crop, "confidence": round(conf * 100, 1)}
        for crop, conf in ranked[1:4]           # top 3 alternatives
        if conf > 0.01                          # ignore negligible probabilities
    ]

    # Feature importance from the Random Forest
    importances = model.feature_importances_
    feature_importance = {
        name: round(float(imp), 4)
        for name, imp in zip(FEATURE_NAMES, importances)
    }

    return {
        "crop":               primary_crop,
        "confidence":         round(primary_conf * 100, 1),
        "alternatives":       alternatives,
        "feature_importance": feature_importance,
    }

# ─────────────────────────────────────────────────────────────────────────────
# /predict endpoint
# ─────────────────────────────────────────────────────────────────────────────

@csrf_exempt                              # allow POST from frontend without Django CSRF token
@require_http_methods(["POST", "OPTIONS"])  # OPTIONS needed for CORS preflight
def predict(request):
    """
    POST /predict
    Accepts soil + climate parameters, returns crop recommendation.
    """

    # Handle CORS preflight (OPTIONS request from browser)
    if request.method == "OPTIONS":
        response = JsonResponse({})
        _add_cors_headers(response)
        return response

    # ── Validate model is loaded ──────────────────────────────────────────
    if model is None or encoder is None:
        return _error_response(
            503,
            "Model not found. Run: cd predictor && python train_model.py"
        )

    # ── Parse request body ────────────────────────────────────────────────
    try:
        body = json.loads(request.body)
    except (json.JSONDecodeError, ValueError):
        return _error_response(400, "Invalid JSON body.")

    # ── Validate required fields ──────────────────────────────────────────
    missing = [f for f in FEATURE_NAMES if f not in body]
    if missing:
        return _error_response(400, f"Missing fields: {missing}")

    # ── Extract + validate feature values ─────────────────────────────────
    try:
        features = [float(body[f]) for f in FEATURE_NAMES]
    except (TypeError, ValueError) as e:
        return _error_response(400, f"All fields must be numbers. Error: {e}")

    # Basic range checks
    RANGES = {
        "N":           (0, 200),
        "P":           (0, 200),
        "K":           (0, 250),
        "pH":          (3.0, 10.0),
        "temperature": (5, 50),
        "rainfall":    (0, 5000),
        "humidity":    (0, 100),
    }
    for i, name in enumerate(FEATURE_NAMES):
        lo, hi = RANGES[name]
        if not (lo <= features[i] <= hi):
            return _error_response(400, f"{name} value {features[i]} is out of valid range [{lo}, {hi}].")

    # ── Run prediction ────────────────────────────────────────────────────
    try:
        result = _build_prediction(features)
    except Exception as e:
        return _error_response(500, f"Prediction failed: {e}")

    # ── Return success response ───────────────────────────────────────────
    response = JsonResponse(result)
    _add_cors_headers(response)
    return response


# ─────────────────────────────────────────────────────────────────────────────
# /health endpoint — quick sanity check
# ─────────────────────────────────────────────────────────────────────────────

def health(request):
    """GET /health — returns model status."""
    response = JsonResponse({
        "status":        "ok",
        "model_loaded":  model is not None,
        "encoder_loaded": encoder is not None,
        "crops":         list(encoder.classes_) if encoder else [],
    })
    _add_cors_headers(response)
    return response


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _error_response(status: int, message: str) -> JsonResponse:
    r = JsonResponse({"error": message}, status=status)
    _add_cors_headers(r)
    return r

def _add_cors_headers(response: JsonResponse) -> None:
    """
    Allow the frontend (running on any local port) to call this API.
    In production, replace '*' with your actual frontend domain.
    """
    response["Access-Control-Allow-Origin"]  = "*"
    response["Access-Control-Allow-Methods"] = "POST, GET, OPTIONS"
    response["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
