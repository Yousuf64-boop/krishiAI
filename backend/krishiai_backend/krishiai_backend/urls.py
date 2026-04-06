"""
krishiai_backend/urls.py
========================
Root URL configuration — wires the predictor app to the root path.

All API endpoints are accessible at:
    http://localhost:8000/predict
    http://localhost:8000/health
"""

from django.urls import path, include

urlpatterns = [
    # Include all predictor routes at the root level
    # So the frontend calls: fetch("http://localhost:8000/predict")
    path("", include("predictor.urls")),
]
