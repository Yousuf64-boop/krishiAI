"""
predictor/urls.py
=================
URL routing for the predictor app.

Routes:
    POST /predict  → crop recommendation
    GET  /health   → model status check
"""

from django.urls import path
from . import views

urlpatterns = [
    path("predict", views.predict, name="predict"),   # POST /predict
    path("health",  views.health,  name="health"),    # GET  /health
]
