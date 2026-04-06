# KrishiAI — Split Project

Frontend (HTML) + Backend (Django) + ML Model (sklearn pickle)

## Project Structure

```
krishiai/
│
├── frontend/
│   └── krishiai.html          ← open this in your browser
│
└── backend/
    ├── requirements.txt
    └── krishiai_backend/
        ├── manage.py
        ├── krishiai_backend/
        │   ├── settings.py
        │   ├── urls.py
        │   └── wsgi.py
        └── predictor/
            ├── views.py           ← /predict and /health endpoints
            ├── urls.py
            ├── apps.py
            ├── train_model.py     ← run once to generate pickle files
            ├── crop_model.pkl     ← generated after training
            └── label_encoder.pkl  ← generated after training
```

---

## How to Run

### Step 1 — Install Python dependencies

```bash
cd backend
pip install -r requirements.txt
```

### Step 2 — Train the ML model (ONCE only)

```bash
cd backend/krishiai_backend/predictor
python train_model.py
```

This creates `crop_model.pkl` and `label_encoder.pkl` in the same folder.

### Step 3 — Start Django server

```bash
cd backend/krishiai_backend
python manage.py runserver
```

Server runs at: **http://localhost:8000**

### Step 4 — Open the frontend

```bash
# Just open the HTML file in your browser:
open frontend/krishiai.html        # macOS
start frontend/krishiai.html       # Windows
xdg-open frontend/krishiai.html    # Linux
```

---

## API Endpoints

### POST /predict

Send soil + climate data, receive crop recommendation.

**Request:**
```json
{
  "N": 60,
  "P": 45,
  "K": 80,
  "pH": 6.5,
  "temperature": 28,
  "rainfall": 180,
  "humidity": 70
}
```

**Response:**
```json
{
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
```

### GET /health

Check if Django + model are running.

```json
{
  "status": "ok",
  "model_loaded": true,
  "crops": ["Banana", "Chickpea", "Coconut", "Cotton", ...]
}
```

---

## How the fetch() call works (frontend → backend)

In `frontend/krishiai.html`:

```javascript
const response = await fetch("http://localhost:8000/predict", {
  method:  "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    N: 60, P: 45, K: 80, pH: 6.5,
    temperature: 28, rainfall: 180, humidity: 70
  })
});

const data = await response.json();
// data.crop         → "Wheat"
// data.confidence   → 87.4
// data.alternatives → [{crop, confidence}, ...]
```

---

## How CORS is handled

Since the HTML file opens from `file://` (or a different port) and calls
`http://localhost:8000`, the browser enforces CORS rules.

In `predictor/views.py`, every response gets these headers:

```python
response["Access-Control-Allow-Origin"]  = "*"
response["Access-Control-Allow-Methods"] = "POST, GET, OPTIONS"
response["Access-Control-Allow-Headers"] = "Content-Type"
```

This is why the browser allows the fetch() to succeed.
In production, replace `"*"` with your actual frontend domain.

---

## Crops the model can predict

Banana, Chickpea, Coconut, Cotton, Groundnut, Jute, Lentil, Maize,
Rice, Soybean, Sugarcane, Wheat

To add more crops: add rows to `TRAINING_DATA` in `train_model.py`,
re-run it, and restart Django.

---

## Production checklist

- [ ] Replace `SECRET_KEY` in `settings.py`
- [ ] Set `DEBUG = False`
- [ ] Set `ALLOWED_HOSTS = ["yourdomain.com"]`
- [ ] Replace `"*"` CORS header with your actual frontend domain
- [ ] Use a real crop dataset (Kaggle Crop Recommendation dataset)
- [ ] Deploy Django on a server (Railway, Render, AWS EC2, etc.)
- [ ] Update `BACKEND` URL in `krishiai.html` to your deployed server URL
