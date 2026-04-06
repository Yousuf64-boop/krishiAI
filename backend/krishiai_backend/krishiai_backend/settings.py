"""
krishiai_backend/settings.py
============================
Django settings for KrishiAI backend.
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# ─── Security ────────────────────────────────────────────────────────────────
# IMPORTANT: Change this in production and keep it secret!
SECRET_KEY = "django-insecure-krishiai-change-this-in-production-xyz123"

# Set DEBUG = False in production
DEBUG = True

# In production, set to your actual domain: ["krishiai.yourdomain.com"]
ALLOWED_HOSTS = ["*"]

# ─── Installed Apps ───────────────────────────────────────────────────────────
INSTALLED_APPS = [
    "django.contrib.contenttypes",
    "django.contrib.staticfiles",                # ✅ IMPORTANT
    "predictor",
    "corsheaders",

]

# ─── Middleware ───────────────────────────────────────────────────────────────
MIDDLEWARE = [
    "corsheaders.middleware.CorsMiddleware",

    "django.middleware.security.SecurityMiddleware",
    "django.middleware.common.CommonMiddleware",
    # NOTE: CsrfViewMiddleware is intentionally excluded here because
    # we handle CORS manually in views.py for the API endpoints.
    # Add it back if you add web-form based views.
]
# ─── CORS SETTINGS (VERY IMPORTANT) ─────────
CORS_ALLOW_ALL_ORIGINS = True
# ─── URL Configuration ────────────────────────────────────────────────────────
ROOT_URLCONF = "krishiai_backend.urls"

# ─── Database ─────────────────────────────────────────────────────────────────
# The predictor app doesn't need a database — it uses pickle models.
# We include SQLite config here for future features (user auth, history, etc.)
DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": BASE_DIR / "db.sqlite3",
    }
}

# ─── Static Files ─────────────────────────────────────────────────────────────
STATIC_URL = "/static/"

# ─── Internationalisation ─────────────────────────────────────────────────────
LANGUAGE_CODE = "en-us"
TIME_ZONE = "Asia/Kolkata"
USE_I18N = True
USE_TZ = True

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

# ─── Logging ──────────────────────────────────────────────────────────────────
LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "handlers": {
        "console": {"class": "logging.StreamHandler"},
    },
    "root": {
        "handlers": ["console"],
        "level": "WARNING",
    },
    "loggers": {
        "predictor": {
            "handlers": ["console"],
            "level": "DEBUG",
            "propagate": False,
        },
    },
}
