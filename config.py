"""
Configuration for Mistral Document AI OCR on Azure.
"""
import os

# ── Azure-hosted Mistral OCR endpoint ──────────────────────────────────────────
MISTRAL_OCR_ENDPOINT = os.getenv("MISTRAL_OCR_ENDPOINT", "")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "")

# The Azure AI model inference base URL (without the trailing /ocr)
MISTRAL_SERVER_URL = MISTRAL_OCR_ENDPOINT.rsplit("/ocr", 1)[0]

# Model name used for the Mistral SDK call
MISTRAL_OCR_MODEL = os.getenv("MISTRAL_OCR_MODEL", "mistral-document-ai-2505")

# ── Mistral chat model (used for verification / structured extraction) ─────────
# If you have a chat/completion deployment on the same resource, set it here.
MISTRAL_CHAT_MODEL = os.getenv("MISTRAL_CHAT_MODEL", "mistral-large-latest")

# ── Application settings ──────────────────────────────────────────────────────
UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

# Maximum pages to process (0 = all)
MAX_PAGES = int(os.getenv("MAX_PAGES", "0"))
