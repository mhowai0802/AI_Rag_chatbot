"""Configuration settings for the backend."""
import os
from pathlib import Path

# Model Configuration
MODEL_NAME = os.getenv("MODEL_NAME", "gpt2")
MODEL_PATH = os.getenv("MODEL_PATH", "models/finance_chatbot")  # Default to finance chatbot
MAX_LENGTH = int(os.getenv("MAX_LENGTH", 512))
TEMPERATURE = float(os.getenv("TEMPERATURE", 0.7))
TOP_P = float(os.getenv("TOP_P", 0.9))
TOP_K = int(os.getenv("TOP_K", 50))

# API Configuration
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", 8000))

# Device Configuration
DEVICE = os.getenv("DEVICE", "cpu")  # Use "cuda" if GPU available

# Paths
BASE_DIR = Path(__file__).parent.parent
MODELS_DIR = BASE_DIR / "models"
CHECKPOINTS_DIR = BASE_DIR / "checkpoints"

