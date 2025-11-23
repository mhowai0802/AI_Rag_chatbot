#!/bin/bash
# Script to start the FastAPI backend

source venv/bin/activate
cd backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000

