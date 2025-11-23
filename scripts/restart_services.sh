#!/bin/bash
# Restart script for frontend and backend services

cd /Users/waiwai/Desktop/Interview
source venv/bin/activate

echo "🛑 Stopping existing services..."

# Kill existing processes
pkill -f "streamlit run" 2>/dev/null
pkill -f "python.*app.py" 2>/dev/null
pkill -f "flask" 2>/dev/null

# Kill processes on ports
lsof -ti:5000 2>/dev/null | xargs kill -9 2>/dev/null
lsof -ti:8501 2>/dev/null | xargs kill -9 2>/dev/null

sleep 2

echo "🚀 Starting services..."

# Start Streamlit (frontend + backend)
echo "Starting Streamlit frontend..."
streamlit run streamlit_app.py --server.port 8501 > streamlit.log 2>&1 &

sleep 3

# Check if services are running
if lsof -ti:8501 > /dev/null 2>&1; then
    echo "✅ Streamlit frontend running on http://localhost:8501"
else
    echo "❌ Failed to start Streamlit"
    exit 1
fi

echo ""
echo "📊 Services Status:"
echo "  Frontend (Streamlit): http://localhost:8501"
echo ""
echo "To view logs: tail -f streamlit.log"
echo "To stop: pkill -f streamlit"

