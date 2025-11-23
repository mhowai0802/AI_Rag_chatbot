#!/bin/bash

# Setup script for AI Chatbot project

echo "🚀 Setting up AI Chatbot Project..."
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed. Please install Python 3.8+ first."
    exit 1
fi

echo "✅ Python found: $(python3 --version)"

# Check if Ollama is installed
if ! command -v ollama &> /dev/null; then
    echo "⚠️  Ollama is not installed."
    echo "   Please install Ollama from https://ollama.com"
    echo "   Or run: brew install ollama (macOS) or curl -fsSL https://ollama.com/install.sh | sh (Linux)"
    read -p "   Continue anyway? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
else
    echo "✅ Ollama found: $(ollama --version)"
fi

# Create virtual environment
echo ""
echo "📦 Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "🔌 Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "⬆️  Upgrading pip..."
pip install --upgrade pip

# Install requirements
echo "📥 Installing Python dependencies..."
pip install -r requirements.txt

# Download NLTK data
echo "📚 Downloading NLTK data..."
python3 -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('stopwords', quiet=True)"

# Check if Ollama is running and pull model
if command -v ollama &> /dev/null; then
    echo ""
    echo "🤖 Checking Ollama models..."
    if ollama list | grep -q "llama2"; then
        echo "✅ llama2 model found"
    else
        echo "📥 Pulling llama2 model (this may take a while)..."
        ollama pull llama2
    fi
fi

echo ""
echo "✨ Setup complete!"
echo ""
echo "To get started:"
echo "1. Activate virtual environment: source venv/bin/activate"
echo "2. Run fine-tuning: python finetune.py"
echo "3. Run chatbot: python inference.py"
echo "4. Run web app: python app.py"
echo ""

