#!/bin/bash
# Quick command reference script for running the chatbot

# Activate virtual environment
source venv/bin/activate

echo "Chatbot Commands:"
echo "================="
echo ""
echo "1. Test setup:"
echo "   python3 test_setup.py"
echo ""
echo "2. Run chatbot (command line):"
echo "   python3 inference.py --model llama3.2"
echo ""
echo "3. Run web application:"
echo "   python3 app.py"
echo "   Then open http://localhost:5000"
echo ""
echo "4. Fine-tune model:"
echo "   python3 finetune.py --model llama3.2 --data training_data.json"
echo ""
echo "5. Test content generator:"
echo "   python3 -c \"from content_generator import ContentGenerator; g = ContentGenerator('llama3.2'); print(g.generate_story('a space adventure'))\""
echo ""

# Uncomment to run a specific command:
# python3 inference.py --model llama3.2

