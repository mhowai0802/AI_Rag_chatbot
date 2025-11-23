"""
Flask web application for the chatbot
Provides a web interface for interacting with the chatbot
"""

from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from inference import Chatbot
from content_generator import ContentGenerator
import os

app = Flask(__name__)
CORS(app)

# Initialize chatbot with RAG enabled
chatbot = Chatbot(model_name="llama3.2", use_ollama=True, use_rag=True)
content_generator = ContentGenerator(model_name="llama3.2")

@app.route('/')
def index():
    """Render the main chat interface"""
    return render_template('index.html')

@app.route('/tech-flow')
def tech_flow():
    """Render the technical flow page"""
    return render_template('tech_flow.html')

@app.route('/api/chat', methods=['POST'])
def chat():
    """Handle chat requests"""
    try:
        data = request.json
        user_message = data.get('message', '').strip()
        
        if not user_message:
            return jsonify({'error': 'Message cannot be empty'}), 400
        
        # Get response from chatbot
        response = chatbot.chat(user_message)
        
        return jsonify({
            'response': response,
            'status': 'success'
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/generate', methods=['POST'])
def generate_content():
    """Handle content generation requests"""
    try:
        data = request.json
        prompt = data.get('prompt', '').strip()
        content_type = data.get('type', 'general')
        
        if not prompt:
            return jsonify({'error': 'Prompt cannot be empty'}), 400
        
        if content_type == 'story':
            content = content_generator.generate_story(prompt)
        elif content_type == 'article':
            length = data.get('length', 'medium')
            content = content_generator.generate_article(prompt, length)
        elif content_type == 'poem':
            style = data.get('style', 'free verse')
            content = content_generator.generate_poem(prompt, style)
        else:
            content = content_generator.generate_content(prompt)
        
        return jsonify({
            'content': content,
            'status': 'success'
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/reset', methods=['POST'])
def reset_conversation():
    """Reset conversation history"""
    try:
        chatbot.reset_conversation()
        return jsonify({'status': 'success', 'message': 'Conversation reset'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/history', methods=['GET'])
def get_history():
    """Get conversation history"""
    try:
        history = chatbot.get_conversation_history()
        return jsonify({
            'history': history,
            'status': 'success'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/rag/add', methods=['POST'])
def add_to_knowledge_base():
    """Add document to RAG knowledge base"""
    try:
        data = request.json
        text = data.get('text', '').strip()
        metadata = data.get('metadata', {})
        
        if not text:
            return jsonify({'error': 'Text cannot be empty'}), 400
        
        if chatbot.rag_system:
            chatbot.rag_system.add_document(text, metadata)
            return jsonify({
                'status': 'success',
                'message': 'Document added to knowledge base',
                'total_documents': len(chatbot.rag_system.documents)
            })
        else:
            return jsonify({'error': 'RAG system not available'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/rag/status', methods=['GET'])
def rag_status():
    """Get RAG system status"""
    try:
        if chatbot.rag_system:
            return jsonify({
                'status': 'success',
                'rag_enabled': True,
                'total_documents': len(chatbot.rag_system.documents),
                'embedding_model': chatbot.rag_system.embedding_model
            })
        else:
            return jsonify({
                'status': 'success',
                'rag_enabled': False
            })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    os.makedirs('templates', exist_ok=True)
    
    print("Starting Flask application...")
    print("Access the chatbot at http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)

