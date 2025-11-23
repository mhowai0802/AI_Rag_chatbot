"""
Core chatbot modules for inference and conversation management.

This package contains the main chatbot classes and inference engines.
"""

from .chatbot import Chatbot

# Try to import OptimizedChatbot if available
try:
    from .chatbot_optimized import OptimizedChatbot
    __all__ = ['Chatbot', 'OptimizedChatbot']
except ImportError:
    __all__ = ['Chatbot']

