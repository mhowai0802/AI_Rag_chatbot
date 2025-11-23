"""
Content Generation Module
Handles automated content generation and engaging narratives
"""

import random
import re
from typing import List, Dict, Optional
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords

# Try to import ollama, but make it optional
try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False


# Download required NLTK data (with error handling)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    try:
        nltk.download('punkt', quiet=True)
    except Exception:
        pass  # Will use basic tokenization if punkt not available

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    try:
        nltk.download('stopwords', quiet=True)
    except Exception:
        pass  # Will use basic stopwords set if not available


class ContentGenerator:
    """Class for generating engaging narratives and automated content"""
    
    def __init__(self, model_name="llama2"):
        self.model_name = model_name
        try:
            self.stop_words = set(stopwords.words('english'))
        except LookupError:
            # If stopwords not available, use a basic set
            self.stop_words = {'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'should', 'could', 'may', 'might', 'must', 'can'}
        
        # Story templates and patterns
        self.story_starters = [
            "Once upon a time",
            "In a world where",
            "Long ago, in a distant land",
            "There was once",
            "In the heart of",
            "Legend tells of"
        ]
        
        self.story_elements = {
            'characters': ['explorer', 'wizard', 'knight', 'scholar', 'artist', 'traveler', 'merchant', 'guardian'],
            'settings': ['ancient library', 'mystical forest', 'hidden valley', 'floating city', 'underground kingdom', 'crystal cave'],
            'themes': ['discovery', 'friendship', 'courage', 'wisdom', 'adventure', 'mystery', 'transformation']
        }
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract keywords from text using NLP"""
        try:
            tokens = word_tokenize(text.lower())
        except LookupError:
            # Fallback to simple tokenization
            tokens = text.lower().split()
        keywords = [token for token in tokens if token.isalnum() and token not in self.stop_words]
        return keywords[:10]  # Return top 10 keywords
    
    def _generate_with_llm(self, prompt: str, max_tokens: int = 500) -> str:
        """Generate content using LLM (Ollama)"""
        if not OLLAMA_AVAILABLE:
            return self._generate_template_based(prompt)
        
        try:
            # Try different Ollama API patterns
            if hasattr(ollama, 'Client'):
                client = ollama.Client()
                response = client.generate(
                    model=self.model_name,
                    prompt=prompt,
                    options={
                        'temperature': 0.8,
                        'num_predict': max_tokens,
                        'top_p': 0.9
                    }
                )
            elif hasattr(ollama, 'generate'):
                response = ollama.generate(
                    model=self.model_name,
                    prompt=prompt,
                    options={
                        'temperature': 0.8,
                        'num_predict': max_tokens,
                        'top_p': 0.9
                    }
                )
            else:
                # Try chat API
                response = ollama.chat(
                    model=self.model_name,
                    messages=[{'role': 'user', 'content': prompt}],
                    options={
                        'temperature': 0.8,
                        'num_predict': max_tokens,
                        'top_p': 0.9
                    }
                )
                return response.get('message', {}).get('content', '')
            
            return response.get('response', '')
        except Exception as e:
            print(f"LLM generation error: {e}")
            return self._generate_template_based(prompt)
    
    def _generate_template_based(self, prompt: str) -> str:
        """Fallback template-based generation"""
        keywords = self._extract_keywords(prompt)
        
        starter = random.choice(self.story_starters)
        character = random.choice(self.story_elements['characters'])
        setting = random.choice(self.story_elements['settings'])
        theme = random.choice(self.story_elements['themes'])
        
        story = f"{starter}, there was a {character} who discovered {setting}. "
        story += f"This {character} embarked on a journey of {theme}, "
        story += f"encountering challenges and wonders along the way. "
        
        if keywords:
            story += f"The tale weaves through themes of {', '.join(keywords[:3])}, "
        
        story += f"creating an engaging narrative that captivates the imagination."
        
        return story
    
    def generate_story(self, prompt: str, style: str = "narrative") -> str:
        """Generate an engaging story/narrative based on prompt"""
        
        # Enhanced prompt for story generation
        story_prompt = f"""Write an engaging and creative story based on the following request: "{prompt}"

Make the story:
- Engaging and captivating
- Rich in descriptive details
- With a clear narrative arc
- Appropriate for general audiences

Story:"""
        
        story = self._generate_with_llm(story_prompt)
        
        if not story or len(story) < 50:
            story = self._generate_template_based(prompt)
        
        return story.strip()
    
    def generate_content(self, prompt: str, content_type: str = "general") -> str:
        """Generate automated content based on prompt"""
        
        content_prompt = f"""Generate engaging and informative content based on the following request: "{prompt}"

Make the content:
- Well-structured and organized
- Informative and accurate
- Engaging to read
- Appropriate in tone

Content:"""
        
        content = self._generate_with_llm(content_prompt)
        
        if not content or len(content) < 50:
            # Fallback generation
            keywords = self._extract_keywords(prompt)
            content = f"Here is content about {prompt}. "
            content += f"This topic involves {', '.join(keywords[:5]) if keywords else 'various aspects'}. "
            content += f"Let me provide you with engaging information about this subject."
        
        return content.strip()
    
    def generate_article(self, topic: str, length: str = "medium") -> str:
        """Generate a structured article"""
        
        length_map = {
            "short": 300,
            "medium": 600,
            "long": 1000
        }
        
        max_tokens = length_map.get(length, 600)
        
        article_prompt = f"""Write a well-structured article about: "{topic}"

The article should:
- Have a clear introduction, body, and conclusion
- Be informative and engaging
- Use proper formatting
- Be approximately {length} length

Article:"""
        
        article = self._generate_with_llm(article_prompt, max_tokens=max_tokens)
        return article.strip()
    
    def generate_poem(self, theme: str, style: str = "free verse") -> str:
        """Generate a poem"""
        
        poem_prompt = f"""Write a {style} poem about: "{theme}"

The poem should:
- Be creative and expressive
- Use vivid imagery
- Be engaging and meaningful
- Follow {style} style

Poem:"""
        
        poem = self._generate_with_llm(poem_prompt, max_tokens=400)
        return poem.strip()
    
    def generate_dialogue(self, context: str, characters: Optional[List[str]] = None) -> str:
        """Generate dialogue between characters"""
        
        if characters is None:
            characters = ["Character A", "Character B"]
        
        dialogue_prompt = f"""Write engaging dialogue based on: "{context}"

Characters: {', '.join(characters)}

The dialogue should:
- Be natural and realistic
- Advance the narrative
- Show character personality
- Be engaging to read

Dialogue:"""
        
        dialogue = self._generate_with_llm(dialogue_prompt, max_tokens=400)
        return dialogue.strip()
    
    def enhance_text(self, text: str, enhancement_type: str = "general") -> str:
        """Enhance existing text to be more engaging"""
        
        enhancement_prompt = f"""Enhance the following text to make it more engaging and polished:

Original text: "{text}"

Enhancement type: {enhancement_type}

Make it:
- More engaging and vivid
- Better structured
- More polished
- Maintain the original meaning

Enhanced text:"""
        
        enhanced = self._generate_with_llm(enhancement_prompt, max_tokens=len(text) + 200)
        return enhanced.strip() if enhanced else text


if __name__ == "__main__":
    # Example usage
    generator = ContentGenerator()
    
    print("=== Story Generation ===")
    story = generator.generate_story("a magical library")
    print(story)
    print("\n")
    
    print("=== Content Generation ===")
    content = generator.generate_content("artificial intelligence")
    print(content)
    print("\n")
    
    print("=== Article Generation ===")
    article = generator.generate_article("The Future of Technology", "short")
    print(article)

