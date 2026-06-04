import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import os
import json
from datetime import datetime, timedelta
from sentence_transformers import SentenceTransformer
import faiss
from textblob import TextBlob
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
import re

# Download NLTK data
try:
    nltk.data.find('vader_lexicon')
except:
    nltk.download('vader_lexicon')
    nltk.download('punkt')

class AIPropertyAssistant:
    def __init__(self):
        self.price_model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.sbert_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.sentiment_analyzer = SentimentIntensityAnalyzer()
        self.feature_index = None
        self.property_embeddings = None
        self.properties_data = []
        self.models_dir = 'ai_models'
        
        # Create models directory
        os.makedirs(self.models_dir, exist_ok=True)
        
    def prepare_price_prediction_data(self, properties_df):
        """Prepare data for price prediction model"""
        features = []
        
        # Convert BHK to numeric
        properties_df['bhk_numeric'] = properties_df['bhk'].apply(
            lambda x: int(str(x).split()[0]) if pd.notna(x) and str(x).split()[0].isdigit() else 2
        )
        features.append('bhk_numeric')
        
        # Convert floor to numeric
        floor_map = {'Ground': 0, '1st': 1, '2nd': 2, '3rd': 3, '4th': 4, '5th': 5, '6th': 6, 
                    '7th': 7, '8th': 8, '9th': 9, '10th': 10, '11th+': 11}
        properties_df['floor_numeric'] = properties_df['floor'].map(floor_map).fillna(0)
        features.append('floor_numeric')
        
        # Numeric features
        numeric_features = ['bedrooms', 'bathrooms', 'area_size']
        for col in numeric_features:
            if col in properties_df.columns:
                properties_df[col] = pd.to_numeric(properties_df[col], errors='coerce').fillna(0)
                features.append(col)
        
        # Encode categorical variables
        categorical_features = ['property_type', 'city', 'state', 'sale_type']
        for col in categorical_features:
            if col in properties_df.columns:
                self.label_encoders[col] = LabelEncoder()
                properties_df[f'{col}_encoded'] = self.label_encoders[col].fit_transform(
                    properties_df[col].fillna('unknown').astype(str)
                )
                features.append(f'{col}_encoded')
        
        X = properties_df[features].fillna(0)
        y = properties_df['price'] if 'price' in properties_df.columns else None
        
        return X, y, features
    
    def train_price_prediction_model(self, properties):
        """Train Random Forest model for price prediction"""
        if len(properties) < 10:
            return None
        
        # Convert properties to dataframe
        data = []
        for p in properties:
            data.append({
                'bedrooms': p.bedrooms,
                'bathrooms': p.bathrooms,
                'area_size': p.area_size,
                'bhk': p.bhk,
                'property_type': p.property_type,
                'city': p.city,
                'state': p.state,
                'floor': p.floor,
                'sale_type': p.sale_type,
                'price': p.price
            })
        
        df = pd.DataFrame(data)
        
        X, y, features = self.prepare_price_prediction_data(df)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model
        self.price_model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        self.price_model.fit(X_scaled, y)
        
        # Save model
        joblib.dump(self.price_model, os.path.join(self.models_dir, 'price_model.pkl'))
        joblib.dump(self.scaler, os.path.join(self.models_dir, 'scaler.pkl'))
        joblib.dump(self.label_encoders, os.path.join(self.models_dir, 'label_encoders.pkl'))
        joblib.dump(features, os.path.join(self.models_dir, 'features.pkl'))
        
        return self.price_model
    
    def predict_price(self, property_features):
        """Predict property price based on features"""
        try:
            # Load model if not loaded
            if not self.price_model:
                model_path = os.path.join(self.models_dir, 'price_model.pkl')
                if os.path.exists(model_path):
                    self.price_model = joblib.load(model_path)
                    self.scaler = joblib.load(os.path.join(self.models_dir, 'scaler.pkl'))
                    self.label_encoders = joblib.load(os.path.join(self.models_dir, 'label_encoders.pkl'))
                    features = joblib.load(os.path.join(self.models_dir, 'features.pkl'))
                else:
                    return None
            
            # Prepare features
            df = pd.DataFrame([property_features])
            
            # Convert BHK
            bhk_str = property_features.get('bhk', '2 BHK')
            try:
                bhk_numeric = int(str(bhk_str).split()[0])
            except:
                bhk_numeric = 2
            df['bhk_numeric'] = bhk_numeric
            
            # Convert floor
            floor_map = {'Ground': 0, '1st': 1, '2nd': 2, '3rd': 3, '4th': 4, '5th': 5, '6th': 6, 
                        '7th': 7, '8th': 8, '9th': 9, '10th': 10, '11th+': 11}
            df['floor_numeric'] = floor_map.get(property_features.get('floor', 'Ground'), 0)
            
            # Encode categorical
            for col in ['property_type', 'city', 'state', 'sale_type']:
                if col in property_features and col in self.label_encoders:
                    try:
                        encoded = self.label_encoders[col].transform([str(property_features[col])])[0]
                        df[f'{col}_encoded'] = encoded
                    except:
                        df[f'{col}_encoded'] = 0
                else:
                    df[f'{col}_encoded'] = 0
            
            # Select features
            feature_cols = ['bedrooms', 'bathrooms', 'area_size', 'bhk_numeric', 'floor_numeric',
                          'property_type_encoded', 'city_encoded', 'state_encoded', 'sale_type_encoded']
            
            X = df[feature_cols].fillna(0)
            X_scaled = self.scaler.transform(X)
            
            prediction = self.price_model.predict(X_scaled)[0]
            
            return {
                'predicted_price': float(prediction),
                'min_price': float(prediction * 0.9),
                'max_price': float(prediction * 1.1),
                'confidence': 0.85
            }
        except Exception as e:
            print(f"Error predicting price: {e}")
            return None
    
    def build_recommendation_system(self, properties):
        """Build FAISS index for property recommendations"""
        self.properties_data = []
        property_texts = []
        
        for p in properties:
            # Create rich text representation
            text = f"{p.title} {p.description} {p.property_type} {p.bhk} {p.city} {p.location} "
            text += f"{p.features or ''} {p.bedrooms} bedrooms {p.bathrooms} bathrooms {p.area_size} sqft"
            property_texts.append(text)
            
            self.properties_data.append({
                'id': p.id,
                'title': p.title,
                'price': float(p.price),
                'location': p.location,
                'city': p.city,
                'property_type': p.property_type,
                'bedrooms': p.bedrooms,
                'bathrooms': p.bathrooms,
                'area_size': float(p.area_size),
                'main_image': p.main_image,
                'sale_type': p.sale_type
            })
        
        if not property_texts:
            return None
        
        # Create embeddings
        self.property_embeddings = self.sbert_model.encode(property_texts, show_progress_bar=False)
        
        # Build FAISS index
        dimension = self.property_embeddings.shape[1]
        self.feature_index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
        self.feature_index.add(self.property_embeddings.astype('float32'))
        
        # Save index
        faiss.write_index(self.feature_index, os.path.join(self.models_dir, 'property_index.faiss'))
        with open(os.path.join(self.models_dir, 'properties_data.json'), 'w') as f:
            json.dump(self.properties_data, f)
        
        return self.feature_index
    
    def find_similar_properties(self, property_id, n_recommendations=5):
        """Find similar properties using embedding similarity"""
        try:
            # Load index if not loaded
            if self.feature_index is None:
                index_path = os.path.join(self.models_dir, 'property_index.faiss')
                data_path = os.path.join(self.models_dir, 'properties_data.json')
                
                if os.path.exists(index_path) and os.path.exists(data_path):
                    self.feature_index = faiss.read_index(index_path)
                    with open(data_path, 'r') as f:
                        self.properties_data = json.load(f)
                    self.property_embeddings = None  # Not needed for search
                else:
                    return []
            
            # Find property index
            property_indices = [i for i, p in enumerate(self.properties_data) if p['id'] == property_id]
            if not property_indices:
                return []
            
            idx = property_indices[0]
            
            # Get similar properties
            if self.property_embeddings is not None:
                query_embedding = self.property_embeddings[idx].reshape(1, -1)
            else:
                # Need to recreate embeddings for the query property
                return []
            
            # Search
            scores, indices = self.feature_index.search(query_embedding.astype('float32'), n_recommendations + 1)
            
            # Return similar properties (excluding itself)
            similar_properties = []
            for i, score in zip(indices[0][1:], scores[0][1:]):
                if i < len(self.properties_data):
                    prop = self.properties_data[i].copy()
                    prop['similarity_score'] = float(score)
                    similar_properties.append(prop)
            
            return similar_properties
        except Exception as e:
            print(f"Error finding similar properties: {e}")
            return []
    
    def recommend_by_preferences(self, preferences, n_recommendations=6):
        """Recommend properties based on user preferences"""
        try:
            # Load index if not loaded
            if self.feature_index is None:
                index_path = os.path.join(self.models_dir, 'property_index.faiss')
                data_path = os.path.join(self.models_dir, 'properties_data.json')
                
                if os.path.exists(index_path) and os.path.exists(data_path):
                    self.feature_index = faiss.read_index(index_path)
                    with open(data_path, 'r') as f:
                        self.properties_data = json.load(f)
                else:
                    return []
            
            # Create preference text
            pref_text = f"{preferences.get('query', '')} "
            pref_text += f"{preferences.get('property_type', '')} "
            pref_text += f"{preferences.get('city', '')} "
            pref_text += f"{preferences.get('bhk', '')} "
            pref_text += f"{preferences.get('min_price', '')} to {preferences.get('max_price', '')}"
            
            # Create embedding
            query_embedding = self.sbert_model.encode([pref_text])
            
            # Search
            scores, indices = self.feature_index.search(query_embedding.astype('float32'), n_recommendations)
            
            # Return recommendations
            recommendations = []
            for i, score in zip(indices[0], scores[0]):
                if i < len(self.properties_data):
                    prop = self.properties_data[i].copy()
                    prop['relevance_score'] = float(score)
                    recommendations.append(prop)
            
            return recommendations
        except Exception as e:
            print(f"Error recommending by preferences: {e}")
            return []

class PropertyChatbot:
    def __init__(self):
        self.sentiment_analyzer = SentimentIntensityAnalyzer()
        self.conversation_history = []
        self.user_preferences = {}
        
        # Intent patterns
        self.intent_patterns = {
            'greeting': r'\b(hi|hello|hey|greetings|good morning|good afternoon|good evening)\b',
            'search': r'\b(find|search|looking for|want|need|show|list)\b.*\b(property|house|apartment|home|villa)\b',
            'price': r'\b(price|cost|budget|afford|cheap|expensive|worth)\b',
            'recommend': r'\b(recommend|suggest|advise|help me find|best)\b',
            'compare': r'\b(compare|vs|versus|difference between)\b',
            'area': r'\b(sqft|square feet|area|size|dimension)\b',
            'location': r'\b(location|area|neighborhood|locality|city|state)\b',
            'amenities': r'\b(amenities|facilities|features|gym|pool|parking|security)\b',
            'contact': r'\b(contact|reach|call|email|agent|broker)\b',
            'faq': r'\b(how|what|when|where|why|can you|help|question)\b',
            'farewell': r'\b(bye|goodbye|thanks|thank you|see you)\b'
        }
        
    def process_message(self, message, user_id=None):
        """Process user message and generate response"""
        message_lower = message.lower().strip()
        
        # Analyze sentiment
        sentiment = self.sentiment_analyzer.polarity_scores(message)
        
        # Detect intent
        intent = self.detect_intent(message_lower)
        
        # Extract entities
        entities = self.extract_entities(message)
        
        # Generate response
        response = self.generate_response(intent, entities, sentiment, message)
        
        # Store conversation
        self.conversation_history.append({
            'user_message': message,
            'bot_response': response,
            'intent': intent,
            'sentiment': sentiment,
            'timestamp': datetime.now().isoformat()
        })
        
        return {
            'response': response,
            'intent': intent,
            'entities': entities,
            'sentiment': sentiment,
            'suggestions': self.get_suggestions(intent, entities)
        }
    
    def detect_intent(self, message):
        """Detect user intent using regex patterns"""
        for intent, pattern in self.intent_patterns.items():
            if re.search(pattern, message, re.IGNORECASE):
                return intent
        return 'general'
    
    def extract_entities(self, message):
        """Extract relevant entities from message"""
        entities = {
            'property_types': [],
            'locations': [],
            'price_range': {'min': None, 'max': None},
            'bedrooms': None,
            'bathrooms': None,
            'amenities': []
        }
        
        # Extract property types
        property_keywords = ['apartment', 'house', 'villa', 'office', 'flat', 'building', 'commercial', 'land']
        for keyword in property_keywords:
            if keyword in message.lower():
                entities['property_types'].append(keyword)
        
        # Extract numbers (bedrooms, bathrooms, price)
        numbers = re.findall(r'\b(\d+)\b', message)
        for num in numbers:
            num_int = int(num)
            if 'bedroom' in message.lower() or 'bhk' in message.lower():
                entities['bedrooms'] = num_int
            elif 'bath' in message.lower():
                entities['bathrooms'] = num_int
            
            # Price extraction
            if 'under' in message.lower() or 'below' in message.lower():
                entities['price_range']['max'] = num_int * 1000  # Assuming in thousands
            elif 'above' in message.lower() or 'over' in message.lower():
                entities['price_range']['min'] = num_int * 1000
        
        # Extract locations (simple - look for common city names)
        common_cities = ['new york', 'los angeles', 'chicago', 'houston', 'phoenix', 'philadelphia', 
                        'san antonio', 'san diego', 'dallas', 'san jose', 'austin', 'jacksonville',
                        'fort worth', 'columbus', 'charlotte', 'san francisco', 'indianapolis', 'seattle',
                        'denver', 'washington', 'boston', 'el paso', 'nashville', 'detroit']
        
        for city in common_cities:
            if city in message.lower():
                entities['locations'].append(city)
        
        return entities
    
    def generate_response(self, intent, entities, sentiment, original_message):
        """Generate appropriate response based on intent"""
        
        # Adjust tone based on sentiment
        if sentiment['compound'] < -0.3:
            tone = "I understand your concern. "
        elif sentiment['compound'] > 0.3:
            tone = "I'm glad you're interested! "
        else:
            tone = ""
        
        # Response templates
        responses = {
            'greeting': [
                "Hello! How can I help you find your dream property today?",
                "Hi there! Ready to find your perfect home?",
                "Welcome to LuxeEstates! What kind of property are you looking for?"
            ],
            'search': self.generate_search_response(entities),
            'price': self.generate_price_response(entities, original_message),
            'recommend': self.generate_recommendation_response(entities),
            'compare': "I can help you compare properties. Please specify which properties you'd like to compare.",
            'area': "The area of a property is typically measured in square feet. Larger areas usually mean more spacious homes.",
            'location': "Location is key in real estate. Consider factors like proximity to schools, hospitals, and transportation.",
            'amenities': "Common amenities include swimming pools, gyms, parking, security systems, and clubhouses.",
            'contact': "You can contact our agents through the contact form or by calling our 24/7 helpline.",
            'faq': "I'd be happy to answer your questions. What would you like to know about?",
            'farewell': "Thank you for chatting with me! Feel free to come back if you have more questions.",
            'general': "That's interesting. Could you tell me more about what you're looking for in a property?"
        }
        
        # Select random response for greeting
        if intent == 'greeting':
            import random
            response = random.choice(responses['greeting'])
        else:
            response = responses.get(intent, responses['general'])
        
        return tone + response
    
    def generate_search_response(self, entities):
        """Generate search-specific response"""
        response = "I'll help you search for "
        
        if entities['property_types']:
            response += f"{', '.join(entities['property_types'])}"
        else:
            response += "properties"
        
        if entities['locations']:
            response += f" in {', '.join(entities['locations'])}"
        
        if entities['price_range']['min'] or entities['price_range']['max']:
            response += " within your budget"
        
        if entities['bedrooms']:
            response += f" with {entities['bedrooms']} bedrooms"
        
        response += ". Let me show you some options!"
        
        return response
    
    def generate_price_response(self, entities, message):
        """Generate price-specific response"""
        if 'under' in message or 'below' in message:
            return "I'll show you properties within your budget. What's your maximum budget?"
        elif 'above' in message or 'over' in message:
            return "Looking for premium properties? I can show you luxury options."
        else:
            return "Property prices vary based on location, size, and amenities. What's your budget range?"
    
    def generate_recommendation_response(self, entities):
        """Generate recommendation response"""
        response = "Based on your preferences, I recommend checking out"
        
        if entities['property_types']:
            response += f" {entities['property_types'][0]}s"
        else:
            response += " properties"
        
        if entities['locations']:
            response += f" in {entities['locations'][0]}"
        
        response += " that match your criteria."
        
        return response
    
    def get_suggestions(self, intent, entities):
        """Get suggested follow-up questions"""
        suggestions = {
            'greeting': [
                "Show me apartments",
                "What's your budget range?",
                "Tell me about popular locations"
            ],
            'search': [
                "Show me more details",
                "Compare similar properties",
                "Calculate EMI"
            ],
            'price': [
                "Show properties under $500k",
                "What about financing?",
                "Tell me about payment plans"
            ],
            'recommend': [
                "Show me the details",
                "Any similar options?",
                "Schedule a visit"
            ],
            'general': [
                "How do I buy a property?",
                "What documents are needed?",
                "Tell me about the process"
            ]
        }
        
        return suggestions.get(intent, suggestions['general'])

class MarketAnalyzer:
    def __init__(self):
        self.market_data = {}
        
    def analyze_market_trends(self, properties):
        """Analyze market trends from property data"""
        if len(properties) < 10:
            return None
        
        data = []
        for p in properties:
            data.append({
                'city': p.city,
                'price': float(p.price),
                'area_size': float(p.area_size),
                'property_type': p.property_type,
                'created_at': p.created_at,
                'bedrooms': p.bedrooms
            })
        
        df = pd.DataFrame(data)
        
        # Calculate price per sqft
        df['price_per_sqft'] = df['price'] / df['area_size']
        
        trends = {
            'avg_price_per_sqft': {},
            'avg_price_by_type': {},
            'avg_price_by_city': {},
            'total_listings': len(df),
            'market_health': {},
            'price_trends': {}
        }
        
        # Average price per sqft by city
        for city in df['city'].unique():
            city_data = df[df['city'] == city]
            trends['avg_price_per_sqft'][city] = float(city_data['price_per_sqft'].mean())
        
        # Average price by property type
        for prop_type in df['property_type'].unique():
            type_data = df[df['property_type'] == prop_type]
            trends['avg_price_by_type'][prop_type] = float(type_data['price'].mean())
        
        # Average price by city
        for city in df['city'].unique():
            city_data = df[df['city'] == city]
            trends['avg_price_by_city'][city] = float(city_data['price'].mean())
        
        # Calculate market health (simplified)
        for city in df['city'].unique():
            city_data = df[df['city'] == city]
            inventory_score = min(len(city_data) / 50, 1) * 50
            price_score = min(city_data['price'].mean() / 1000000, 1) * 50
            trends['market_health'][city] = {
                'score': inventory_score + price_score,
                'inventory': len(city_data),
                'avg_price': float(city_data['price'].mean())
            }
        
        return trends
    
    def predict_hot_zones(self, properties):
        """Predict upcoming hot real estate zones"""
        if len(properties) < 20:
            return []
        
        data = []
        for p in properties:
            data.append({
                'city': p.city,
                'price': float(p.price),
                'created_at': p.created_at
            })
        
        df = pd.DataFrame(data)
        df['month'] = pd.to_datetime(df['created_at']).dt.to_period('M')
        
        hot_zones = []
        for city in df['city'].unique():
            city_data = df[df['city'] == city].sort_values('created_at')
            
            if len(city_data) >= 5:
                # Calculate growth rate
                recent = city_data.tail(3)['price'].mean()
                older = city_data.head(3)['price'].mean()
                
                if older > 0:
                    growth_rate = ((recent - older) / older) * 100
                    
                    # Calculate demand (listings per month)
                    months = (city_data['created_at'].max() - city_data['created_at'].min()).days / 30
                    demand = len(city_data) / max(months, 1)
                    
                    hot_zones.append({
                        'city': city,
                        'growth_rate': round(growth_rate, 2),
                        'demand': round(demand, 2),
                        'avg_price': round(recent, 2),
                        'prediction': '🔥 Hot' if growth_rate > 15 else '📈 Rising' if growth_rate > 5 else '📊 Stable' if growth_rate > 0 else '📉 Cooling',
                        'confidence': min(100, len(city_data) * 5)
                    })
        
        # Sort by growth rate
        hot_zones.sort(key=lambda x: x['growth_rate'], reverse=True)
        
        return hot_zones[:10]

# Initialize AI components
ai_assistant = AIPropertyAssistant()
chatbot = PropertyChatbot()
market_analyzer = MarketAnalyzer()