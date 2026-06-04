from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
import os
from werkzeug.utils import secure_filename
import math
import json

try:
    from ai_models import ai_assistant, chatbot, market_analyzer
    AI_IMPORT_ERROR = None
except ModuleNotFoundError as e:
    ai_assistant = None
    chatbot = None
    market_analyzer = None
    AI_IMPORT_ERROR = e

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here-change-in-production'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///realestate.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

db = SQLAlchemy(app)

# Create upload folders
os.makedirs(os.path.join(app.config['UPLOAD_FOLDER'], 'properties'), exist_ok=True)
os.makedirs(os.path.join(app.config['UPLOAD_FOLDER'], 'users'), exist_ok=True)
os.makedirs(os.path.join(app.config['UPLOAD_FOLDER'], 'temp'), exist_ok=True)

# Database Models
class User(db.Model):
    __tablename__ = 'users'
    
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    phone = db.Column(db.String(20))
    password = db.Column(db.String(200), nullable=False)
    user_type = db.Column(db.String(20), default='user')
    profile_image = db.Column(db.String(200), default='default.jpg')
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    properties = db.relationship('Property', backref='owner', lazy=True)

class Property(db.Model):
    __tablename__ = 'properties'
    
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(200), nullable=False)
    description = db.Column(db.Text)
    property_type = db.Column(db.String(50))
    bhk = db.Column(db.String(20))
    sale_type = db.Column(db.String(20))
    bedrooms = db.Column(db.Integer)
    bathrooms = db.Column(db.Integer)
    balconies = db.Column(db.Integer)
    kitchens = db.Column(db.Integer)
    halls = db.Column(db.Integer)
    floor = db.Column(db.String(50))
    total_floors = db.Column(db.String(50))
    area_size = db.Column(db.Float)
    price = db.Column(db.Float)
    location = db.Column(db.String(200))
    city = db.Column(db.String(100))
    state = db.Column(db.String(100))
    features = db.Column(db.Text)
    main_image = db.Column(db.String(200))
    image1 = db.Column(db.String(200))
    image2 = db.Column(db.String(200))
    image3 = db.Column(db.String(200))
    image4 = db.Column(db.String(200))
    floor_plan = db.Column(db.String(200))
    basement_plan = db.Column(db.String(200))
    ground_plan = db.Column(db.String(200))
    status = db.Column(db.String(20), default='available')
    is_featured = db.Column(db.Boolean, default=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class Contact(db.Model):
    __tablename__ = 'contacts'
    
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(100), nullable=False)
    phone = db.Column(db.String(20))
    subject = db.Column(db.String(200))
    message = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

# Helper Functions
def allowed_file(filename):
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def save_file(file, folder):
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        name, ext = os.path.splitext(filename)
        filename = f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{ext}"
        file.save(os.path.join(app.config['UPLOAD_FOLDER'], folder, filename))
        return filename
    return None

def login_required(f):
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please login to access this page', 'danger')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    decorated_function.__name__ = f.__name__
    return decorated_function

def ai_required():
    if AI_IMPORT_ERROR:
        return jsonify({
            'success': False,
            'error': f'AI features are unavailable because a package is missing: {AI_IMPORT_ERROR.name}'
        }), 503
    return None

# Routes
@app.route('/')
def index():
    featured_properties = Property.query.filter_by(is_featured=True, status='available')\
        .order_by(Property.created_at.desc()).limit(6).all()
    recent_properties = Property.query.filter_by(status='available')\
        .order_by(Property.created_at.desc()).limit(9).all()
    return render_template('index.html', 
                         featured_properties=featured_properties,
                         recent_properties=recent_properties)

@app.route('/properties')
def properties():
    page = request.args.get('page', 1, type=int)
    per_page = 9
    
    property_type = request.args.get('type', '')
    sale_type = request.args.get('sale_type', '')
    city = request.args.get('city', '')
    
    query = Property.query.filter_by(status='available')
    
    if property_type:
        query = query.filter_by(property_type=property_type)
    if sale_type:
        query = query.filter_by(sale_type=sale_type)
    if city:
        query = query.filter(Property.city.ilike(f'%{city}%'))
    
    pagination = query.order_by(Property.created_at.desc()).paginate(
        page=page, per_page=per_page, error_out=False
    )
    properties = pagination.items
    
    return render_template('properties.html', 
                         properties=properties,
                         pagination=pagination)

@app.route('/property/<int:id>')
def property_detail(id):
    property = Property.query.get_or_404(id)
    similar_properties = Property.query.filter_by(property_type=property.property_type, 
                                                  status='available')\
        .filter(Property.id != id).limit(3).all()
    return render_template('property_detail.html', 
                         property=property, 
                         similar_properties=similar_properties)

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        
        user = User.query.filter_by(email=email).first()
        
        if user and user.password == password:
            session['user_id'] = user.id
            session['username'] = user.username
            session['user_type'] = user.user_type
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid email or password', 'danger')
    
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        phone = request.form.get('phone')
        password = request.form.get('password')
        user_type = request.form.get('user_type', 'user')
        
        if User.query.filter_by(email=email).first():
            flash('Email already registered', 'danger')
            return redirect(url_for('register'))
        
        profile_image = 'default.jpg'
        if 'profile_image' in request.files:
            file = request.files['profile_image']
            if file and file.filename:
                filename = save_file(file, 'users')
                if filename:
                    profile_image = filename
        
        user = User(
            username=username,
            email=email,
            phone=phone,
            password=password,
            user_type=user_type,
            profile_image=profile_image
        )
        
        db.session.add(user)
        db.session.commit()
        
        flash('Registration successful! Please login.', 'success')
        return redirect(url_for('login'))
    
    return render_template('register.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out', 'info')
    return redirect(url_for('index'))

@app.route('/dashboard')
@login_required
def dashboard():
    user = User.query.get(session['user_id'])
    properties = Property.query.filter_by(user_id=user.id).order_by(Property.created_at.desc()).all()
    return render_template('dashboard.html', user=user, properties=properties)

@app.route('/add_property', methods=['GET', 'POST'])
@login_required
def add_property():
    if request.method == 'POST':
        main_image = None
        if 'main_image' in request.files:
            file = request.files['main_image']
            if file and file.filename:
                main_image = save_file(file, 'properties')
        
        image1 = None
        if 'image1' in request.files:
            file = request.files['image1']
            if file and file.filename:
                image1 = save_file(file, 'properties')
        
        image2 = None
        if 'image2' in request.files:
            file = request.files['image2']
            if file and file.filename:
                image2 = save_file(file, 'properties')
        
        property = Property(
            title=request.form.get('title'),
            description=request.form.get('description'),
            property_type=request.form.get('property_type'),
            bhk=request.form.get('bhk'),
            sale_type=request.form.get('sale_type'),
            bedrooms=int(request.form.get('bedrooms', 0)),
            bathrooms=int(request.form.get('bathrooms', 0)),
            balconies=int(request.form.get('balconies', 0)),
            kitchens=int(request.form.get('kitchens', 0)),
            halls=int(request.form.get('halls', 0)),
            floor=request.form.get('floor'),
            total_floors=request.form.get('total_floors'),
            area_size=float(request.form.get('area_size', 0)),
            price=float(request.form.get('price', 0)),
            location=request.form.get('location'),
            city=request.form.get('city'),
            state=request.form.get('state'),
            features=request.form.get('features'),
            main_image=main_image,
            image1=image1,
            image2=image2,
            status=request.form.get('status', 'available'),
            is_featured=bool(request.form.get('is_featured')),
            user_id=session['user_id']
        )
        
        db.session.add(property)
        db.session.commit()
        
        flash('Property added successfully!', 'success')
        return redirect(url_for('my_properties'))
    
    return render_template('add_property.html')

@app.route('/my_properties')
@login_required
def my_properties():
    properties = Property.query.filter_by(user_id=session['user_id'])\
        .order_by(Property.created_at.desc()).all()
    return render_template('my_properties.html', properties=properties)

@app.route('/edit_property/<int:id>', methods=['GET', 'POST'])
@login_required
def edit_property(id):
    property = Property.query.get_or_404(id)
    
    if property.user_id != session['user_id']:
        flash('You do not have permission to edit this property', 'danger')
        return redirect(url_for('my_properties'))
    
    if request.method == 'POST':
        property.title = request.form.get('title')
        property.description = request.form.get('description')
        property.property_type = request.form.get('property_type')
        property.bhk = request.form.get('bhk')
        property.sale_type = request.form.get('sale_type')
        property.bedrooms = int(request.form.get('bedrooms', 0))
        property.bathrooms = int(request.form.get('bathrooms', 0))
        property.balconies = int(request.form.get('balconies', 0))
        property.kitchens = int(request.form.get('kitchens', 0))
        property.halls = int(request.form.get('halls', 0))
        property.floor = request.form.get('floor')
        property.total_floors = request.form.get('total_floors')
        property.area_size = float(request.form.get('area_size', 0))
        property.price = float(request.form.get('price', 0))
        property.location = request.form.get('location')
        property.city = request.form.get('city')
        property.state = request.form.get('state')
        property.features = request.form.get('features')
        property.status = request.form.get('status', 'available')
        property.is_featured = bool(request.form.get('is_featured'))
        
        if 'main_image' in request.files:
            file = request.files['main_image']
            if file and file.filename:
                filename = save_file(file, 'properties')
                if filename:
                    property.main_image = filename
        
        db.session.commit()
        flash('Property updated successfully!', 'success')
        return redirect(url_for('my_properties'))
    
    return render_template('edit_property.html', property=property)

@app.route('/delete_property/<int:id>')
@login_required
def delete_property(id):
    property = Property.query.get_or_404(id)
    
    if property.user_id != session['user_id']:
        flash('You do not have permission to delete this property', 'danger')
        return redirect(url_for('my_properties'))
    
    db.session.delete(property)
    db.session.commit()
    flash('Property deleted successfully!', 'success')
    return redirect(url_for('my_properties'))

@app.route('/contact', methods=['GET', 'POST'])
def contact():
    if request.method == 'POST':
        contact = Contact(
            name=request.form.get('name'),
            email=request.form.get('email'),
            phone=request.form.get('phone'),
            subject=request.form.get('subject'),
            message=request.form.get('message')
        )
        db.session.add(contact)
        db.session.commit()
        flash('Message sent successfully! We will get back to you soon.', 'success')
        return redirect(url_for('contact'))
    
    return render_template('contact.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/search')
def search():
    query = request.args.get('q', '')
    properties = Property.query.filter(
        (Property.title.contains(query)) | 
        (Property.city.contains(query)) | 
        (Property.location.contains(query)) |
        (Property.description.contains(query))
    ).filter_by(status='available').all()
    return render_template('search_results.html', properties=properties, query=query)

@app.route('/emi_calculator', methods=['GET', 'POST'])
def emi_calculator():
    result = None
    if request.method == 'POST':
        amount = float(request.form.get('amount', 0))
        rate = float(request.form.get('rate', 0))
        years = int(request.form.get('years', 1))
        
        months = years * 12
        monthly_rate = rate / (12 * 100)
        
        if monthly_rate > 0:
            emi = amount * monthly_rate * ((1 + monthly_rate) ** months) / (((1 + monthly_rate) ** months) - 1)
        else:
            emi = amount / months
        
        total_payment = emi * months
        total_interest = total_payment - amount
        
        result = {
            'amount': amount,
            'rate': rate,
            'years': years,
            'months': months,
            'emi': round(emi, 2),
            'total_payment': round(total_payment, 2),
            'total_interest': round(total_interest, 2)
        }
    
    return render_template('emi_calculator.html', result=result)
# AI Routes

@app.route('/api/ai/train', methods=['POST'])
@login_required
def train_ai_models():
    """Train AI models (admin only)"""
    ai_error = ai_required()
    if ai_error:
        return ai_error

    if session.get('user_type') != 'admin':
        return jsonify({'success': False, 'error': 'Admin access required'}), 403
    
    try:
        properties = Property.query.all()
        
        # Train price prediction model
        price_model = ai_assistant.train_price_prediction_model(properties)
        
        # Build recommendation system
        ai_assistant.build_recommendation_system(properties)
        
        return jsonify({
            'success': True,
            'message': 'AI models trained successfully',
            'properties_trained': len(properties)
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/ai/predict-price', methods=['POST'])
def predict_price():
    """Predict property price based on features"""
    ai_error = ai_required()
    if ai_error:
        return ai_error

    try:
        data = request.json
        
        # Get all properties for training if needed
        if not ai_assistant.price_model:
            properties = Property.query.all()
            ai_assistant.train_price_prediction_model(properties)
        
        prediction = ai_assistant.predict_price(data)
        
        if prediction:
            return jsonify({
                'success': True,
                'prediction': prediction
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Model not available. Please try again later.'
            }), 400
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/ai/similar/<int:property_id>')
def get_similar_properties(property_id):
    """Get AI-powered property recommendations"""
    ai_error = ai_required()
    if ai_error:
        return ai_error

    try:
        # Build recommendation system if not built
        if not ai_assistant.feature_index:
            properties = Property.query.all()
            ai_assistant.build_recommendation_system(properties)
        
        recommendations = ai_assistant.find_similar_properties(property_id, 4)
        
        return jsonify({
            'success': True,
            'recommendations': recommendations
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/ai/recommend', methods=['POST'])
def recommend_properties():
    """Get property recommendations based on preferences"""
    ai_error = ai_required()
    if ai_error:
        return ai_error

    try:
        preferences = request.json
        
        # Build recommendation system if not built
        if not ai_assistant.feature_index:
            properties = Property.query.all()
            ai_assistant.build_recommendation_system(properties)
        
        recommendations = ai_assistant.recommend_by_preferences(preferences, 8)
        
        return jsonify({
            'success': True,
            'recommendations': recommendations
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/ai/chat', methods=['POST'])
def chat_with_ai():
    """Chat with AI property assistant"""
    ai_error = ai_required()
    if ai_error:
        return ai_error

    try:
        data = request.json
        message = data.get('message', '')
        user_id = data.get('user_id', session.get('user_id'))
        
        # Process message
        response = chatbot.process_message(message, user_id)
        
        return jsonify({
            'success': True,
            'response': response
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/ai/market-trends')
def get_market_trends():
    """Get AI-analyzed market trends"""
    ai_error = ai_required()
    if ai_error:
        return ai_error

    try:
        properties = Property.query.all()
        trends = market_analyzer.analyze_market_trends(properties)
        hot_zones = market_analyzer.predict_hot_zones(properties)
        
        return jsonify({
            'success': True,
            'trends': trends,
            'hot_zones': hot_zones
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/ai-assistant')
def ai_assistant_page():
    """AI Assistant page with chatbot and recommendations"""
    return render_template('ai_assistant.html')

@app.route('/market-insights')
def market_insights():
    """Market insights page with AI analysis"""
    return render_template('market_insights.html')

@app.route('/api/ai/analyze-sentiment', methods=['POST'])
def analyze_sentiment():
    """Analyze sentiment of text"""
    ai_error = ai_required()
    if ai_error:
        return ai_error

    try:
        data = request.json
        text = data.get('text', '')
        
        sentiment = chatbot.sentiment_analyzer.polarity_scores(text)
        
        return jsonify({
            'success': True,
            'sentiment': sentiment
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500
# Create tables
with app.app_context():
    db.create_all()
    print("Database tables created!")
    
    # ============================================
    # STEP 7: INITIALIZE AI MODELS 
    # ============================================
    try:
        if AI_IMPORT_ERROR:
            raise AI_IMPORT_ERROR

        # Check if we have properties to train on
        properties = Property.query.all()
        print(f"Found {len(properties)} properties in database")
        
        if len(properties) >= 10:
            print("Training AI price prediction model...")
            ai_assistant.train_price_prediction_model(properties)
            
            print("Building AI recommendation system...")
            ai_assistant.build_recommendation_system(properties)
            
            print("AI models trained successfully!")
            
        else:
            print("Not enough properties to train AI models.")
            print(f"   Need at least 10 properties, currently have {len(properties)}")
            
            # Optional: Create sample data
            if len(properties) == 0:
                print("Creating sample properties for testing...")
                
                # Get the first user or create one
                user = User.query.first()
                if not user:
                    # Create a default user
                    user = User(
                        username="Admin",
                        email="admin@example.com",
                        phone="1234567890",
                        password="password123",
                        user_type="admin"
                    )
                    db.session.add(user)
                    db.session.commit()
                    print("Created default admin user")
                
                # Sample properties data
                sample_properties = [
                    {
                        'title': 'Luxury Apartment in NYC',
                        'description': 'Beautiful 3 BHK apartment with panoramic city views. Features modern amenities, gym, and swimming pool.',
                        'property_type': 'apartment',
                        'bhk': '3 BHK',
                        'sale_type': 'sale',
                        'bedrooms': 3,
                        'bathrooms': 2,
                        'balconies': 2,
                        'kitchens': 1,
                        'halls': 1,
                        'floor': '15th',
                        'total_floors': '20',
                        'area_size': 1500,
                        'price': 850000,
                        'location': 'Manhattan',
                        'city': 'New York',
                        'state': 'NY',
                        'features': 'Swimming Pool\nGym\nParking\nSecurity\nCentral AC',
                        'main_image': 'sample1.jpg',
                        'status': 'available',
                        'is_featured': True,
                        'user_id': user.id
                    },
                    {
                        'title': 'Modern Villa in Los Angeles',
                        'description': 'Spacious 4 BHK villa with garden and pool. Perfect for families.',
                        'property_type': 'villa',
                        'bhk': '4 BHK',
                        'sale_type': 'sale',
                        'bedrooms': 4,
                        'bathrooms': 3,
                        'balconies': 3,
                        'kitchens': 1,
                        'halls': 2,
                        'floor': 'Ground',
                        'total_floors': '2',
                        'area_size': 2500,
                        'price': 1200000,
                        'location': 'Beverly Hills',
                        'city': 'Los Angeles',
                        'state': 'CA',
                        'features': 'Private Pool\nGarden\nParking\nSecurity\nSmart Home',
                        'main_image': 'sample2.jpg',
                        'status': 'available',
                        'is_featured': True,
                        'user_id': user.id
                    },
                    {
                        'title': 'Downtown Chicago Office',
                        'description': 'Prime commercial office space in downtown Chicago.',
                        'property_type': 'office',
                        'bhk': 'Commercial',
                        'sale_type': 'rent',
                        'bedrooms': 0,
                        'bathrooms': 2,
                        'balconies': 0,
                        'kitchens': 1,
                        'halls': 3,
                        'floor': '10th',
                        'total_floors': '30',
                        'area_size': 2000,
                        'price': 8000,
                        'location': 'Downtown',
                        'city': 'Chicago',
                        'state': 'IL',
                        'features': 'Reception\nConference Rooms\nKitchen\nParking\n24/7 Access',
                        'main_image': 'sample3.jpg',
                        'status': 'available',
                        'is_featured': False,
                        'user_id': user.id
                    },
                    {
                        'title': 'Cozy 2BHK Apartment',
                        'description': 'Perfect for small families, close to schools and markets.',
                        'property_type': 'apartment',
                        'bhk': '2 BHK',
                        'sale_type': 'sale',
                        'bedrooms': 2,
                        'bathrooms': 1,
                        'balconies': 1,
                        'kitchens': 1,
                        'halls': 1,
                        'floor': '5th',
                        'total_floors': '10',
                        'area_size': 900,
                        'price': 350000,
                        'location': 'Downtown',
                        'city': 'Austin',
                        'state': 'TX',
                        'features': 'Parking\nSecurity\nNear School',
                        'main_image': 'sample4.jpg',
                        'status': 'available',
                        'is_featured': False,
                        'user_id': user.id
                    },
                    {
                        'title': 'Beachfront Villa',
                        'description': 'Luxury villa with direct beach access and ocean views.',
                        'property_type': 'villa',
                        'bhk': '5 BHK',
                        'sale_type': 'sale',
                        'bedrooms': 5,
                        'bathrooms': 4,
                        'balconies': 4,
                        'kitchens': 2,
                        'halls': 2,
                        'floor': 'Ground',
                        'total_floors': '3',
                        'area_size': 4000,
                        'price': 2500000,
                        'location': 'Beach Road',
                        'city': 'Miami',
                        'state': 'FL',
                        'features': 'Private Beach\nPool\nGym\nGarden\nJacuzzi',
                        'main_image': 'sample5.jpg',
                        'status': 'available',
                        'is_featured': True,
                        'user_id': user.id
                    }
                ]
                
                # Add sample properties
                added_count = 0
                for prop_data in sample_properties:
                    # Check if property already exists
                    existing = Property.query.filter_by(title=prop_data['title']).first()
                    if not existing:
                        prop = Property(**prop_data)
                        db.session.add(prop)
                        added_count += 1
                
                db.session.commit()
                print(f"Added {added_count} sample properties")
                
                # Retrain AI with sample data
                properties = Property.query.all()
                if len(properties) >= 10:
                    ai_assistant.train_price_prediction_model(properties)
                    ai_assistant.build_recommendation_system(properties)
                    print("AI models trained with sample data!")
    
    except Exception as e:
        print(f"Error initializing AI models: {e}")
        print("   AI features will be limited until fixed.")

if __name__ == '__main__':
    app.run(debug=True)

    
