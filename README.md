# Real Estate Management Using Flask

A Flask-based real estate management web application for listing, browsing, searching, and managing properties. The app includes user registration, login, property dashboards, contact forms, an EMI calculator, and optional AI-powered real estate features.

## Features

- User registration and login
- Add, edit, delete, and view property listings
- Browse and filter available properties
- Search properties by title, city, location, or description
- Property detail pages with agent information
- Contact form
- EMI calculator
- Dashboard for managing user properties
- Optional AI assistant, recommendations, price prediction, and market insights

## Tech Stack

- Python
- Flask
- Flask-SQLAlchemy
- SQLite
- HTML, CSS, Bootstrap
- Jinja2 templates

## Project Structure

```text
.
+-- app.py
+-- ai_models.py
+-- models.py
+-- requirements.txt
+-- templates/
+-- static/
+-- instance/
```

## Setup Instructions

1. Clone the repository:

```bash
git clone https://github.com/ajayvj10/real-estate-managment-using-flask.git
cd real-estate-managment-using-flask
```

2. Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the Flask app:

```bash
python app.py
```

5. Open the website:

```text
http://127.0.0.1:5000/
```

## Default Database

The app uses SQLite and creates the database tables automatically when `app.py` runs.

## AI Features Note

The main website works with the dependencies in `requirements.txt`. Some AI features require additional machine learning packages such as:

- scikit-learn
- sentence-transformers
- faiss
- nltk
- textblob
- joblib

If these packages are not installed, the normal website still runs and AI API routes return a clear unavailable message.

## Security Notes

This project is suitable for learning and academic use. Before using it in production:

- Move `SECRET_KEY` into an environment variable.
- Hash user passwords instead of storing plain text passwords.
- Add stronger validation for forms and uploaded files.
- Disable debug mode in production.

## Author

Ajay V J
