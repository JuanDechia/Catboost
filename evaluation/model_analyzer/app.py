from flask import Flask
from flask_sqlalchemy import SQLAlchemy
from config import DATABASE_URL, DATA_FILE_PATH, MODEL_DIR_PATH

db = SQLAlchemy()

def create_app():
    app = Flask(__name__, template_folder='frontend/templates')

    app.config['SQLALCHEMY_DATABASE_URI'] = DATABASE_URL
    app.config['DATA_FILE_PATH'] = DATA_FILE_PATH
    app.config['MODEL_DIR_PATH'] = MODEL_DIR_PATH

    db.init_app(app)  # Initialize SQLAlchemy with the Flask app

    from prog.frontend.routes import register_blueprints
    register_blueprints(app, db)  # Pass both app and db instances

    with app.app_context():
        db.create_all()

    return app

if __name__ == '__main__':
    app = create_app()
    app.run(debug=True)