from flask import Blueprint, render_template
from prog.backend.models import Performance, Plot, Threshold

main = Blueprint('main', __name__, template_folder='templates')
db = None  # Initialize db as None

@main.route('/')
def index():
    return render_template('index.html')

@main.route('/models')
def model_list():
    global db  # Access the global db instance
    performances = db.session.query(Performance).all()
    return render_template('model_list.html', performances=performances)

@main.route('/models/<int:model_id>')
def model_details(model_id):
    global db  # Access the global db instance
    performance = db.session.query(Performance).get_or_404(model_id)
    thresholds = db.session.query(Threshold).filter_by(performance_id=performance.id).all()
    return render_template('model_details.html', performance=performance, thresholds=thresholds)

def register_blueprints(app, db_instance):
    global db  # Access the global db instance
    db = db_instance  # Assign the passed db instance to the global db variable
    app.register_blueprint(main)