from flask import Flask, render_template, redirect, url_for, request, jsonify
from flask_login import LoginManager, login_user, login_required, logout_user, current_user
from database import db, User, ChatHistory, Appointment  # Added Appointment here
from ai_engine import MedicalChatbot
import os

app = Flask(__name__)
app.config['SECRET_KEY'] = 'secretkey123'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///health_app.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Initialize DB with the app
db.init_app(app)

# Initialize Login Manager
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# Initialize AI Bot
bot = MedicalChatbot()

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# --- Page Routes ---

@app.route('/')
def home():
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        user = User.query.filter_by(username=username).first()
        if user and user.check_password(password):
            login_user(user)
            return redirect(url_for('chat'))
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        # Check if user exists
        if User.query.filter_by(username=username).first():
            return "User already exists"
        
        # Create new user
        new_user = User(username=username)
        new_user.set_password(password)
        db.session.add(new_user)
        db.session.commit()
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/chat')
@login_required
def chat():
    return render_template('chat.html', username=current_user.username)

@app.route('/appointments')
@login_required
def appointments():
    return render_template('appointments.html', username=current_user.username)

# --- Appointment API Routes ---

@app.route('/api/appointments', methods=['GET'])
@login_required
def get_appointments():
    # Fetch user's appointments
    appts = Appointment.query.filter_by(user_id=current_user.id).all()
    data = []
    for a in appts:
        data.append({
            'id': a.id,
            'date': a.date,
            'time': a.time,
            'reason': a.reason,
            'doctor': a.doctor
        })
    return jsonify(data)

@app.route('/api/appointments', methods=['POST'])
@login_required
def book_appointment():
    data = request.json
    new_appt = Appointment(
        user_id=current_user.id,
        date=data['date'],
        time=data['time'],
        reason=data['reason'],
        doctor=data['doctor']
    )
    db.session.add(new_appt)
    db.session.commit()
    
    # NOTE: To implement actual Email sending, you would integrate Flask-Mail here.
    # For now, we simulate success.
    print(f"Confirmation email logic would run here for {current_user.username}")
    
    return jsonify({'success': True, 'message': 'Appointment Booked Successfully!'})

@app.route('/api/appointments/<int:id>', methods=['DELETE'])
@login_required
def delete_appointment(id):
    appt = Appointment.query.get(id)
    # Ensure the appointment exists and belongs to the current user
    if appt and appt.user_id == current_user.id:
        db.session.delete(appt)
        db.session.commit()
        return jsonify({'success': True})
    return jsonify({'success': False, 'error': 'Unauthorized'}), 403

# --- Chat API Routes ---

@app.route('/api/message', methods=['POST'])
@login_required
def api_message():
    data = request.json
    user_msg = data.get('message')
    
    # 1. Get AI Response
    ai_response = bot.predict(user_msg)
    
    # 2. Save to SQL Database
    chat_log = ChatHistory(user_id=current_user.id, message=user_msg, response=ai_response)
    db.session.add(chat_log)
    db.session.commit()
    
    return jsonify({'response': ai_response})

@app.route('/api/history', methods=['GET'])
@login_required
def get_history():
    # Fetch chats for current user
    user_chats = ChatHistory.query.filter_by(user_id=current_user.id).all()
    
    history_data = []
    for chat in user_chats:
        history_data.append({
            'user_message': chat.message,
            'ai_response': chat.response
        })
    
    return jsonify(history_data)

@app.route('/api/history', methods=['DELETE'])
@login_required
def delete_history():
    try:
        # Deletes all chat records for the current user
        ChatHistory.query.filter_by(user_id=current_user.id).delete()
        db.session.commit()
        return jsonify({'success': True})
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

if __name__ == '__main__':
    # Ensure database tables exist
    with app.app_context():
        db.create_all() 
    app.run(debug=True)