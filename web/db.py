import sqlite3
import json
import os
from pathlib import Path
from werkzeug.security import generate_password_hash, check_password_hash

DB_PATH = Path(__file__).parent / 'sports_assistant.db'

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Create database tables if they do not exist."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Create users table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Create reports table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            analysis_type TEXT NOT NULL,
            sub_type TEXT NOT NULL,
            scores TEXT NOT NULL,
            total_score REAL,
            max_score REAL,
            feedback TEXT NOT NULL,
            trajectory_image TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
        )
    ''')
    
    conn.commit()
    conn.close()

def register_user(username, password):
    """Register a new user with hashed password."""
    username = username.strip()
    if not username or not password:
        return None
        
    password_hash = generate_password_hash(password)
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            'INSERT INTO users (username, password_hash) VALUES (?, ?)',
            (username, password_hash)
        )
        conn.commit()
        user_id = cursor.lastrowid
        return user_id
    except sqlite3.IntegrityError:
        # Username already exists
        return None
    finally:
        conn.close()

def check_user(username, password):
    """Verify credentials and return user details if valid."""
    username = username.strip()
    if not username or not password:
        return None
        
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM users WHERE username = ?', (username,))
    user = cursor.fetchone()
    conn.close()
    
    if user and check_password_hash(user['password_hash'], password):
        return {
            'id': user['id'],
            'username': user['username']
        }
    return None

def save_report(user_id, analysis_type, sub_type, scores, total_score, max_score, feedback, trajectory_image=None):
    """Save an analysis scorecard report in the database."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Serialize dicts/lists to JSON strings
    scores_str = json.dumps(scores)
    feedback_str = json.dumps(feedback)
    
    cursor.execute('''
        INSERT INTO reports (user_id, analysis_type, sub_type, scores, total_score, max_score, feedback, trajectory_image)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', (user_id, analysis_type, sub_type, scores_str, total_score, max_score, feedback_str, trajectory_image))
    
    conn.commit()
    report_id = cursor.lastrowid
    conn.close()
    return report_id

def get_user_reports(user_id):
    """Fetch all reports for a specific user, sorted newest first."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        SELECT id, analysis_type, sub_type, total_score, max_score, created_at, trajectory_image
        FROM reports
        WHERE user_id = ?
        ORDER BY created_at DESC
    ''', (user_id,))
    rows = cursor.fetchall()
    conn.close()
    
    reports = []
    for r in rows:
        reports.append({
            'id': r['id'],
            'analysis_type': r['analysis_type'],
            'sub_type': r['sub_type'],
            'total_score': r['total_score'],
            'max_score': r['max_score'],
            'created_at': r['created_at'],
            'trajectory_image': r['trajectory_image']
        })
    return reports

def get_report(report_id):
    """Get full details of a specific report."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM reports WHERE id = ?', (report_id,))
    r = cursor.fetchone()
    conn.close()
    
    if r:
        return {
            'id': r['id'],
            'user_id': r['user_id'],
            'analysis_type': r['analysis_type'],
            'sub_type': r['sub_type'],
            'scores': json.loads(r['scores']),
            'total_score': r['total_score'],
            'max_score': r['max_score'],
            'feedback': json.loads(r['feedback']),
            'trajectory_image': r['trajectory_image'],
            'created_at': r['created_at']
        }
    return None
