"""
AI Sports Assistant — Flask Backend
=====================================
Serves the SPA, handles video uploads, spawns Python analysis subprocesses,
streams their stdout via SSE, and parses final score output into JSON.
"""

import os
import sys
import uuid
import json
import threading
import re
import time
import subprocess
from pathlib import Path

from flask import Flask, render_template, request, jsonify, Response, send_file

# ─────────────────────────────────────────────
#  App & Paths
# ─────────────────────────────────────────────
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500 MB

WEB_DIR    = Path(__file__).parent
BASE_DIR   = WEB_DIR.parent                            # sports-assistant/
CRICKET    = BASE_DIR / 'venv' / 'main' / 'training_mode' / 'cricket'
PYTHON_EXE = BASE_DIR / 'venv' / 'Scripts' / 'python.exe'
UPLOAD_DIR = WEB_DIR / 'uploads'
UPLOAD_DIR.mkdir(exist_ok=True)

BATTING_SCRIPTS = {
    'backfoot_defense': CRICKET / 'batting' / 'DEFENSIVE SHOTS' / 'Backfoot_Defense.py',
    'forward_defense':  CRICKET / 'batting' / 'DEFENSIVE SHOTS' / 'Forward_Defense.py',
    'backfoot_drive':   CRICKET / 'batting' / 'DRIVING SHOTS'   / 'backfoot_drive.py',
    'cover_drive':      CRICKET / 'batting' / 'DRIVING SHOTS'   / 'cover_drive.py',
    'on_drive':         CRICKET / 'batting' / 'DRIVING SHOTS'   / 'on_drive.py',
    'straight_drive':   CRICKET / 'batting' / 'DRIVING SHOTS'   / 'straight_drive.py',
    'hook_shot':        CRICKET / 'batting' / 'Horizontal_Bat_Shots' / 'Hook_Shot.py',
    'pull_shot':        CRICKET / 'batting' / 'Horizontal_Bat_Shots' / 'Pull_Shot.py',
    'square_cut':       CRICKET / 'batting' / 'Horizontal_Bat_Shots' / 'Square_Cut.py',
    'sweep_shot':       CRICKET / 'batting' / 'Horizontal_Bat_Shots' / 'Sweep_Shot.py',
    'upper_cut':        CRICKET / 'batting' / 'Horizontal_Bat_Shots' / 'Upper_Cut.py',
}

BOWLING_IMAGE = CRICKET / 'bowling' / 'scripts' / 'tracked_bowl_image.png'

# ─────────────────────────────────────────────
#  Session Store
# ─────────────────────────────────────────────
sessions: dict = {}

# ─────────────────────────────────────────────
#  Helpers & Result Parsers
# ─────────────────────────────────────────────
def clean_line(line: str) -> str:
    """Strip ANSI escape color codes, carriage returns, and leading/trailing whitespace."""
    if not line:
        return ""
    # Strip ANSI escape sequences (colors, formatting)
    ansi_escape = re.compile(r'(?:\x1B[@-_][0-?]*[ -/]*[@-~])')
    cleaned = ansi_escape.sub('', line)
    return cleaned.replace('\r', '').strip()


def parse_batting_results(lines: list) -> dict:
    """Extract score components from the batting script's terminal output."""
    result = {
        'shot_played': True,
        'scores': {},
        'total': None,
        'raw': lines,
    }

    # Case-insensitive robust mapping
    SCORE_FIELDS = {
        'stance':         ['stance', 'stance score'],
        'execution':      ['execution', 'execution score'],
        'footwork':       ['footwork', 'footwork score'],
        'follow_through': ['follow through', 'follow-through', 'follow through score', 'follow-through score'],
        'trace_shape':    ['trace shape', 'trace shape score', 'trace score', 'trace shape'],
    }

    for raw_line in lines:
        line = clean_line(raw_line)
        line_lower = line.lower()

        if 'shot not played' in line_lower:
            result['shot_played'] = False

        # Parse individual scores
        for key, aliases in SCORE_FIELDS.items():
            for alias in aliases:
                # Matches "Stance Score: 8/10", "stance score: 8 / 10", "Stance Score 8/10" etc.
                if (alias + ':' in line_lower or alias + ' :' in line_lower or 
                    (alias in line_lower and '/' in line_lower)):
                    m = re.search(r'(\d+\.?\d*)\s*/\s*(\d+)', line)
                    if m:
                        # Determine beautiful title
                        if key == 'follow_through':
                            label = 'Follow Through Score'
                        elif key == 'trace_shape':
                            label = 'Trace Shape Score'
                        else:
                            label = key.replace('_', ' ').title() + ' Score'
                        
                        result['scores'][key] = {
                            'label': label,
                            'value': float(m.group(1)),
                            'max':   float(m.group(2)),
                        }
                        break  # Found match for this score field

        # Parse total score
        if 'total score' in line_lower or ('total' in line_lower and '/' in line_lower):
            m = re.search(r'(\d+\.?\d*)\s*/\s*(\d+)', line)
            if m:
                result['total'] = {
                    'value': float(m.group(1)),
                    'max':   float(m.group(2)),
                }

    # Foolproof Summation Fallback:
    # If total was not parsed or was parsed as 0, but we have individual scores,
    # calculate total as sum of individual scores!
    if result['shot_played'] and result['scores']:
        current_total_val = result['total']['value'] if result['total'] else 0
        if current_total_val == 0:
            sum_val = sum(s['value'] for s in result['scores'].values())
            sum_max = sum(s['max'] for s in result['scores'].values())
            if sum_max > 0:
                result['total'] = {
                    'value': round(sum_val, 2),
                    'max':   round(sum_max, 2),
                }

    # Generate constructive biomechanical feedback
    feedback = []
    if result['shot_played'] and result['scores']:
        for key, s in result['scores'].items():
            pct = (s['value'] / s['max']) * 100
            if pct < 75.0:
                if key == 'stance':
                    feedback.append("Stance Stability: Keep your body upright, relax your arms close to your torso, and hold your head completely still to keep your balance solid.")
                elif key == 'execution':
                    feedback.append("Execution Control: Focus on keeping a high leading elbow, present the full bat face, and lean slightly forward toward the ball.")
                elif key == 'footwork':
                    feedback.append("Footwork & Weight Transfer: Take a clean, compact step forward. Bend your front knee sufficiently to lower your body and play the ball close to you.")
                elif key == 'follow_through':
                    feedback.append("Follow-Through Balance: Complete the swing smoothly without body swaying. Keep your bat finishing low and close to your pad for maximum control.")
        if not feedback:
            feedback.append("Excellent form! Your posture, execution, footwork, and follow-through are extremely balanced and structurally sound.")
    result['feedback'] = feedback

    return result


def parse_bowling_results(lines: list) -> dict:
    """Extract delivery scorecard and action scores from bowling output."""
    result = {
        'delivery': {},
        'action':   {},
        'overall':  None,
        'grade':    None,
        'raw':      lines,
    }

    in_scorecard = False
    DELIVERY_METRICS = ['Line', 'Length', 'Swing', 'Speed', 'Consistency']

    for raw_line in lines:
        line = clean_line(raw_line)
        line_lower = line.lower()

        if 'delivery scorecard' in line_lower:
            in_scorecard = True

        if in_scorecard:
            for metric in DELIVERY_METRICS:
                metric_lower = metric.lower()
                if (metric_lower + ':' in line_lower or 
                    metric_lower + ' :' in line_lower or
                    (metric_lower in line_lower and '/' in line_lower)):
                    m     = re.search(r'(\d+\.?\d*)\s*/\s*(\d+)', line)
                    desc  = re.search(r'\(([^)]+)\)', line)
                    if m:
                        result['delivery'][metric_lower] = {
                            'label': metric,
                            'value': float(m.group(1)),
                            'max':   float(m.group(2)),
                            'desc':  desc.group(1) if desc else '',
                        }

            if 'overall' in line_lower and '/' in line_lower:
                m = re.search(r'(\d+\.?\d*)\s*/\s*(\d+)', line)
                if m:
                    result['overall'] = {
                        'value': float(m.group(1)),
                        'max':   float(m.group(2)),
                    }

            if 'grade' in line_lower:
                # E.g. "Grade: A+"
                parts = line.split(':')
                if len(parts) > 1:
                    result['grade'] = parts[-1].strip()

        # Action / pose scores (e.g. "Run-up Score: 7.4 / 10")
        ACTION_KEYS = ['Run-up', 'Load-up', 'Release', 'Follow-through', 'Action']
        for key in ACTION_KEYS:
            key_lower = key.lower().replace('-', ' ')
            # Check for "run-up", "run up", "load-up", etc.
            if (key_lower in line_lower or key_lower.replace(' ', '-') in line_lower) and '/10' in line_lower:
                m = re.search(r'(\d+\.?\d*)\s*/\s*10', line)
                if m:
                    result['action'][key.lower().replace('-', '_')] = float(m.group(1))

    # Fallback for bowling overall score calculation if overall label was missed
    if not result['overall'] and result['delivery']:
        sum_val = sum(d['value'] for d in result['delivery'].values())
        sum_max = sum(d['max'] for d in result['delivery'].values())
        if sum_max > 0:
            result['overall'] = {
                'value': round(sum_val, 2),
                'max':   round(sum_max, 2),
            }

    # Generate constructive delivery and action feedback
    feedback = []
    if result['delivery']:
        for key, d in result['delivery'].items():
            pct = (d['value'] / d['max']) * 100
            if pct < 75.0:
                if key == 'line':
                    feedback.append("Delivery Line: Focus on maintaining a consistent line, aiming for the off-stump corridor to make the batsman play.")
                elif key == 'length':
                    feedback.append("Delivery Length: Aim for a consistent Good Length (around 6-8 meters from the batsman) to make it harder to hit.")
                elif key == 'swing':
                    feedback.append("Swing Generation: Release the ball with an upright, locked seam to generate maximum late aerial movement.")
                elif key == 'speed':
                    feedback.append("Ball Speed: Build more forward momentum through a smooth, accelerating run-up and explosive hip drive.")
                elif key == 'consistency':
                    feedback.append("Delivery Consistency: Focus on repeating a stable release action to decrease delivery variance.")
    if result['action']:
        for key, val in result['action'].items():
            if val < 7.5:
                if key == 'run_up':
                    feedback.append("Action Run-up: Maintain a smooth, rhythmic acceleration during your approach.")
                elif key == 'load_up':
                    feedback.append("Action Load-up: Keep your arms gathered close to your torso during the gather/leap phase.")
                elif key == 'release':
                    feedback.append("Action Release: Ensure a fully extended bowling arm and keep your head straight towards the target.")
                elif key == 'follow_through':
                    feedback.append("Action Follow-Through: Complete your delivery strides and follow through straight toward the batsman.")
    if not feedback and (result['delivery'] or result['action']):
        feedback.append("Excellent delivery! Your release consistency, ball trajectory parameters, and bowling body mechanics are highly synchronized.")
    result['feedback'] = feedback

    return result


def letter_grade(pct: float) -> str:
    if pct >= 85: return 'A+'
    if pct >= 75: return 'A'
    if pct >= 65: return 'B+'
    if pct >= 55: return 'B'
    if pct >= 45: return 'C'
    return 'D'


# ─────────────────────────────────────────────
#  Routes
# ─────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/upload', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return jsonify({'error': 'No file field named "video"'}), 400
    f   = request.files['video']
    ext = Path(f.filename).suffix or '.mp4'
    filename = str(uuid.uuid4()) + ext
    save_path = UPLOAD_DIR / filename
    f.save(str(save_path))
    return jsonify({'path': str(save_path), 'filename': f.filename})


@app.route('/api/analyze/batting', methods=['POST'])
def analyze_batting():
    data       = request.get_json(force=True, silent=True) or {}
    if not data and request.form:
        data = request.form
    shot       = data.get('shot', '')
    mode       = data.get('mode', 'webcam')        # 'webcam' | 'video'
    video_path = data.get('video_path', '')
    if video_path:
        video_path = video_path.strip()

    script_path = BATTING_SCRIPTS.get(shot)
    if not script_path or not script_path.exists():
        return jsonify({'error': f'Script not found for shot: {shot}'}), 404

    session_id = str(uuid.uuid4())
    sessions[session_id] = {
        'status':  'running',
        'output':  [],
        'results': None,
        'type':    'batting',
    }

    runner = str(WEB_DIR / 'batting_runner.py')
    cmd    = [str(PYTHON_EXE), '-u', runner, str(script_path)]
    if mode == 'video' and video_path:
        cmd.append(video_path)

    def run():
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, encoding='utf-8', errors='replace',
            )
            for line in proc.stdout:
                ln = clean_line(line)
                if ln:
                    sessions[session_id]['output'].append(ln)
            proc.wait()
        except Exception as e:
            sessions[session_id]['output'].append(f'[Error] {e}')
        finally:
            sessions[session_id]['status']  = 'done'
            sessions[session_id]['results'] = parse_batting_results(
                sessions[session_id]['output']
            )

    threading.Thread(target=run, daemon=True).start()
    return jsonify({'session_id': session_id})


@app.route('/api/analyze/bowling', methods=['POST'])
def analyze_bowling():
    data       = request.get_json(force=True, silent=True) or {}
    if not data and request.form:
        data = request.form
    video_path = data.get('video_path', '')
    if video_path:
        video_path = video_path.strip()

    if not video_path or not os.path.exists(video_path):
        return jsonify({'error': 'Video file not found on server'}), 400

    session_id = str(uuid.uuid4())
    sessions[session_id] = {
        'status':  'running',
        'output':  [],
        'results': None,
        'type':    'bowling',
    }

    runner = str(WEB_DIR / 'bowling_runner.py')
    cmd    = [str(PYTHON_EXE), '-u', runner, video_path]

    def run():
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, encoding='utf-8', errors='replace',
            )
            for line in proc.stdout:
                ln = clean_line(line)
                if ln:
                    sessions[session_id]['output'].append(ln)
            proc.wait()
        except Exception as e:
            sessions[session_id]['output'].append(f'[Error] {e}')
        finally:
            sessions[session_id]['status']  = 'done'
            sessions[session_id]['results'] = parse_bowling_results(
                sessions[session_id]['output']
            )

    threading.Thread(target=run, daemon=True).start()
    return jsonify({'session_id': session_id})


@app.route('/api/stream/<session_id>')
def stream(session_id):
    """Server-Sent Events: stream stdout lines then final result."""
    def generate():
        last_idx = 0
        while True:
            session = sessions.get(session_id)
            if not session:
                yield f"data: {json.dumps({'error': 'Session not found'})}\n\n"
                break

            output = session.get('output', [])
            if len(output) > last_idx:
                for ln in output[last_idx:]:
                    yield f"data: {json.dumps({'line': ln})}\n\n"
                last_idx = len(output)

            if session.get('status') == 'done':
                payload = {
                    'done':    True,
                    'type':    session.get('type'),
                    'results': session.get('results'),
                }
                yield f"data: {json.dumps(payload)}\n\n"
                break

            time.sleep(0.1)

    headers = {
        'Cache-Control':    'no-cache',
        'X-Accel-Buffering': 'no',
        'Connection':       'keep-alive',
    }
    return Response(generate(), mimetype='text/event-stream', headers=headers)


@app.route('/api/result/<session_id>')
def get_result(session_id):
    session = sessions.get(session_id)
    if not session:
        return jsonify({'error': 'Session not found'}), 404
    return jsonify(session)


@app.route('/api/bowling-image')
def bowling_image():
    if BOWLING_IMAGE.exists():
        return send_file(str(BOWLING_IMAGE), mimetype='image/png',
                         max_age=0)
    return jsonify({'error': 'Tracked bowl image not found'}), 404


# ─────────────────────────────────────────────
#  Global Error Handler
# ─────────────────────────────────────────────
@app.errorhandler(Exception)
def handle_exception(e):
    from werkzeug.exceptions import HTTPException
    # Pass through HTTP errors
    if isinstance(e, HTTPException):
        return jsonify({'error': e.description}), e.code
    # Non-HTTP exceptions
    import traceback
    app.logger.error(f"Unhandled exception: {e}\n{traceback.format_exc()}")
    return jsonify({'error': f"Internal Server Error: {str(e)}"}), 500


# ─────────────────────────────────────────────
#  Entry Point
# ─────────────────────────────────────────────
if __name__ == '__main__':
    print()
    print('  +======================================+')
    print('  |   AI SPORTS ASSISTANT SERVER          |')
    print('  +======================================+')
    print()
    print('  Open your browser at: http://localhost:5000')
    print('  Press Ctrl+C to stop.')
    print()
    app.run(debug=False, host='0.0.0.0', port=5000, threaded=True)
