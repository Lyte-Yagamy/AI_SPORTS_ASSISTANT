"""
Bowling Script Runner
=====================
Imports and calls bowling_unified_analyzer.main() with the given video path.
Usage: python bowling_runner.py <video_path>
"""

import sys
import os

if len(sys.argv) < 2:
    print("Usage: bowling_runner.py <video_path>")
    sys.exit(1)

video_path = sys.argv[1]

if not os.path.exists(video_path):
    print(f"ERROR: Video file not found: {video_path}")
    sys.exit(1)

# Resolve path to bowling_unified_analyzer.py
# web/ is at: sports-assistant/web/
# bowling script is at: sports-assistant/venv/main/training_mode/cricket/bowling/scripts/
WEB_DIR     = os.path.dirname(os.path.abspath(__file__))
BASE_DIR    = os.path.normpath(os.path.join(WEB_DIR, '..'))
BOWLING_SCRIPT = os.path.join(
    BASE_DIR, 'venv', 'main', 'training_mode',
    'cricket', 'bowling', 'scripts', 'bowling_unified_analyzer.py'
)

if not os.path.exists(BOWLING_SCRIPT):
    print(f"ERROR: Bowling script not found at: {BOWLING_SCRIPT}")
    sys.exit(1)

# Reconfigure stdout for unicode
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

# Change to bowling script's directory (so model paths resolve correctly)
bowling_dir = os.path.dirname(BOWLING_SCRIPT)
os.chdir(bowling_dir)

# Add to sys.path
if bowling_dir not in sys.path:
    sys.path.insert(0, bowling_dir)

print(f"[Runner] Bowling analysis starting for: {os.path.basename(video_path)}", flush=True)
print(f"[Runner] Script: {BOWLING_SCRIPT}", flush=True)

# Import and run
import importlib.util
spec   = importlib.util.spec_from_file_location("bowling_unified_analyzer", BOWLING_SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

module.main(video_path=video_path)
