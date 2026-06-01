"""
Batting Script Runner
=====================
Patches VIDEO_PATH in the batting analysis script and runs it via exec().
Usage: python batting_runner.py <script_path> [video_path]
  - If video_path is empty or missing, uses webcam (VIDEO_PATH = None)
  - If video_path is provided, sets VIDEO_PATH to that path
"""

import sys
import os
import re

if len(sys.argv) < 2:
    print("Usage: batting_runner.py <script_path> [video_path]")
    sys.exit(1)

script_path = sys.argv[1]
video_path  = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2].strip() else None

if not os.path.exists(script_path):
    print(f"ERROR: Script not found: {script_path}")
    sys.exit(1)

# Read the script source
with open(script_path, 'r', encoding='utf-8') as f:
    code = f.read()

# Patch the VIDEO_PATH line
if video_path:
    # Use lambda replacement to avoid backslash interpretation in paths like C:\Users
    replacement_line = f'VIDEO_PATH = r"{video_path}"'
    code = re.sub(
        r'^VIDEO_PATH\s*=.*$',
        lambda m: replacement_line,
        code, flags=re.MULTILINE
    )
    print(f"[Runner] Video mode: {video_path}", flush=True)
else:
    code = re.sub(
        r'^VIDEO_PATH\s*=.*$',
        'VIDEO_PATH = None',
        code, flags=re.MULTILINE
    )
    print("[Runner] Webcam mode (VIDEO_PATH = None)", flush=True)

# Reconfigure stdout to handle unicode
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

# Change to the script's directory so relative paths work
script_dir = os.path.dirname(os.path.abspath(script_path))
os.chdir(script_dir)

# Add script dir to sys.path in case it imports local modules
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

print(f"[Runner] Running: {os.path.basename(script_path)}", flush=True)

# Execute the patched script
exec(compile(code, script_path, 'exec'), {
    '__file__': script_path,
    '__name__': '__main__'
})
