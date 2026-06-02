@echo off
title AI Sports Assistant
echo.
echo  ================================================
echo   AI SPORTS ASSISTANT - Starting Server
echo  ================================================
echo.
echo  Installing/updating dependencies...
"c:\Users\santo\OneDrive\Desktop\sports-assistant\venv\Scripts\pip.exe" install -r requirements.txt --quiet
echo  Dependencies ready.
echo.
echo  Starting server at http://localhost:5000
echo  Press Ctrl+C to stop the server.
echo.
cd /d "%~dp0"
"c:\Users\santo\OneDrive\Desktop\sports-assistant\venv\Scripts\python.exe" app.py
pause
