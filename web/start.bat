@echo off
title AI Sports Assistant
echo.
echo  ================================================
echo   AI SPORTS ASSISTANT - Starting Server
echo  ================================================
echo.
echo  Installing/updating Flask...
"c:\Users\santo\OneDrive\Desktop\sports-assistant\venv\Scripts\pip.exe" install flask --quiet
echo  Flask ready.
echo.
echo  Starting server at http://localhost:5000
echo  Press Ctrl+C to stop the server.
echo.
cd /d "%~dp0"
"c:\Users\santo\OneDrive\Desktop\sports-assistant\venv\Scripts\python.exe" app.py
pause
