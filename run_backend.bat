@echo off
echo Starting Backend Server...
cd /d "%~dp0"
call .\venv\Scripts\activate
python ml\app.py
pause
