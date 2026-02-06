@echo off
echo Starting Lung Cancer Detection System...
echo.

:: Start Backend in a new window
start "Backend Server" cmd /k "cd /d %~dp0 && .\venv\Scripts\activate && python ml\app.py"

:: Wait a moment for backend to initialize
timeout /t 3 /nobreak > nul

:: Start Frontend in a new window
start "Frontend Server" cmd /k "cd /d %~dp0frontend && npm run dev"

echo.
echo Both servers are starting in separate windows.
echo Backend: http://localhost:5000
echo Frontend: http://localhost:5173
echo.
pause
