@echo off
REM Double-click to start the study agent UI. Keep this window open while you use it.
cd /d "%~dp0"
title Study agent - keep this window open
echo Starting the AI Academy Study Agent at http://localhost:8502 (first load ~20 seconds)
echo Close this window to stop it.
echo.
uv run --no-project streamlit run app.py --server.port 8502
pause
