@echo off
rem Double-click to view the built site. Serves dist/ over HTTP and opens the
rem browser; close this window (or press Ctrl+C) to stop. Build first with
rem `npm run build` if dist/ is missing.
setlocal
cd /d "%~dp0"
set "PY=..\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" scripts\preview.py %*
if errorlevel 1 pause
