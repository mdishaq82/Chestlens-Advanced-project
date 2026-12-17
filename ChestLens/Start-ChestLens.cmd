@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 goto python
py -3 scripts\serve_demo.py
goto finish
:python
python scripts\serve_demo.py
:finish
if errorlevel 1 (
  echo Install Python 3.10 or newer from python.org and extract the entire ZIP first.
  pause
)
