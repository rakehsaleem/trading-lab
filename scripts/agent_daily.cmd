@echo off
rem Daily agent run for Windows Task Scheduler (see docs/AGENT.md).
rem Uses the virtual environment in .\trade unless TRADING_LAB_VENV points elsewhere.
setlocal
cd /d "%~dp0.."
if "%TRADING_LAB_VENV%"=="" set "TRADING_LAB_VENV=%CD%\trade"
if not exist state mkdir state
echo ==== %DATE% %TIME% >> state\agent.log
"%TRADING_LAB_VENV%\Scripts\trading-lab.exe" agent run %* >> state\agent.log 2>&1
exit /b %ERRORLEVEL%
