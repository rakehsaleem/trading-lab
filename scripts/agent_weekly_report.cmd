@echo off
rem Weekly paper-trading report sent to Telegram (see docs/AGENT.md).
setlocal
cd /d "%~dp0.."
if "%TRADING_LAB_VENV%"=="" set "TRADING_LAB_VENV=%CD%\trade"
if not exist state mkdir state
echo ==== %DATE% %TIME% report >> state\agent.log
"%TRADING_LAB_VENV%\Scripts\trading-lab.exe" agent report --notify %* >> state\agent.log 2>&1
exit /b %ERRORLEVEL%
