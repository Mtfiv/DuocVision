@echo off
title duocVision - Servidor
echo ==============================================================
echo     duocVision - Backend de Reconocimiento Facial
echo ==============================================================
echo.
cd /d "%~dp0backend"

if exist "%~dp0backend\.venv\Scripts\python.exe" goto USE_VENV
if exist "%USERPROFILE%\.local\bin\python3.11.exe" goto USE_PY311
goto USE_SYSTEM

:USE_VENV
echo [OK] Usando entorno virtual .venv
"%~dp0backend\.venv\Scripts\python.exe" -m uvicorn api:app --host 0.0.0.0 --port 8000
goto FIN

:USE_PY311
echo [OK] Usando Python 3.11
"%USERPROFILE%\.local\bin\python3.11.exe" -m uvicorn api:app --host 0.0.0.0 --port 8000
goto FIN

:USE_SYSTEM
echo [!] Usando python del sistema
python -m uvicorn api:app --host 0.0.0.0 --port 8000

:FIN
echo.
echo El servidor se detuvo.
pause
