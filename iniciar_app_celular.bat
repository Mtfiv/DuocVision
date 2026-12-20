@echo off
title duocVision - Aplicacion Movil (Expo React Native)
echo ==============================================================
echo     duocVision - App Movil (Expo React Native)
echo ==============================================================
cd /d "%~dp0mobile"

if not exist "node_modules" (
    echo [1/2] Instalando dependencias de React Native y Expo por primera vez...
    call npm install
)

echo.
echo [2/2] Iniciando Expo Metro Bundler...
echo Escanea el codigo QR con Expo Go en tu celular (misma red Wi-Fi).
echo.
call npx expo start
pause
