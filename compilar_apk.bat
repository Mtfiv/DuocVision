@echo off
title duocVision v3.0 - Generador de APK Android Instalable
echo ==============================================================
echo     DUOC UC - Generador de APK Instalable (duocVision v3.0)
echo ==============================================================
cd /d "%~dp0mobile"

echo Este asistente genera un archivo .APK real instalable en Android
echo (como una app de Play Store, sin necesidad de instalar Android Studio).
echo.
echo Pasos:
echo  1. Inicia sesion con tu cuenta gratuita de expo.dev (si no tienes, crea una en https://expo.dev)
echo  2. Espera 3-5 minutos mientras Expo compila tu APK en la nube.
echo  3. Descarga el enlace .APK directamente en tu celular (o pasalo por USB) e instalalo.
echo.
call npx --yes eas-cli login
call npx --yes eas-cli build -p android --profile preview
echo.
echo ==============================================================
echo Si la compilacion termino bien, escanea el QR o abre el enlace
echo en tu celular para descargar e instalar duocVision.apk.
echo ==============================================================
pause
