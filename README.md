# duocVision — Reconocimiento Facial y Análisis de Escena con Deep Learning

Sistema de visión por computador diseñado para comparar rostros en fotografías contra una base de identidades registradas, determinar si la persona corresponde a un usuario registrado o desconocido mediante umbral de confianza, y analizar la escena (personas, animales y objetos).

---

## Privacidad y Protección de Datos

> **Importante:** Con el fin de proteger la identidad y privacidad de los participantes, este repositorio público **no incluye**:
> - Fotografías de personas ni archivos de dataset biométrico (`data/`, `*.jpg`, `*.png` privados).
> - Nombres reales de participantes (todas las etiquetas y reportes de evaluación están anonimizados como `Sujeto_01` – `Sujeto_30`).
> - Pesos de modelos biométricos entrenados con rostros reales (`*.keras`, `*.tflite`, `modelo_vit_eft/`).
> - Vistas web e inferencia habilitadas por defecto: los endpoints y vistas de reconocimiento (`/`, `/app`, `/offline`, `/predict*`) permanecen **bloqueados** a menos que el desarrollador cargue su propio modelo privado y configure `API_TOKEN` + `ENABLE_WEB_VIEWS=true` en entorno local.

---

## Arquitectura del Proyecto

- **`backend/` (Python · FastAPI · PyTorch / Transformers · TensorFlow / Keras · MediaPipe):**
  - Pipelines de entrenamiento y evaluación comparativa (`train.py`, `train_v2.py`, `train_vit_eft.py`).
  - Detección, alineación y recorte facial con **MediaPipe Face Landmarker** (`face_utils.py`).
  - Detección de personas, animales y objetos en escena con **EfficientDet-Lite0 (TFLite)**.
  - API REST de inferencia con autenticación por `X-API-Key` y Test-Time Augmentation (`api.py`).
- **`mobile/` (React Native · Expo · TypeScript):**
  - Aplicación móvil cliente para captura desde cámara o galería y visualización de resultados.
- **`offline_app/` (PWA · TensorFlow.js / TFLite · MediaPipe Web):**
  - Aplicación web progresiva diseñada para inferencia local en el navegador cuando se carga un modelo propio.
- **`notebooks/` (Jupyter Notebooks):**
  - Experimentación comparativa de arquitecturas (`experimentos_12.ipynb`, `duocVision_Transformers.ipynb`).

---

## Resultados Experimentales (Dataset de 30 clases, partición 70/15/15)

| Modelo | Test Accuracy | Test F1-Macro | Latencia CPU |
| :--- | :---: | :---: | :---: |
| CNN propia (base) | 46.7% | 35.1% | 2363.6 ms |
| MobileNetV2 (Fine-Tuned) | 80.0% | 79.0% | 1533.2 ms |
| ViT-Base-21k (Solo cabeza) | 82.2% | 82.7% | — |
| **ViT-Base-21k (Fine-Tuned)** | **88.9%** | **88.1%** | **374.6 ms** |

Los gráficos anonimizados de curvas de entrenamiento, comparación de modelos, calibración de umbral y matrices de confusión (por ID `0–29`) se encuentran en `backend/artifacts/`.

---

## Ejecución en Entorno Local Privado

1. Instalar dependencias en `backend/`:
   ```powershell
   cd backend
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Entrenar un modelo con tu propio dataset privado (formato `data/images/<id>` + CSV de etiquetas).
3. Configurar variables de entorno privadas antes de iniciar el servidor:
   ```powershell
   $env:API_TOKEN="TU_TOKEN_PRIVADO_Y_SEGURO"
   $env:ENABLE_WEB_VIEWS="true"
   uvicorn api:app --host 127.0.0.1 --port 8000
   ```
