"""
API de Inferencia y Servidor de la App Móvil PWA para duocVision (Vision Transformer + MediaPipe)
"""
import io
import json
import os
import socket
import threading
from pathlib import Path
from typing import Literal, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Header, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from PIL import Image

ROOT = Path(__file__).parent
OUT = Path(os.environ.get("MODEL_DIR", ROOT / "artifacts"))
SECRET = os.environ.get("API_TOKEN", "").strip()
THRESHOLD = float(os.environ.get("MIN_CONFIDENCE", "0.50"))
PUBLIC_VIEWS_ENABLED = os.environ.get("ENABLE_WEB_VIEWS", "false").lower() == "true"

app = FastAPI(
    title="duocVision - Reconocimiento Facial (Vision Transformer)",
    description="Backend de Deep Learning (ViT-Base Fine-Tuned + MediaPipe)",
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_model = None
_vit_processor = None
_model_kind = None  # "vit" o "keras"
_active_model_name = "Sin modelo"
_labels = []
_INFER_LOCK = threading.Lock()


def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


@app.on_event("startup")
def init():
    global _model, _vit_processor, _model_kind, _active_model_name, _labels
    labels_path = OUT / "labels.json"
    if labels_path.exists():
        _labels = json.loads(labels_path.read_text(encoding="utf-8"))

    # 1. Prioridad EFT: Vision Transformer (ViT-Base Fine-Tuned, 88.9% Test Accuracy)
    vit_dir = OUT / "modelo_vit_eft"
    if vit_dir.exists() and (vit_dir / "config.json").exists():
        try:
            import torch
            from transformers import ViTForImageClassification, ViTImageProcessor

            print(f"[duocVision] Cargando Vision Transformer (ViT) desde: {vit_dir}")
            _vit_processor = ViTImageProcessor.from_pretrained(vit_dir)
            _model = ViTForImageClassification.from_pretrained(vit_dir).eval()
            _model_kind = "vit"
            _active_model_name = "Vision Transformer (ViT-Base)"
            print(f"[duocVision] ViT cargado exitosamente ({len(_labels)} clases).")
        except Exception as exc:
            print(f"[duocVision] No se pudo cargar ViT ({exc}); intentando respaldo Keras...")

    # 2. Respaldo: MobileNetV2 v2 / CNN EP2 en Keras
    if _model is None:
        model_path = OUT / "modelo_128_rgb_v2.keras"
        if not model_path.exists():
            model_path = OUT / "modelo_128_rgb.keras"
        if model_path.exists() and labels_path.exists():
            import tensorflow as tf

            print(f"[duocVision] Cargando modelo Keras desde: {model_path}")
            _model = tf.keras.models.load_model(model_path)
            _model_kind = "keras"
            _active_model_name = "MobileNetV2 (v2)" if "v2" in model_path.name else "CNN Propia (EP2)"
            print(f"[duocVision] Modelo Keras cargado ({len(_labels)} clases).")
        else:
            print(f"[duocVision] ALERTA: No se encontró ningún modelo entrenado en {OUT}.")

    local_ip = get_local_ip()
    print("=" * 70)
    print(" >>> duocVision v3.0 INICIADO <<<")
    print(f" • Motor IA activo:        {_active_model_name}")
    print(f" • Acceso local:           http://{local_ip}:8000/app")
    print(f" • Vistas web activas:     {'Sí' if (PUBLIC_VIEWS_ENABLED and _model is not None and SECRET) else 'Bloqueadas (protección de privacidad)'}")
    print(f" • Umbral de rechazo:      {THRESHOLD * 100:.1f}%")
    print("=" * 70)


def infer_probabilities(pil_rgb_image: Image.Image) -> np.ndarray:
    """Ejecuta inferencia thread-safe con TTA (original + espejo) devolviendo Softmax de 30 clases."""
    if _model is None:
        raise HTTPException(status_code=503, detail="Modelo no disponible en el servidor")
    if _model_kind == "vit":
        import torch
        from PIL import ImageOps

        img_224 = pil_rgb_image.convert("RGB").resize((224, 224), Image.Resampling.LANCZOS)
        views = [img_224, ImageOps.mirror(img_224)]
        with _INFER_LOCK:
            inputs = _vit_processor(images=views, return_tensors="pt")
            with torch.no_grad():
                logits = _model(**inputs).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy().mean(axis=0)
        return probs

    img_128 = pil_rgb_image.convert("RGB").resize((128, 128), Image.Resampling.LANCZOS)
    tensor = (np.asarray(img_128, dtype=np.float32)[None, ...] / 255.0)
    with _INFER_LOCK:
        return _model.predict(tensor, verbose=0)[0]


class PredictionRequest(BaseModel):
    width: Literal[128]
    height: Literal[128]
    channels: Literal[3]
    pixels: list[int] = Field(min_length=49152, max_length=49152)


def verify_token(token: Optional[str]):
    if not SECRET:
        raise HTTPException(
            status_code=403,
            detail="Acceso bloqueado: configura la variable de entorno API_TOKEN para habilitar inferencia local.",
        )
    if token != SECRET:
        raise HTTPException(status_code=401, detail="Token no válido (X-API-Key)")


def _render_locked_view(titulo: str) -> HTMLResponse:
    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>duocVision · Acceso Protegido</title>
  <style>
    body {{ background:#06101E; color:#F8FAFC; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; margin:0; padding:36px 18px; display:flex; justify-content:center; }}
    .card {{ background:#0D1C30; max-width:540px; width:100%; border-radius:20px; padding:28px; border:1px solid #1E3A5F; text-align:center; }}
    .badge {{ display:inline-block; background:#2E131B; color:#FCA5A5; border:1px solid #EF4444; padding:5px 12px; border-radius:999px; font-size:12px; font-weight:700; margin-bottom:12px; }}
    h1 {{ color:#5FDEDF; margin:6px 0 10px 0; font-size:24px; }}
    p {{ color:#CBD5E1; font-size:14px; line-height:1.55; }}
    code {{ background:#06101E; color:#5FDEDF; padding:2px 6px; border-radius:6px; }}
  </style>
</head>
<body>
  <div class="card">
    <span class="badge">Vista Bloqueada · Protección de Privacidad</span>
    <h1>{titulo}</h1>
    <p>Por protección de datos biométricos y privacidad de los participantes, el dataset facial, los pesos entrenados y las vistas de reconocimiento están deshabilitados en la versión pública.</p>
    <p>Para ejecutar en un entorno local privado, configura <code>API_TOKEN</code>, <code>ENABLE_WEB_VIEWS=true</code> y carga tu propio modelo entrenado.</p>
  </div>
</body>
</html>"""
    return HTMLResponse(content=html, status_code=403)


@app.get("/health")
def health():
    return {
        "status": "ready" if _model is not None else "missing_model",
        "model_loaded": _model is not None,
        "active_model": _active_model_name,
        "model_kind": _model_kind,
        "classes_count": len(_labels),
        "threshold": THRESHOLD,
        "local_ip": get_local_ip(),
    }


@app.post("/predict")
def predict_matrix(req: PredictionRequest, x_api_key: Optional[str] = Header(default=None)):
    """Recibe matriz RGB 128x128x3 (49.152 valores 0-255) y clasifica con el modelo activo."""
    verify_token(x_api_key)
    arr = np.asarray(req.pixels, dtype=np.float32)
    if ((arr < 0) | (arr > 255)).any():
        raise HTTPException(status_code=422, detail="Valores RGB fuera de rango [0, 255]")
    pil_img = Image.fromarray(arr.reshape((128, 128, 3)).astype(np.uint8), mode="RGB")
    predictions = infer_probabilities(pil_img)

    best_idx = int(np.argmax(predictions))
    confidence = float(predictions[best_idx])
    top_candidates = [
        {"nombre": _labels[i], "confianza": round(float(predictions[i]), 4)}
        for i in np.argsort(predictions)[::-1][:3]
        if i < len(_labels)
    ]
    ok = confidence >= THRESHOLD
    return {
        "status": "registrada" if ok else "no_registrada",
        "registrado": ok,
        "nombre": _labels[best_idx] if ok and best_idx < len(_labels) else None,
        "confianza": round(confidence, 4),
        "modelo": _active_model_name,
        "aviso": (
            f"Identidad reconocida ({_active_model_name})"
            if ok
            else f"Confianza ({confidence*100:.1f}%) bajo el umbral ({THRESHOLD*100:.0f}%): persona no registrada."
        ),
        "top_candidatos": top_candidates,
    }


@app.post("/predict_image")
async def predict_image(file: UploadFile = File(...), x_api_key: Optional[str] = Header(default=None)):
    """Subida directa de archivo JPEG/PNG."""
    verify_token(x_api_key)
    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error en imagen: {str(e)}")

    predictions = infer_probabilities(image)
    best_idx = int(np.argmax(predictions))
    confidence = float(predictions[best_idx])
    ok = confidence >= THRESHOLD
    return {
        "status": "registrada" if ok else "no_registrada",
        "registrado": ok,
        "nombre": _labels[best_idx] if ok else None,
        "confianza": round(confidence, 4),
        "modelo": _active_model_name,
        "aviso": "Identidad reconocida exitosamente" if ok else "Persona no registrada en base de datos",
    }


OBJECT_MODEL = ROOT / "models" / "efficientdet_lite0.tflite"
_OBJ_DETECTOR = None
_OBJ_LOCK = threading.Lock()
_ES = {
    "bicycle": "bicicleta", "car": "auto", "motorcycle": "moto", "airplane": "avión", "bus": "bus",
    "train": "tren", "truck": "camión", "boat": "bote", "traffic light": "semáforo",
    "fire hydrant": "grifo", "stop sign": "señal PARE", "parking meter": "parquímetro", "bench": "banca",
    "backpack": "mochila", "umbrella": "paraguas", "handbag": "cartera", "tie": "corbata", "suitcase": "maleta",
    "frisbee": "frisbee", "skis": "esquís", "snowboard": "snowboard", "sports ball": "pelota",
    "kite": "volantín", "baseball bat": "bate", "baseball glove": "guante", "skateboard": "skate",
    "surfboard": "tabla de surf", "tennis racket": "raqueta", "bottle": "botella", "wine glass": "copa",
    "cup": "taza", "fork": "tenedor", "knife": "cuchillo", "spoon": "cuchara", "bowl": "bowl",
    "banana": "banana", "apple": "manzana", "sandwich": "sándwich", "orange": "naranja", "broccoli": "brócoli",
    "carrot": "zanahoria", "hot dog": "completo", "pizza": "pizza", "donut": "dona", "cake": "torta",
    "chair": "silla", "couch": "sofá", "potted plant": "planta", "bed": "cama", "dining table": "mesa",
    "toilet": "baño", "tv": "pantalla/TV", "laptop": "notebook", "mouse": "mouse", "remote": "control remoto",
    "keyboard": "teclado", "cell phone": "celular", "microwave": "microondas", "oven": "horno",
    "toaster": "tostador", "sink": "lavamanos", "refrigerator": "refrigerador", "book": "libro",
    "clock": "reloj", "vase": "florero", "scissors": "tijeras", "teddy bear": "peluche",
    "hair drier": "secador", "toothbrush": "cepillo de dientes",
}
_ANIMALES = {
    "bird": "ave", "cat": "gato", "dog": "perro", "horse": "caballo", "sheep": "oveja", "cow": "vaca",
    "elephant": "elefante", "bear": "oso", "zebra": "cebra", "giraffe": "jirafa",
}


def analyze_scene(src, face_box=None):
    """Detecta personas, animales y objetos (80 clases COCO en español) con resumen natural."""
    if not OBJECT_MODEL.exists():
        return None
    try:
        import cv2
        import mediapipe as mp

        a = np.asarray(src)
        f = min(1.0, 1024 / max(src.size))
        small = cv2.resize(a, None, fx=f, fy=f) if f < 1 else a
        global _OBJ_DETECTOR
        with _OBJ_LOCK:
            if _OBJ_DETECTOR is None:
                opt = mp.tasks.vision.ObjectDetectorOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=str(OBJECT_MODEL)),
                    score_threshold=0.30,
                    max_results=12,
                )
                _OBJ_DETECTOR = mp.tasks.vision.ObjectDetector.create_from_options(opt)
            res = _OBJ_DETECTOR.detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small))
            )
        zone = None
        if face_box is not None:
            l, t, r, b = [v * f for v in face_box]
            fw, fh = r - l, b - t
            zone = (l - fw * 0.6, t - fh * 0.6, r + fw * 0.6, b + fh * 0.6)
        personas, animales, objetos = 0, [], []
        for d in res.detections:
            c = d.categories[0]
            name = c.category_name
            score = round(float(c.score), 2)
            if name == "person":
                personas += 1
                continue
            if name in _ANIMALES:
                animales.append({"animal": _ANIMALES[name], "confianza": score})
                continue
            ubic = "en la escena"
            if zone is not None:
                bb = d.bounding_box
                ox1, oy1, ox2, oy2 = bb.origin_x, bb.origin_y, bb.origin_x + bb.width, bb.origin_y + bb.height
                if not (ox2 < zone[0] or ox1 > zone[2] or oy2 < zone[1] or oy1 > zone[3]):
                    ubic = "cerca de la cara"
            objetos.append({"objeto": _ES.get(name, name), "confianza": score, "ubicacion": ubic})
        objetos.sort(key=lambda x: (x["ubicacion"] != "cerca de la cara", -x["confianza"]))

        partes = []
        if personas > 0:
            partes.append(f"{personas} persona{'s' if personas > 1 else ''}")
        if animales:
            partes.append(", ".join(f"{a['animal']}" for a in animales[:3]))
        if objetos:
            partes.append(", ".join(
                f"{o['objeto']} (cerca de la cara)" if o["ubicacion"] == "cerca de la cara" else o["objeto"]
                for o in objetos[:4]
            ))
        resumen = ("En la foto se detecta: " + " · ".join(partes) + ".") if partes else "No se detectan personas, animales ni objetos conocidos."
        return {
            "hay_persona": personas > 0,
            "personas_detectadas": personas,
            "hay_animal": len(animales) > 0,
            "animales": animales,
            "objetos": objetos,
            "resumen": resumen,
        }
    except Exception as e:
        print("[duocVision] detector de escena no disponible:", e)
        return None


@app.post("/predict_photo")
def predict_photo(file: UploadFile = File(...), x_api_key: Optional[str] = Header(default=None)):
    """Escaneo inteligente: recorta el rostro (MediaPipe 224x224), clasifica con ViT y analiza la escena."""
    verify_token(x_api_key)
    from face_utils import inspect_face, normalize_photo

    try:
        src = normalize_photo(Image.open(io.BytesIO(file.file.read())))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error en imagen: {e}")

    crop_size = 224 if _model_kind == "vit" else 128
    info = inspect_face(src, crop_size=crop_size)
    if info["count"] != 1 or info["crop"] is None:
        escena = analyze_scene(src)
        aviso = info["warning"] or "No se pudo analizar el rostro"
        if escena and escena["hay_persona"] and info["count"] == 0:
            aviso = "Se ve una persona pero no su rostro completo. Acércate y mira a la cámara."
        elif escena and not escena["hay_persona"] and info["count"] == 0:
            aviso = "No se detecta ninguna persona en la foto."
        return {
            "status": "sin_rostro" if info["count"] == 0 else "varios_rostros",
            "registrado": False,
            "nombre": None,
            "confianza": 0.0,
            "rostros": info["count"],
            "modelo": _active_model_name,
            "aviso": aviso,
            "escena": escena,
        }

    probs = infer_probabilities(info["crop"])
    best = int(np.argmax(probs))
    conf = float(probs[best])
    top = [{"nombre": _labels[i], "confianza": round(float(probs[i]), 4)} for i in np.argsort(probs)[::-1][:3]]
    ok = conf >= THRESHOLD
    return {
        "status": "registrada" if ok else "no_registrada",
        "registrado": ok,
        "nombre": _labels[best] if ok else None,
        "confianza": round(conf, 4),
        "rostros": 1,
        "modelo": _active_model_name,
        "aviso": (
            f"Identidad reconocida ({_active_model_name})"
            if ok
            else f"Confianza ({conf*100:.1f}%) bajo el umbral ({THRESHOLD*100:.0f}%): persona no registrada"
        ),
        "advertencia": info["warning"],
        "calidad": info["quality"],
        "top_candidatos": top,
        "escena": analyze_scene(src, info["box"]),
    }


@app.get("/manifest.json")
def manifest():
    return JSONResponse(
        {
            "name": "duocVision",
            "short_name": "duocVision",
            "start_url": "/app",
            "display": "standalone",
            "background_color": "#06101E",
            "theme_color": "#006CB5",
            "icons": [
                {
                    "src": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'%3E%3Crect width='100' height='100' rx='22' fill='%23006CB5'/%3E%3Ctext x='50' y='64' font-family='Arial' font-size='44' font-weight='900' fill='white' text-anchor='middle'%3EdV%3C/text%3E%3C/svg%3E",
                    "sizes": "192x192 512x512",
                    "type": "image/svg+xml",
                }
            ],
        }
    )


@app.get("/", response_class=HTMLResponse)
def home():
    if not (PUBLIC_VIEWS_ENABLED and _model is not None and SECRET):
        return _render_locked_view("duocVision · Panel Privado")
    local_ip = get_local_ip()
    app_url = f"http://{local_ip}:8000/app"
    return f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>duocVision · Panel</title>
  <style>
    body {{ background:#06101E; color:#F8FAFC; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; margin:0; padding:32px 18px; display:flex; justify-content:center; }}
    .card {{ background:#0D1C30; max-width:560px; width:100%; border-radius:22px; padding:28px; border:1px solid #1E3A5F; text-align:center; }}
    .badge {{ color:#FFB800; font-weight:800; font-size:12px; letter-spacing:1.4px; text-transform:uppercase; }}
    h1 {{ color:#5FDEDF; margin:8px 0 6px 0; font-size:30px; }}
    p {{ color:#CBD5E1; font-size:14px; line-height:1.5; }}
    .pill {{ background:#06101E; padding:10px 14px; border-radius:10px; font-family:monospace; font-size:14px; color:#5FDEDF; margin:14px 0; }}
    .qr {{ background:#fff; padding:14px; border-radius:14px; display:inline-block; margin:12px 0; }}
    .btn {{ display:inline-block; background:#006CB5; color:#fff; font-weight:800; padding:14px 24px; border-radius:12px; text-decoration:none; margin-top:10px; }}
  </style>
</head>
<body>
  <div class="card">
    <span class="badge">duocVision · Entorno Local Privado</span>
    <h1>duocVision v3.0</h1>
    <p>Motor activo: <strong>{_active_model_name}</strong></p>
    <div class="pill">{app_url}</div>
    <div class="qr"><img src="https://api.qrserver.com/v1/create-qr-code/?size=190x190&data={app_url}" alt="QR" width="190" height="190"></div><br>
    <a href="/app" class="btn">📱 Abrir App Móvil</a>
  </div>
</body>
</html>"""


@app.get("/app", response_class=HTMLResponse)
def mobile_app():
    if not (PUBLIC_VIEWS_ENABLED and _model is not None and SECRET):
        return _render_locked_view("duocVision · Reconocimiento Facial")
    local_ip = get_local_ip()
    return f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
  <meta name="theme-color" content="#06101E">
  <meta name="apple-mobile-web-app-capable" content="yes">
  <meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
  <meta name="apple-mobile-web-app-title" content="duocVision">
  <link rel="manifest" href="/manifest.json">
  <title>duocVision</title>
  <style>
    * {{ box-sizing:border-box; -webkit-tap-highlight-color:transparent; }}
    body {{ background:#06101E; color:#F8FAFC; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; margin:0; padding:16px 18px 36px 18px; max-width:480px; margin-inline:auto; }}
    .topbar {{ display:flex; align-items:center; justify-content:space-between; margin-bottom:16px; }}
    .brand {{ display:flex; align-items:center; gap:11px; }}
    .logo {{ width:38px; height:38px; border-radius:11px; background:#006CB5; display:flex; align-items:center; justify-content:center; font-weight:900; font-size:15px; color:#fff; }}
    .app-title {{ font-size:19px; font-weight:800; letter-spacing:-0.3px; }}
    .status-line {{ display:flex; align-items:center; gap:6px; font-size:12px; color:#94A3B8; margin-top:2px; }}
    .dot {{ width:7px; height:7px; border-radius:50%; background:#34D399; }}
    .gear {{ width:38px; height:38px; border-radius:11px; background:#0F1F36; border:none; font-size:17px; cursor:pointer; }}
    .scanner {{ width:100%; aspect-ratio:1/1; border-radius:22px; background:#0D1C30; border:1.5px solid #1E3A5F; display:flex; align-items:center; justify-content:center; overflow:hidden; position:relative; cursor:pointer; margin-bottom:14px; }}
    .scanner img {{ width:100%; height:100%; object-fit:cover; display:none; }}
    .empty {{ text-align:center; padding:20px; }}
    .scan-ico {{ width:76px; height:76px; border-radius:22px; background:#132A47; display:flex; align-items:center; justify-content:center; font-size:34px; margin:0 auto 12px auto; }}
    .empty-title {{ font-size:17px; font-weight:700; }}
    .empty-sub {{ font-size:12px; color:#64748B; margin-top:4px; }}
    .overlay {{ position:absolute; inset:0; background:rgba(6,16,30,0.75); display:none; align-items:center; justify-content:center; font-size:14px; font-weight:600; color:#E2E8F0; }}
    .actions {{ display:flex; gap:10px; margin-bottom:16px; }}
    .btn {{ border:none; border-radius:14px; padding:15px 12px; font-size:15px; font-weight:800; cursor:pointer; display:flex; align-items:center; justify-content:center; gap:8px; }}
    .btn-primary {{ flex:2; background:#006CB5; color:#fff; }}
    .btn-secondary {{ flex:1; background:#0F1F36; color:#CBD5E1; border:1px solid #1E3A5F; }}
    .result-box {{ padding:18px; border-radius:20px; display:none; }}
    .result-ok {{ background:#092B24; border:1px solid #10B981; }}
    .result-no {{ background:#2E131B; border:1px solid #EF4444; }}
    .r-top {{ display:flex; justify-content:space-between; align-items:center; }}
    .r-status {{ font-size:11px; font-weight:800; letter-spacing:1.2px; color:#94A3B8; }}
    .r-conf {{ font-size:14px; font-weight:800; }}
    .r-name {{ font-size:24px; font-weight:900; margin:6px 0 8px 0; }}
    .bar {{ height:6px; border-radius:3px; background:rgba(255,255,255,0.12); overflow:hidden; margin-bottom:10px; }}
    .bar-fill {{ height:100%; border-radius:3px; }}
    .r-aviso {{ font-size:13px; color:#CBD5E1; line-height:1.4; }}
    .chips {{ display:flex; flex-wrap:wrap; gap:7px; margin-top:10px; }}
    .chip {{ background:rgba(255,255,255,0.09); padding:5px 10px; border-radius:20px; font-size:12px; font-weight:600; color:#E2E8F0; }}
    .chip-animal {{ background:rgba(245,158,11,0.22); }}
    .top-list {{ border-top:1px solid rgba(255,255,255,0.1); margin-top:12px; padding-top:10px; font-size:12px; color:#CBD5E1; }}
    .top-row {{ display:flex; justify-content:space-between; margin-bottom:3px; }}
    .modal-bg {{ display:none; position:fixed; inset:0; background:rgba(0,0,0,0.65); align-items:flex-end; justify-content:center; z-index:50; }}
    .modal {{ background:#0D1C30; width:100%; max-width:480px; border-radius:22px 22px 0 0; padding:22px; }}
    .modal label {{ display:block; color:#94A3B8; font-size:12px; margin:10px 0 4px 0; }}
    .modal input[type="text"] {{ width:100%; background:#132A47; border:none; padding:11px; border-radius:10px; color:#F8FAFC; font-size:14px; }}
    .row {{ display:flex; justify-content:space-between; align-items:center; margin-top:12px; font-size:13px; color:#CBD5E1; }}
  </style>
</head>
<body>
  <div class="topbar">
    <div class="brand">
      <div class="logo">dV</div>
      <div>
        <div class="app-title">duocVision</div>
        <div class="status-line"><span class="dot"></span><span>{_active_model_name}</span></div>
      </div>
    </div>
    <button class="gear" onclick="document.getElementById('settingsModal').style.display='flex'">⚙️</button>
  </div>

  <input type="file" id="camInput" accept="image/*" capture="user" style="display:none;" onchange="handleFile(this)">
  <input type="file" id="galInput" accept="image/*" style="display:none;" onchange="handleFile(this)">

  <div class="scanner" onclick="document.getElementById('camInput').click()">
    <div id="placeholder" class="empty">
      <div class="scan-ico">📷</div>
      <div class="empty-title">Toca para escanear</div>
      <div class="empty-sub">Vision Transformer + análisis de escena</div>
    </div>
    <img id="previewImg" alt="Foto">
    <div id="loadingOverlay" class="overlay">⏳ Analizando rostro...</div>
  </div>

  <div class="actions">
    <button class="btn btn-primary" onclick="document.getElementById('camInput').click()">📷 Escanear</button>
    <button class="btn btn-secondary" onclick="document.getElementById('galInput').click()">🖼️ Galería</button>
  </div>

  <div id="resultBox" class="result-box">
    <div class="r-top"><span id="rStatus" class="r-status"></span><span id="rConf" class="r-conf"></span></div>
    <div id="rName" class="r-name"></div>
    <div class="bar"><div id="rBar" class="bar-fill"></div></div>
    <div id="rAviso" class="r-aviso"></div>
    <div id="rChips" class="chips"></div>
    <div id="rTop" class="top-list"></div>
  </div>

  <div id="settingsModal" class="modal-bg" onclick="if(event.target===this)this.style.display='none'">
    <div class="modal">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <strong>Ajustes</strong>
        <button style="background:none;border:none;color:#94A3B8;font-size:18px;cursor:pointer;" onclick="document.getElementById('settingsModal').style.display='none'">✕</button>
      </div>
      <label>Servidor Backend</label>
      <input type="text" id="apiUrl" value="http://{local_ip}:8000">
      <label>Token (X-API-Key)</label>
      <input type="text" id="apiToken" value="" placeholder="Ingresa tu API_TOKEN">
      <div class="row"><span>Consentimiento académico</span><input type="checkbox" id="consentCheck" checked></div>
      <button class="btn btn-primary" style="width:100%;margin-top:16px;" onclick="document.getElementById('settingsModal').style.display='none'">Listo</button>
    </div>
  </div>

  <script>
    async function handleFile(input) {{
      if (!input.files || !input.files[0]) return;
      if (!document.getElementById('consentCheck').checked) {{ alert('Activa el consentimiento en ⚙️'); return; }}
      const file = input.files[0];
      const prev = document.getElementById('previewImg');
      prev.src = URL.createObjectURL(file); prev.style.display = 'block';
      document.getElementById('placeholder').style.display = 'none';
      document.getElementById('loadingOverlay').style.display = 'flex';
      try {{
        const fd = new FormData(); fd.append('file', file);
        const baseUrl = document.getElementById('apiUrl').value.trim().replace(/\\/$/, '');
        const token = document.getElementById('apiToken').value.trim();
        const res = await fetch(baseUrl + '/predict_photo', {{ method:'POST', headers:{{'X-API-Key': token}}, body: fd }});
        const data = await res.json();
        const box = document.getElementById('resultBox');
        box.style.display = 'block';
        box.className = 'result-box ' + (data.registrado ? 'result-ok' : 'result-no');
        const pct = Math.round((data.confianza || 0) * 100);
        document.getElementById('rStatus').innerText = data.registrado ? 'IDENTIFICADO' : (data.status || 'NO REGISTRADO').toUpperCase();
        document.getElementById('rConf').innerText = pct > 0 ? pct + '%' : '';
        document.getElementById('rName').innerText = data.nombre || (data.status === 'sin_rostro' ? 'No se detectó rostro' : 'Persona no registrada');
        const bar = document.getElementById('rBar');
        bar.style.width = pct > 0 ? Math.max(4, pct) + '%' : '0%';
        bar.style.background = data.registrado ? '#34D399' : '#F87171';
        document.getElementById('rAviso').innerText = data.aviso || '';
        const chips = document.getElementById('rChips'); chips.innerHTML = '';
        if (data.escena) {{
          const add = (t, c='chip') => {{ const s = document.createElement('span'); s.className = c; s.innerText = t; chips.appendChild(s); }};
          add(data.escena.hay_persona ? `👤 ${{data.escena.personas_detectadas}} persona(s)` : '🚫 Sin personas');
          (data.escena.animales || []).forEach(a => add(`🐾 ${{a.animal}} (${{Math.round(a.confianza*100)}}%)`, 'chip chip-animal'));
          (data.escena.objetos || []).slice(0,3).forEach(o => add(`${{o.ubicacion==='cerca de la cara'?'📍 ':'• '}}${{o.objeto}}`));
        }}
        document.getElementById('rTop').innerHTML = (data.top_candidatos || []).map(c =>
          `<div class="top-row"><span>${{c.nombre}}</span><strong>${{(c.confianza*100).toFixed(1)}}%</strong></div>`
        ).join('');
      }} catch (e) {{
        alert('Error de conexión: ' + e.message);
      }} finally {{
        document.getElementById('loadingOverlay').style.display = 'none';
      }}
    }}
  </script>
</body>
</html>"""


OFFLINE_DIR = ROOT.parent / "offline_app"
if OFFLINE_DIR.exists() and PUBLIC_VIEWS_ENABLED:
    app.mount("/offline", StaticFiles(directory=str(OFFLINE_DIR), html=True), name="offline")
