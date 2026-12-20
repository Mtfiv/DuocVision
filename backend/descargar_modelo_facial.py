"""Descarga modelo oficial de MediaPipe (sin fotos ni datos del usuario)."""
from pathlib import Path
import requests
URL='https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task'
p=Path(__file__).resolve().parent/'models'/'face_landmarker.task';p.parent.mkdir(parents=True,exist_ok=True)
if p.exists() and p.stat().st_size>1000000:
    print('Ya está descargado:',p)
else:
    print('Descargando modelo oficial de Google MediaPipe...')
    with requests.get(URL,stream=True,timeout=120) as r:
        r.raise_for_status()
        with p.open('wb') as out:
            for chunk in r.iter_content(1024*1024):
                if chunk:out.write(chunk)
    if p.stat().st_size<1000000:
        p.unlink(missing_ok=True)
        raise RuntimeError('El archivo descargado no parece válido.')
    print('Modelo listo:',p,'Tamaño MB:',round(p.stat().st_size/1e6,1))
