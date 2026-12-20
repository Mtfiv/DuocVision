"""MediaPipe Face Landmarker: diagnóstico de una foto, sin reconocimiento de identidad."""
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageOps, ImageDraw

import threading
MODEL_FILE = Path(__file__).resolve().parent / 'models' / 'face_landmarker.task'
_LANDMARKER = None
_LANDMARKER_LOCK = threading.Lock()

def _get_landmarker():
    global _LANDMARKER
    if _LANDMARKER is None:
        import mediapipe as mp
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_FILE)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=3, output_face_blendshapes=True, output_facial_transformation_matrixes=False,
            min_face_detection_confidence=.55, min_face_presence_confidence=.55)
        _LANDMARKER = mp.tasks.vision.FaceLandmarker.create_from_options(options)
    return _LANDMARKER

def normalize_photo(img):
    return ImageOps.exif_transpose(img).convert('RGB')

def quality(img):
    a = np.asarray(normalize_photo(img)); g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
    return {'brightness':round(float(g.mean()),1),'sharpness':round(float(cv2.Laplacian(g,cv2.CV_64F).var()),1), 'width':img.width,'height':img.height}

def inspect_face(img, crop_size=128):
    """Return image analysis, robust square padded crop, landmarks overlay. No saved photos."""
    if not MODEL_FILE.exists():
        raise FileNotFoundError('Falta models/face_landmarker.task. Ejecuta descargar_modelo_facial.py')
    try:
        import mediapipe as mp
    except ImportError as e:
        raise RuntimeError('Falta MediaPipe: uv pip install --python .venv\\Scripts\\python.exe mediapipe') from e
    src=normalize_photo(img); a=np.asarray(src)
    # Downscale for landmark inference, normalized landmarks map to original coordinates.
    f=min(1., 1024/max(src.size)); small=cv2.resize(a,None,fx=f,fy=f) if f<1 else a
    with _LANDMARKER_LOCK:
        detection = _get_landmarker().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small)))
    result={'count':len(detection.face_landmarks),'crop':None,'annotated':src.copy(),'box':None,'blend':{},'pose':None,'quality':quality(src),'warning':None, 'metrics':{}}
    if result['count']!=1:
        result['warning']='No se encontró un rostro completo' if result['count']==0 else 'Hay varios rostros; usa una foto individual.'
        return result
    marks=detection.face_landmarks[0]; xs=np.array([p.x for p in marks])*src.width;ys=np.array([p.y for p in marks])*src.height
    # Quantile limits mitigate outlier landmarks; include entire face with generous margins.
    left,right=np.percentile(xs,[1,99]); top,bottom=np.percentile(ys,[1,99]);face_w=max(1,right-left);face_h=max(1,bottom-top)
    cx=(left+right)/2;cy=(top+bottom)/2
    side=max(face_w*1.6,face_h*1.42)
    box=(int(round(cx-side/2)),int(round(cy-side/2)),int(round(cx+side/2)),int(round(cy+side/2)))
    # Pad with neutral gray rather than shrink or shift/clip the intended face box.
    l,t,r,b=box; padl=max(0,-l);padt=max(0,-t);padr=max(0,r-src.width);padb=max(0,b-src.height)
    expanded=cv2.copyMakeBorder(a,padt,padb,padl,padr,cv2.BORDER_CONSTANT,value=(96,96,96))
    crop=Image.fromarray(expanded[t+padt:b+padt,l+padl:r+padl]).resize((crop_size,crop_size),Image.Resampling.LANCZOS)
    result['crop']=crop;result['box']=box
    d=ImageDraw.Draw(result['annotated']);linew=max(3,src.width//220)
    d.rectangle((max(0,l),max(0,t),min(src.width-1,r),min(src.height-1,b)),outline='#23E0D8',width=linew)
    step=max(1,len(marks)//160)
    for point in marks[::step]:
        x=int(point.x*src.width);y=int(point.y*src.height)
        if 0<=x<src.width and 0<=y<src.height: d.ellipse((x-2,y-2,x+2,y+2),fill='#ffcc70')
    blends={c.category_name:float(c.score) for c in detection.face_blendshapes[0]} if detection.face_blendshapes else {}
    result['blend']=blends
    def avg(*keys):return sum(blends.get(k,0.) for k in keys)/len(keys)
    result['metrics']={'Sonrisa':avg('mouthSmileLeft','mouthSmileRight'),
        'Apertura de boca':blends.get('jawOpen',0.),
        'Parpadeo':avg('eyeBlinkLeft','eyeBlinkRight'),
        'Elevación de cejas':avg('browOuterUpLeft','browOuterUpRight'),
        'Labios fruncidos':blends.get('mouthPucker',0.)}
    # Face alignment geometry (2D proxy, not accurate yaw/pitch). Landmark 1 nose, 33 and 263 eyes.
    eyes=[marks[33],marks[263]];nose=marks[1]
    midpoint=(eyes[0].x+eyes[1].x)/2;eye_dist=abs(eyes[0].x-eyes[1].x)
    yaw_proxy=abs(nose.x-midpoint)/max(eye_dist,1e-5)
    tilt_degrees=float(np.degrees(np.arctan2((eyes[1].y-eyes[0].y)*src.height,(eyes[1].x-eyes[0].x)*src.width)))
    result['pose']={'tilt_degrees':round(tilt_degrees,1),'yaw_proxy':round(float(yaw_proxy),2)}
    if 5.0 <= abs(tilt_degrees) <= 28.0:
        # Enderezar suavemente el rostro usando la linea de ojos para mejorar el escaneo
        result['crop'] = result['crop'].rotate(tilt_degrees, resample=Image.Resampling.BICUBIC, fillcolor=(96,96,96))
    if yaw_proxy>.33 or abs(tilt_degrees)>20:
        result['warning']='Rostro posiblemente inclinado o girado: prueba una foto más frontal.'
    return result

def to_tensor(img):
    return np.asarray(img.convert('RGB'),dtype=np.float32)[None,...]/255.
