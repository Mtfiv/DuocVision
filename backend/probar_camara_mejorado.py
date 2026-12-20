"""DUOC Vision v5: un único análisis local de imagen, cara, accesorios y clasificador opcional."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from face_utils import normalize_photo, inspect_face, to_tensor, MODEL_FILE
from panel_entrenamiento import render_training_panel

st.set_page_config(page_title="DUOC Vision | Análisis integrado", page_icon="🧠", layout="wide")
st.markdown('''<style>
.stApp{background:linear-gradient(125deg,#071626,#122647 55%,#07515a);color:#ecfaff}
.block-container{max-width:1260px;padding-top:1.6rem}
[data-testid="stSidebar"]{background:#0c223a}
[data-testid="stMetric"]{background:#153252;border:1px solid #2b5c7c;border-radius:15px;padding:12px}
.stButton>button[kind="primary"]{background:linear-gradient(100deg,#2ee6c7,#48b8ff);color:#082a3b;font-weight:800;border:0;border-radius:12px}
.hero{padding:23px 27px;border-radius:20px;background:linear-gradient(108deg,#175487,#0c797b);margin-bottom:18px}
</style>''', unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>🧠 DUOC Vision · Análisis integrado</h1><p>Una fotografía, un análisis: calidad, rostro, expresiones, orientación y accesorios.</p></div>', unsafe_allow_html=True)
ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"

@st.cache_resource(show_spinner="Cargando modelo de accesorios por primera vez…")
def get_accessory_model():
    from accesorios import load_accessory_model
    return load_accessory_model()

@st.cache_resource(show_spinner="Cargando clasificador experimental…")
def get_classifier(path):
    import tensorflow as tf
    return tf.keras.models.load_model(path, compile=False)

@st.cache_data
def read_labels(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, dict) and all(str(i) in raw for i in range(len(raw))):
        return [str(raw[str(i)]) for i in range(len(raw))]
    raise ValueError("El archivo de etiquetas debe ser una lista o un diccionario por índice")

def quality_checks(photo, info):
    grey = np.asarray(photo.convert("L"))
    lum = float(grey.mean())
    dark = float(np.mean(grey < 25) * 100)
    bright = float(np.mean(grey > 245) * 100)
    sharp = float(info["quality"]["sharpness"])
    issues = []
    if min(photo.size) < 400: issues.append("Resolución baja: usa una imagen más grande.")
    if lum < 70 or dark > 35: issues.append("Fotografía oscura: mejora la iluminación frontal.")
    if lum > 205 or bright > 18: issues.append("Fotografía demasiado iluminada o con zonas sobreexpuestas.")
    if sharp < 55: issues.append("Posible desenfoque: estabiliza la cámara y toma otra foto.")
    if info.get("warning"): issues.append(str(info["warning"]))
    if info["count"] == 1 and info.get("box"):
        x1,y1,x2,y2 = info["box"]
        if x1 < 0 or y1 < 0 or x2 > photo.width or y2 > photo.height:
            issues.append("Parte del recorte queda fuera de la fotografía; procura encuadrar el rostro completo.")
    return {"lum":lum,"dark":dark,"bright":bright,"sharp":sharp,"issues":issues}

with st.sidebar:
    st.header("⚙️ Configuración")
    enable_accessories = st.toggle("Analizar accesorios con CLIP", value=True,
        help="En la primera ejecución descarga el modelo y puede consumir memoria/CPU.")
    enable_classifier = st.toggle("Incluir clasificador experimental existente", value=False)
    model_path = None
    if enable_classifier:
        choices = [p for p in (ART / "modelo_mejorado_128_rgb.keras", ART / "modelo_128_rgb.keras") if p.exists()]
        if choices:
            model_path = st.selectbox("Modelo existente", choices, format_func=lambda p:p.name)
            st.caption("La predicción del modelo no recibe las puntuaciones de accesorios.")
        else:
            st.warning("No se encontró un modelo de clasificación en artifacts.")
    st.caption("Las fotos se procesan en memoria y no se guardan automáticamente. Los modelos externos pueden descargarse en disco.")

camera_tab, train_tab = st.tabs(["📷 Fotografía", "📊 Entrenamiento"])
with train_tab:
    render_training_panel(ART)
with camera_tab:
    if not MODEL_FILE.exists():
        st.error("No se encontró models/face_landmarker.task. Ejecuta descargar_modelo_facial.py desde backend.")
        st.stop()
    origin = st.radio("Origen", ["📷 Cámara del PC", "🖼️ Imagen JPG/PNG"], horizontal=True)
    upload = st.camera_input("Tomar fotografía") if origin.startswith("📷") else st.file_uploader("Seleccionar fotografía", type=["jpg","jpeg","png"])
    if upload is None:
        st.info("Toma una foto o selecciona una imagen para activar el análisis.")
        st.stop()
    payload = upload.getvalue()
    digest = hashlib.sha256(payload).hexdigest()
    try:
        photo = normalize_photo(Image.open(upload))
    except Exception as exc:
        st.error(f"No se pudo abrir la imagen: {exc}")
        st.stop()
    st.image(photo, caption="Vista previa · orientación del celular corregida", width=360)
    st.caption("El botón ejecutará todos los módulos que estén habilitados.")
    settings_key = (digest, bool(enable_accessories), str(model_path) if enable_classifier else None)
    if st.button("✨ Analizar fotografía", type="primary", use_container_width=True):
        try:
            with st.spinner("Evaluando calidad, facciones y pose…"):
                info = inspect_face(photo)
                q = quality_checks(photo, info)
            accessory_results = None
            accessory_error = None
            if enable_accessories:
                try:
                    from accesorios import analyze_accessories
                    with st.spinner("Analizando accesorios con CLIP…"):
                        accessory_model, processor = get_accessory_model()
                        accessory_results = analyze_accessories(photo, accessory_model, processor)
                except Exception as exc:
                    accessory_error = str(exc)
            classification = None
            classification_error = None
            if enable_classifier and model_path and info["count"] == 1:
                try:
                    label_name = "labels_mejorado.json" if model_path.name.startswith("modelo_mejorado") else "labels.json"
                    labels = read_labels(str(ART / label_name))
                    model = get_classifier(str(model_path))
                    if tuple(model.input_shape[1:]) != (128,128,3) or model.output_shape[-1] != len(labels):
                        raise ValueError("La forma de entrada o cantidad de etiquetas no coincide.")
                    # Mantener imagen completa con el modelo original. El mejorado puede requerir
                    # preprocesamiento distinto: no se presupone equivalencia con MediaPipe.
                    processed = photo.resize((128,128), Image.Resampling.BILINEAR)
                    with st.spinner("Consultando clasificador experimental…"):
                        probabilities = model.predict(to_tensor(processed), verbose=0)[0]
                    ix = np.argsort(probabilities)[::-1][:5]
                    classification = [{"Clase":labels[int(i)], "Softmax %":round(float(probabilities[i])*100,2)} for i in ix]
                except Exception as exc:
                    classification_error = str(exc)
            st.session_state["v5_analysis"] = dict(key=settings_key, info=info, quality=q,
                accessories=accessory_results, accessory_error=accessory_error,
                classification=classification, classification_error=classification_error)
        except Exception as exc:
            st.error(f"No fue posible analizar la fotografía: {exc}")
    result = st.session_state.get("v5_analysis")
    if not result or result["key"] != settings_key:
        st.stop()
    info = result["info"]
    q = result["quality"]
    st.divider()
    st.header("Resultados del análisis")
    st.subheader("01 · Calidad de la fotografía")
    a,b,c,d = st.columns(4)
    a.metric("Rostros", info["count"])
    b.metric("Luz media", f'{q["lum"]:.0f}/255')
    c.metric("Nitidez", f'{q["sharp"]:.0f}')
    d.metric("Resolución", f"{photo.width} × {photo.height}")
    st.caption(f'Zonas oscuras: {q["dark"]:.1f}% · Zonas sobreexpuestas: {q["bright"]:.1f}%')
    if q["issues"]:
        for issue in q["issues"]: st.warning(issue)
    else:
        st.success("No se encontraron problemas evidentes de calidad con estas comprobaciones.")
    st.subheader("02 · Recorte y geometría facial")
    if info["count"] == 1:
        left,right = st.columns([1.5,1])
        with left: st.image(info["annotated"],caption="Puntos faciales y área de recorte",use_container_width=True)
        with right: st.image(info["crop"],caption="Rostro recortado a 128 × 128",width=245)
        st.caption("Revisa visualmente frente, ojos, nariz, boca y mentón. El detector puede equivocarse con oclusiones grandes.")
        st.subheader("03 · Expresiones y orientación (estimaciones)")
        movement = info.get("metrics",{})
        if movement:
            st.bar_chart(pd.DataFrame({"Movimiento":list(movement),"Valor":list(movement.values())}).set_index("Movimiento"))
        pose = info.get("pose") or {}
        p1,p2 = st.columns(2)
        p1.metric("Inclinación 2D", f'{pose.get("tilt_degrees","—")}°')
        p2.metric("Indicador de giro", str(pose.get("yaw_proxy","—")))
        st.caption("Los coeficientes describen movimientos aparentes, no emociones. La orientación no es un ángulo 3D calibrado.")
    else:
        st.info("Sin un único rostro visible, no se calculan expresiones ni recorte fiable.")
    st.subheader("04 · Accesorios (componente independiente)")
    if result["accessory_error"]:
        st.error("No pudo ejecutarse CLIP: " + result["accessory_error"])
    elif result["accessories"] is not None:
        st.dataframe(pd.DataFrame(result["accessories"]),use_container_width=True,hide_index=True)
        st.caption("Puntuaciones relativas de CLIP entre dos descripciones; no son probabilidades calibradas de que haya un accesorio. Revisar visualmente.")
    else:
        st.info("Detector de accesorios desactivado.")
    if enable_classifier:
        st.subheader("05 · Clasificador experimental existente")
        if result["classification_error"]: st.error(result["classification_error"])
        elif result["classification"] is not None:
            st.dataframe(pd.DataFrame(result["classification"]),hide_index=True,use_container_width=True)
            st.warning("El modelo produce clases probables, no una identidad o parecido confirmado. Las puntuaciones de accesorios no se mezclaron con la clasificación.")
        else: st.info("No se ejecutó el clasificador: falta un modelo o exactamente un rostro.")
