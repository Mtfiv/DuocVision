
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json
from pathlib import Path

st.set_page_config(
    page_title="Reconocimiento Facial DUOC",
    page_icon="📷",
    layout="centered"
)

st.title("Reconocimiento Facial DUOC")
st.write("Prueba el modelo utilizando tu cámara o una fotografía.")

# Buscar el modelo entrenado.
carpeta_modelos = Path("artifacts")
archivos_modelo = list(carpeta_modelos.rglob("*.keras"))

if not archivos_modelo:
    st.error("No se encontró un modelo .keras en la carpeta artifacts.")
    st.stop()

ruta_modelo = archivos_modelo[0]

@st.cache_resource
def cargar_modelo(ruta):
    return tf.keras.models.load_model(ruta)

modelo = cargar_modelo(str(ruta_modelo))

# Buscar etiquetas guardadas.
archivos_etiquetas = list(carpeta_modelos.rglob("*labels*.json"))

if not archivos_etiquetas:
    st.error("No se encontró el archivo de etiquetas JSON.")
    st.stop()

with open(archivos_etiquetas[0], "r", encoding="utf-8") as archivo:
    etiquetas = json.load(archivo)

st.success(f"Modelo cargado: {ruta_modelo.name}")

opcion = st.radio(
    "Selecciona cómo quieres probar:",
    ["Usar cámara", "Subir fotografía"]
)

imagen = None

if opcion == "Usar cámara":
    imagen = st.camera_input("Tomar fotografía")
else:
    imagen = st.file_uploader(
        "Selecciona una fotografía",
        type=["jpg", "jpeg", "png"]
    )

if imagen is not None:
    foto = Image.open(imagen).convert("RGB")
    st.image(foto, caption="Fotografía seleccionada", width=300)

    # Obtener tamaño de entrada del modelo.
    _, alto, ancho, canales = modelo.input_shape

    if canales == 1:
        foto_procesada = foto.convert("L")
    else:
        foto_procesada = foto

    foto_procesada = foto_procesada.resize((ancho, alto))

    matriz = np.asarray(foto_procesada, dtype=np.float32) / 255.0

    if canales == 1:
        matriz = matriz[..., np.newaxis]

    matriz = np.expand_dims(matriz, axis=0)

    if st.button("Analizar fotografía"):
        probabilidades = modelo.predict(matriz, verbose=0)[0]

        indice = int(np.argmax(probabilidades))
        confianza = float(probabilidades[indice]) * 100

        if isinstance(etiquetas, list):
            nombre = etiquetas[indice]
        elif isinstance(etiquetas, dict):
            nombre = etiquetas.get(str(indice), "Desconocido")
        else:
            nombre = "Desconocido"

        st.subheader("Resultado")
        st.write(f"Coincidencia más probable: {nombre}")
        st.write(f"Puntuación del modelo: {confianza:.2f}%")

        st.warning(
            "Resultado experimental. La puntuación Softmax "
            "no es una probabilidad calibrada de identidad. "
            "El rechazo de personas desconocidas aún no está validado."
        )
