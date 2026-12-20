
import cv2
import numpy as np
from PIL import Image, ImageOps

DETECTOR = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def preparar_foto(archivo):
    # Corrige la orientación de fotografías de celulares.
    imagen = Image.open(archivo)
    imagen = ImageOps.exif_transpose(imagen)
    return imagen.convert("RGB")


def recortar_rostro(imagen_pil, margen=0.30):
    imagen = np.asarray(imagen_pil.convert("RGB"))
    alto, ancho = imagen.shape[:2]

    gris = cv2.cvtColor(imagen, cv2.COLOR_RGB2GRAY)

    rostros = DETECTOR.detectMultiScale(
        gris,
        scaleFactor=1.08,
        minNeighbors=6,
        minSize=(50, 50)
    )

    if len(rostros) == 0:
        return None, "No se detectó un rostro."

    if len(rostros) > 1:
        return None, "Se detectaron varios rostros."

    x, y, w, h = map(int, rostros[0])

    # Centro del rostro y recuadro cuadrado con margen.
    centro_x = x + w / 2
    centro_y = y + h / 2
    lado = int(max(w, h) * (1 + 2 * margen))

    # Crear un recorte cuadrado sin deformar la imagen.
    mitad = lado / 2
    izquierda = int(round(centro_x - mitad))
    arriba = int(round(centro_y - mitad))
    derecha = izquierda + lado
    abajo = arriba + lado

    # Añadir bordes cuando el rostro está cerca
    # del borde de la fotografía.
    pad_izq = max(0, -izquierda)
    pad_sup = max(0, -arriba)
    pad_der = max(0, derecha - ancho)
    pad_inf = max(0, abajo - alto)

    imagen_extendida = cv2.copyMakeBorder(
        imagen,
        pad_sup, pad_inf, pad_izq, pad_der,
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0)
    )

    izquierda += pad_izq
    derecha += pad_izq
    arriba += pad_sup
    abajo += pad_sup

    recorte = imagen_extendida[
        arriba:abajo,
        izquierda:derecha
    ]

    if recorte.size == 0:
        return None, "El recorte quedó vacío."

    return Image.fromarray(recorte), "Rostro recortado."
