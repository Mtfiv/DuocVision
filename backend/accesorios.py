"""Clasificador experimental de presencia de accesorios con CLIP zero-shot.
No identifica personas. Las puntuaciones son relativas a cada par de textos, no probabilidades calibradas.
El modelo se descarga al ejecutarlo por primera vez (~600 MB más dependencias).
"""
from PIL import Image

MODEL_ID = 'openai/clip-vit-base-patch32'
PAIRS = {
    'Lentes': ('a photo of a person wearing eyeglasses', 'a photo of a person without eyeglasses'),
    'Gorro o sombrero': ('a photo of a person wearing a hat or beanie', 'a photo of a person without a hat or beanie'),
    'Bufanda o cuello tubular': ('a photo of a person wearing a scarf or neck gaiter', 'a photo of a person with no scarf or neck gaiter'),
    'Mascarilla': ('a photo of a person wearing a medical face mask', 'a photo of a person without a medical face mask'),
    'Audífonos': ('a photo of a person wearing over-ear headphones', 'a photo of a person without headphones'),
    'Micrófono de diadema': ('a photo of a person wearing a headset microphone', 'a photo of a person without a headset microphone'),
}

def load_accessory_model():
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(MODEL_ID)
    model.eval()
    processor = CLIPProcessor.from_pretrained(MODEL_ID)
    return model, processor


def analyze_accessories(photo: Image.Image, model, processor):
    import torch
    result=[]
    image = photo.convert('RGB')
    for name, (yes, no) in PAIRS.items():
        inputs = processor(text=[yes, no], images=image, return_tensors='pt', padding=True)
        with torch.inference_mode():
            logits = model(**inputs).logits_per_image[0]
            relative=float(logits.softmax(dim=0)[0])
        result.append({'Accesorio':name,'Puntuación relativa':round(relative*100,1),
                       'Indicio':'Posible' if relative>=.70 else 'Incierto / no evidente'})
    return result
