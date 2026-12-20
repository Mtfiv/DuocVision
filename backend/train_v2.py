"""
Reentrenamiento v2 - duocVision.
Recorte facial con MediaPipe + aumento de datos + comparacion CNN propia vs MobileNetV2.
Seleccion del modelo con VALIDACION; el TEST se reporta una sola vez al final.
No sobrescribe el modelo actual: guarda artifacts/modelo_128_rgb_v2.keras

Uso:  python train_v2.py --data RUTA/data/images
"""
import argparse, json, os, random
from pathlib import Path
import numpy as np
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
from PIL import Image, ImageOps
import tensorflow as tf
from tensorflow.keras import layers, regularizers
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.keras.utils.set_random_seed(SEED)
HERE = Path(__file__).resolve().parent


def center_square(img, size=128):
    img = ImageOps.exif_transpose(img).convert('RGB')
    s = min(img.size)
    l, t = (img.width - s) // 2, (img.height - s) // 2
    return img.crop((l, t, l + s, t + s)).resize((size, size), Image.Resampling.LANCZOS)


def load_dataset(root, cache):
    root = Path(root)
    ids = sorted(d.name for d in root.iterdir() if d.is_dir())
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z['ids']) == ids:
            print('Usando recortes en cache:', cache)
            return ids, z['X'], z['y'], int(z['detected'])
    from face_utils import inspect_face
    X, y, detected = [], [], 0
    for i, d in enumerate(ids):
        for f in sorted((root / d).iterdir()):
            if f.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
                continue
            img = ImageOps.exif_transpose(Image.open(f)).convert('RGB')
            try:
                r = inspect_face(img)
                crop = r['crop'] if r['count'] == 1 and r['crop'] is not None else None
            except Exception as e:
                print('Fallo deteccion', f.name, e); crop = None
            if crop is not None:
                detected += 1
            else:
                crop = center_square(img)
            X.append(np.asarray(crop.convert('RGB').resize((128, 128)), dtype=np.uint8)); y.append(i)
        print(f'  {d}: ok', flush=True)
    X, y = np.stack(X), np.array(y)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, ids=np.array(ids), X=X, y=y, detected=detected)
    return ids, X, y, detected


def augmentation():
    return tf.keras.Sequential([
        layers.RandomFlip('horizontal'), layers.RandomRotation(0.06),
        layers.RandomTranslation(0.07, 0.07), layers.RandomZoom(0.1),
        layers.RandomContrast(0.15), layers.RandomBrightness(0.15, value_range=(0, 1)),
    ], name='aug_solo_train')


def build_cnn(n):
    inp = layers.Input((128, 128, 3))          # entrada [0,1], igual que la API
    x = augmentation()(inp)
    for f in (32, 64, 96, 128):
        x = layers.Conv2D(f, 3, padding='same', use_bias=False)(x)
        x = layers.BatchNormalization()(x); x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.4)(x)
    return tf.keras.Model(inp, layers.Dense(n, activation='softmax')(x), name='cnn_propia')


def build_mobilenet(n):
    base = tf.keras.applications.MobileNetV2((128, 128, 3), include_top=False, weights='imagenet')
    base.trainable = False
    inp = layers.Input((128, 128, 3))          # entrada [0,1], igual que la API
    x = augmentation()(inp)
    x = layers.Rescaling(2.0, offset=-1.0)(x)   # [0,1] -> [-1,1] que espera MobileNetV2
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    return tf.keras.Model(inp, layers.Dense(n, activation='softmax')(x), name='mobilenetv2'), base


def compile_model(m, lr):
    m.compile(optimizer=tf.keras.optimizers.Adam(lr),
              loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
              metrics=['accuracy'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', default=str(HERE / 'artifacts'))
    ap.add_argument('--cache', default=str(HERE.parent.parent / 'cache' / 'crops.npz'))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    ids, Xu8, y, detected = load_dataset(a.data, Path(a.cache))
    n = len(ids); X = Xu8.astype(np.float32) / 255.0
    print(f'Fotos: {len(y)}  Clases: {n}  Rostro detectado: {detected}/{len(y)}')
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, test_size=.30, stratify=y, random_state=SEED)
    va, te = train_test_split(rest, test_size=.5, stratify=y[rest], random_state=SEED)
    Y = tf.keras.utils.to_categorical(y, n)
    es = lambda: tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=15, restore_best_weights=True, mode='max')
    rl = lambda: tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=.5, patience=5, min_lr=1e-6)

    results, hist = {}, {}
    # --- A) CNN propia
    m = build_cnn(n); compile_model(m, 1e-3)
    h = m.fit(X[tr], Y[tr], validation_data=(X[va], Y[va]), epochs=120, batch_size=16, callbacks=[es(), rl()], verbose=2)
    results['cnn_propia'] = (m, h.history)
    # --- B) MobileNetV2: cabeza congelada y luego ajuste fino
    m2, base = build_mobilenet(n); compile_model(m2, 1e-3)
    h1 = m2.fit(X[tr], Y[tr], validation_data=(X[va], Y[va]), epochs=40, batch_size=16, callbacks=[es(), rl()], verbose=2)
    base.trainable = True
    for l in base.layers[:-30]:
        l.trainable = False
    compile_model(m2, 1e-4)
    h2 = m2.fit(X[tr], Y[tr], validation_data=(X[va], Y[va]), epochs=40, batch_size=16, callbacks=[es(), rl()], verbose=2)
    hh = {k: h1.history[k] + h2.history[k] for k in h1.history}
    results['mobilenetv2'] = (m2, hh)

    rows = {}
    for k, (mm, _) in results.items():
        p = mm.predict(X[va], verbose=0).argmax(1)
        rows[k] = {'val_accuracy': float(accuracy_score(y[va], p)),
                   'val_f1_macro': float(f1_score(y[va], p, average='macro', zero_division=0))}
        print('VALIDACION', k, rows[k])
    best = max(rows, key=lambda k: (rows[k]['val_accuracy'], rows[k]['val_f1_macro']))
    model, history = results[best]
    print('Modelo elegido por validacion:', best)

    # --- TEST (una sola vez)
    probs = model.predict(X[te], verbose=0); pred = probs.argmax(1)
    names = json.loads((out / 'labels.json').read_text(encoding='utf-8')) if (out / 'labels.json').exists() else ids
    rep = classification_report(y[te], pred, labels=list(range(n)), target_names=names, output_dict=True, zero_division=0)
    summary = {'modelo_elegido': best, 'comparacion_validacion': rows,
               'test_accuracy': float(accuracy_score(y[te], pred)),
               'test_f1_macro': float(f1_score(y[te], pred, average='macro', zero_division=0)),
               'train': len(tr), 'val': len(va), 'test': len(te),
               'rostro_detectado': detected, 'total_fotos': int(len(y)), 'seed': SEED}
    pv = results[best][0].predict(X[va], verbose=0)
    ok = pv.argmax(1) == y[va]
    summary['confianza_val_aciertos'] = [round(float(v), 3) for v in np.sort(pv.max(1)[ok])]
    summary['confianza_val_errores'] = [round(float(v), 3) for v in np.sort(pv.max(1)[~ok])]
    model.save(out / 'modelo_128_rgb_v2.keras')
    (out / 'v2_resumen.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    (out / 'v2_test_report.json').write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding='utf-8')
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for axis, key in zip(ax, ['accuracy', 'loss']):
        axis.plot(history[key], label='Entrenamiento'); axis.plot(history['val_' + key], label='Validación')
        axis.set_title(f'{best} · {key}'); axis.set_xlabel('Época'); axis.legend()
    fig.tight_layout(); fig.savefig(out / 'v2_curvas.png', dpi=140); plt.close(fig)
    cm = confusion_matrix(y[te], pred, labels=list(range(n)))
    fig, ax = plt.subplots(figsize=(10, 9)); ax.imshow(cm, cmap='Blues')
    ax.set_title(f'Test · {best}'); ax.set_xlabel('Predicción'); ax.set_ylabel('Real')
    fig.tight_layout(); fig.savefig(out / 'v2_confusion.png', dpi=140); plt.close(fig)
    print('TEST accuracy: %.3f  F1 macro: %.3f' % (summary['test_accuracy'], summary['test_f1_macro']))


if __name__ == '__main__':
    main()
