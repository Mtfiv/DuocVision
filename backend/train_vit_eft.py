"""
Evaluación Final Transversal (EFT) - AVY1103 Deep Learning - DUOC UC
Entrenamiento y Fine-Tuning de Vision Transformer (ViT) sobre el dataset facial (30 clases, 300 fotos)
con exactamente el mismo split estratificado (seed=42, 210 train / 45 val / 45 test) que EP2/v2,
para una comparación justa y rigurosa frente a CNN propia y MobileNetV2.
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import ViTForImageClassification, ViTImageProcessor
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
HERE = Path(__file__).resolve().parent


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def center_square(img: Image.Image, size: int = 224) -> Image.Image:
    img = ImageOps.exif_transpose(img).convert("RGB")
    side = min(img.size)
    left = (img.width - side) // 2
    top = (img.height - side) // 2
    return img.crop((left, top, left + side, top + side)).resize(
        (size, size), Image.Resampling.LANCZOS
    )


def load_face_crops_224(data_root: Path, cache_path: Path):
    """Carga recortes faciales 224x224 usando MediaPipe Face Landmarker (con respaldo de recorte central)."""
    ids = sorted(d.name for d in data_root.iterdir() if d.is_dir())
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=True)
        if list(cached["ids"]) == ids:
            print(f"[EFT-ViT] Usando recortes 224x224 en caché: {cache_path}")
            return ids, cached["X"], cached["y"], int(cached["detected"])

    import cv2
    from face_utils import _get_landmarker, _LANDMARKER_LOCK, normalize_photo
    import mediapipe as mp

    images_list, labels_list = [], []
    faces_detected = 0

    for class_idx, folder_name in enumerate(ids):
        for img_file in sorted((data_root / folder_name).iterdir()):
            if img_file.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            src = normalize_photo(Image.open(img_file))
            arr = np.asarray(src)
            scale = min(1.0, 1024 / max(src.size))
            small = cv2.resize(arr, None, fx=scale, fy=scale) if scale < 1 else arr
            crop_224 = None
            try:
                with _LANDMARKER_LOCK:
                    det = _get_landmarker().detect(
                        mp.Image(
                            image_format=mp.ImageFormat.SRGB,
                            data=np.ascontiguousarray(small),
                        )
                    )
                if len(det.face_landmarks) == 1:
                    marks = det.face_landmarks[0]
                    xs = np.array([p.x for p in marks]) * src.width
                    ys = np.array([p.y for p in marks]) * src.height
                    left, right = np.percentile(xs, [1, 99])
                    top, bottom = np.percentile(ys, [1, 99])
                    cx, cy = (left + right) / 2, (top + bottom) / 2
                    side = max((right - left) * 1.6, (bottom - top) * 1.42)
                    l = int(round(cx - side / 2))
                    t = int(round(cy - side / 2))
                    r = int(round(cx + side / 2))
                    b = int(round(cy + side / 2))
                    padl, padt = max(0, -l), max(0, -t)
                    padr, padb = max(0, r - src.width), max(0, b - src.height)
                    expanded = cv2.copyMakeBorder(
                        arr, padt, padb, padl, padr, cv2.BORDER_CONSTANT, value=(96, 96, 96)
                    )
                    crop_224 = Image.fromarray(
                        expanded[t + padt : b + padt, l + padl : r + padl]
                    ).resize((224, 224), Image.Resampling.LANCZOS)
                    faces_detected += 1
            except Exception as exc:
                print(f"  [Aviso] Fallo detección en {img_file.name}: {exc}")

            if crop_224 is None:
                crop_224 = center_square(src, 224)

            images_list.append(np.asarray(crop_224, dtype=np.uint8))
            labels_list.append(class_idx)
        print(f"  [Dataset 224x224] {folder_name}: procesado", flush=True)

    X_arr = np.stack(images_list)
    y_arr = np.array(labels_list, dtype=np.int64)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path, ids=np.array(ids), X=X_arr, y=y_arr, detected=faces_detected
    )
    return ids, X_arr, y_arr, faces_detected


class FacialViTDataset(Dataset):
    def __init__(self, images_uint8: np.ndarray, labels: np.ndarray, transform):
        self.images = images_uint8
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        pil_img = Image.fromarray(self.images[idx])
        return self.transform(pil_img), int(self.labels[idx])


@torch.no_grad()
def evaluate_model(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets, all_probs = [], [], []
    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)
        outputs = model(pixel_values=batch_x)
        logits = outputs.logits
        loss = criterion(logits, batch_y)
        total_loss += loss.item() * batch_y.size(0)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        preds = probs.argmax(axis=1)
        all_probs.append(probs)
        all_preds.append(preds)
        all_targets.append(batch_y.cpu().numpy())

    all_probs = np.concatenate(all_probs, axis=0)
    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    avg_loss = total_loss / len(all_targets)
    acc = float(accuracy_score(all_targets, all_preds))
    f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    return avg_loss, acc, f1, all_probs, all_preds, all_targets


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)
        optimizer.zero_grad()
        outputs = model(pixel_values=batch_x)
        loss = criterion(outputs.logits, batch_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * batch_y.size(0)
        preds = outputs.logits.argmax(dim=-1)
        correct += int((preds == batch_y).sum().item())
        total += batch_y.size(0)
    return total_loss / total, correct / total


def calibrate_threshold(val_probs: np.ndarray, val_targets: np.ndarray):
    max_probs = val_probs.max(axis=1)
    is_correct = val_probs.argmax(axis=1) == val_targets
    best_thr = 0.50
    best_score = -1.0
    for thr in np.arange(0.25, 0.86, 0.05):
        acc_accepted = int((is_correct & (max_probs >= thr)).sum())
        err_accepted = int(((~is_correct) & (max_probs >= thr)).sum())
        # Balancear aceptar aciertos y rechazar errores
        score = acc_accepted - 2.0 * err_accepted
        if score > best_score:
            best_score = score
            best_thr = float(round(thr, 2))
    return best_thr, max_probs[is_correct], max_probs[~is_correct]


def benchmark_keras_models(artifacts_dir: Path, test_images_128: np.ndarray):
    """Mide tiempo real de inferencia (ms/imagen) de los modelos Keras previos en este mismo hardware."""
    import tensorflow as tf

    results = {}
    sample = (test_images_128[:15].astype(np.float32) / 255.0)
    for key, fname in [
        ("cnn_ep2", "modelo_128_rgb.keras"),
        ("mobilenetv2", "modelo_128_rgb_v2.keras"),
    ]:
        fpath = artifacts_dir / fname
        if not fpath.exists():
            continue
        m = tf.keras.models.load_model(fpath)
        # Warmup
        _ = m.predict(sample[:1], verbose=0)
        t0 = time.perf_counter()
        for i in range(len(sample)):
            _ = m.predict(sample[i : i + 1], verbose=0)
        ms = ((time.perf_counter() - t0) / len(sample)) * 1000.0
        results[key] = {
            "params": int(m.count_params()),
            "size_mb": round(fpath.stat().st_size / (1024 * 1024), 2),
            "inference_ms": round(ms, 1),
        }
    return results


def generate_eft_charts(
    out_dir: Path,
    history: dict,
    phase1_epochs: int,
    comparison: dict,
    cm: np.ndarray,
    val_ok_conf: np.ndarray,
    val_err_conf: np.ndarray,
    threshold: float,
):
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#CCCCCC"})

    # 1. Curvas de entrenamiento y validación ViT (Accuracy & Loss)
    epochs = np.arange(1, len(history["train_acc"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].plot(epochs, [v * 100 for v in history["train_acc"]], "o-", color="#006CB5", label="Entrenamiento")
    axes[0].plot(epochs, [v * 100 for v in history["val_acc"]], "s-", color="#00A896", label="Validación")
    axes[0].axvline(phase1_epochs + 0.5, color="#FFB800", linestyle="--", linewidth=1.8, label="Inicio Fine-Tuning")
    axes[0].set_title("Vision Transformer (ViT) · Accuracy por Época", fontweight="bold")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(0, 105)
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="lower right")

    axes[1].plot(epochs, history["train_loss"], "o-", color="#006CB5", label="Entrenamiento")
    axes[1].plot(epochs, history["val_loss"], "s-", color="#D9534F", label="Validación")
    axes[1].axvline(phase1_epochs + 0.5, color="#FFB800", linestyle="--", linewidth=1.8, label="Inicio Fine-Tuning")
    axes[1].set_title("Vision Transformer (ViT) · Loss por Época", fontweight="bold")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Cross-Entropy Loss (Label Smoothing 0.1)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(out_dir / "eft_vit_curvas.png", dpi=160)
    plt.close(fig)

    # 2. Comparación de modelos: EP2 CNN vs MobileNetV2 vs ViT Fine-Tuned
    models_labels = [
        "CNN Propia\n(EP2 Base)",
        "MobileNetV2\n(Transfer + FT)",
        "ViT-Base (21k)\n(Solo Cabeza)",
        "ViT-Base (21k)\n(Fine-Tuned)",
    ]
    test_accs = [
        comparison["cnn_ep2"]["test_accuracy"] * 100,
        comparison["mobilenetv2"]["test_accuracy"] * 100,
        comparison["vit_frozen"]["test_accuracy"] * 100,
        comparison["vit_finetuned"]["test_accuracy"] * 100,
    ]
    test_f1s = [
        comparison["cnn_ep2"]["test_f1_macro"] * 100,
        comparison["mobilenetv2"]["test_f1_macro"] * 100,
        comparison["vit_frozen"]["test_f1_macro"] * 100,
        comparison["vit_finetuned"]["test_f1_macro"] * 100,
    ]

    x = np.arange(len(models_labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    b1 = ax.bar(x - w / 2, test_accs, w, label="Test Accuracy (%)", color="#006CB5", edgecolor="#071527")
    b2 = ax.bar(x + w / 2, test_f1s, w, label="Test F1-Macro (%)", color="#00A896", edgecolor="#071527")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(
            f"{h:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_ylabel("Porcentaje (%)")
    ax.set_title("Comparación en Conjunto de Test (n = 45, 30 clases, seed = 42)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models_labels)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / "eft_comparacion_modelos.png", dpi=160)
    plt.close(fig)

    # 3. Matriz de confusión 30x30 ViT en Test
    fig, ax = plt.subplots(figsize=(9.5, 8.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(
        f"Matriz de Confusión en Test · ViT Fine-Tuned (Accuracy: {comparison['vit_finetuned']['test_accuracy']*100:.1f}%)",
        fontweight="bold",
    )
    ax.set_xlabel("Clase Predicha (ID 0–29)")
    ax.set_ylabel("Clase Real (ID 0–29)")
    ax.set_xticks(np.arange(cm.shape[0]))
    ax.set_yticks(np.arange(cm.shape[0]))
    ax.tick_params(axis="both", labelsize=7.5)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] > 0:
                ax.text(
                    j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] >= cm.max() * 0.6 else "#071527",
                    fontsize=7, fontweight="bold"
                )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_dir / "eft_vit_confusion.png", dpi=160)
    plt.close(fig)

    # 4. Distribución de confianza en validación y umbral calibrado
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    bins = np.linspace(0, 1, 21)
    ax.hist(val_ok_conf, bins=bins, alpha=0.75, color="#00A896", label=f"Aciertos Val (n={len(val_ok_conf)})")
    if len(val_err_conf) > 0:
        ax.hist(val_err_conf, bins=bins, alpha=0.80, color="#D9534F", label=f"Errores Val (n={len(val_err_conf)})")
    ax.axvline(threshold, color="#FFB800", linestyle="--", linewidth=2.2, label=f"Umbral Calibrado = {threshold:.2f}")
    ax.set_title("Calibración de Umbral de Rechazo en Validación · ViT Fine-Tuned", fontweight="bold")
    ax.set_xlabel("Confianza Softmax Máxima")
    ax.set_ylabel("Cantidad de Imágenes")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "eft_vit_umbral.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default=str(Path(__file__).parent / "data" / "images"),
    )
    parser.add_argument("--out", default=str(HERE / "artifacts"))
    parser.add_argument(
        "--cache",
        default=str(Path(__file__).parent.parent / "cache" / "crops_224.npz"),
    )
    parser.add_argument("--model-name", default="google/vit-base-patch16-224-in21k")
    parser.add_argument("--epochs-head", type=int, default=10)
    parser.add_argument("--epochs-ft", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    set_seed(SEED)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[EFT-ViT] Dispositivo: {device} | Modelo: {args.model_name}")

    ids, X_u8, y_all, detected = load_face_crops_224(Path(args.data), Path(args.cache))
    num_classes = len(ids)
    print(f"[EFT-ViT] Fotos: {len(y_all)} | Clases: {num_classes} | Rostros MediaPipe: {detected}/{len(y_all)}")

    # Exactamente el mismo split estratificado que train_v2.py (seed=42)
    indices = np.arange(len(y_all))
    tr_idx, rest_idx = train_test_split(indices, test_size=0.30, stratify=y_all, random_state=SEED)
    va_idx, te_idx = train_test_split(rest_idx, test_size=0.50, stratify=y_all[rest_idx], random_state=SEED)
    print(f"[EFT-ViT] Split estratificado: Train={len(tr_idx)}, Val={len(va_idx)}, Test={len(te_idx)}")

    labels_file = out_dir / "labels.json"
    class_names = json.loads(labels_file.read_text(encoding="utf-8")) if labels_file.exists() else ids

    processor = ViTImageProcessor.from_pretrained(args.model_name)
    mean = processor.image_mean
    std = processor.image_std

    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.RandomResizedCrop(224, scale=(0.86, 1.0), ratio=(0.92, 1.08)),
        transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.12),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    train_loader = DataLoader(FacialViTDataset(X_u8[tr_idx], y_all[tr_idx], train_tf), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(FacialViTDataset(X_u8[va_idx], y_all[va_idx], eval_tf), batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(FacialViTDataset(X_u8[te_idx], y_all[te_idx], eval_tf), batch_size=args.batch_size, shuffle=False)

    id2label = {i: name for i, name in enumerate(class_names)}
    label2id = {name: i for i, name in enumerate(class_names)}

    model = ViTForImageClassification.from_pretrained(
        args.model_name,
        num_labels=num_classes,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_f1": []}

    # --- FASE 1: Solo cabeza clasificadora (Encoder congelado) ---
    print("\n=== FASE 1: Entrenamiento de cabeza clasificadora (ViT Encoder congelado) ===")
    for p in model.vit.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True

    opt_head = torch.optim.AdamW(model.classifier.parameters(), lr=3e-3, weight_decay=1e-2)
    best_head_state = None
    best_head_val = -1.0
    t_start = time.perf_counter()

    for ep in range(1, args.epochs_head + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, opt_head, criterion, device)
        va_loss, va_acc, va_f1, _, _, _ = evaluate_model(model, val_loader, criterion, device)
        history["train_loss"].append(round(tr_loss, 4))
        history["train_acc"].append(round(tr_acc, 4))
        history["val_loss"].append(round(va_loss, 4))
        history["val_acc"].append(round(va_acc, 4))
        history["val_f1"].append(round(va_f1, 4))
        print(f"  [Fase 1] Época {ep:02d}/{args.epochs_head} | train_loss={tr_loss:.3f} train_acc={tr_acc:.3f} | val_loss={va_loss:.3f} val_acc={va_acc:.3f} val_f1={va_f1:.3f}", flush=True)
        if va_acc > best_head_val or (va_acc == best_head_val and va_f1 > 0):
            best_head_val = va_acc
            best_head_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_head_state)
    _, frozen_va_acc, frozen_va_f1, _, _, _ = evaluate_model(model, val_loader, criterion, device)
    _, frozen_te_acc, frozen_te_f1, _, _, _ = evaluate_model(model, test_loader, criterion, device)
    print(f"  -> Resultado ViT Congelado: Val Acc={frozen_va_acc:.3f} (F1={frozen_va_f1:.3f}) | Test Acc={frozen_te_acc:.3f} (F1={frozen_te_f1:.3f})")

    # --- FASE 2: Fine-tuning de los últimos 4 bloques Transformer + LayerNorm + Cabeza ---
    print("\n=== FASE 2: Fine-Tuning (últimos 4 bloques Transformer + LayerNorm + Cabeza) ===")
    for p in model.vit.parameters():
        p.requires_grad = False
    encoder_layers = getattr(model.vit, "layers", None)
    if encoder_layers is None:
        encoder_layers = model.vit.encoder.layer
    for layer in encoder_layers[-4:]:
        for p in layer.parameters():
            p.requires_grad = True
    for p in model.vit.layernorm.parameters():
        p.requires_grad = True
    for p in model.classifier.parameters():
        p.requires_grad = True

    trainable_ft = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parámetros totales: {total_params:,} | Entrenables en Fine-Tuning: {trainable_ft:,}")

    opt_ft = torch.optim.AdamW(
        [
            {"params": [p for n, p in model.vit.named_parameters() if p.requires_grad], "lr": 1.2e-4},
            {"params": model.classifier.parameters(), "lr": 6e-4},
        ],
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ft, T_max=args.epochs_ft, eta_min=1e-6)

    best_ft_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_ft_score = (frozen_va_acc, frozen_va_f1)

    for ep in range(1, args.epochs_ft + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, opt_ft, criterion, device)
        scheduler.step()
        va_loss, va_acc, va_f1, _, _, _ = evaluate_model(model, val_loader, criterion, device)
        history["train_loss"].append(round(tr_loss, 4))
        history["train_acc"].append(round(tr_acc, 4))
        history["val_loss"].append(round(va_loss, 4))
        history["val_acc"].append(round(va_acc, 4))
        history["val_f1"].append(round(va_f1, 4))
        print(f"  [Fase 2] Época {ep:02d}/{args.epochs_ft} | train_loss={tr_loss:.3f} train_acc={tr_acc:.3f} | val_loss={va_loss:.3f} val_acc={va_acc:.3f} val_f1={va_f1:.3f}", flush=True)
        if (va_acc, va_f1) >= best_ft_score:
            best_ft_score = (va_acc, va_f1)
            best_ft_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_seconds = round(time.perf_counter() - t_start, 1)
    model.load_state_dict(best_ft_state)

    # Evaluación final en Validación (calibración umbral) y Test (reporte final)
    _, val_acc, val_f1, val_probs, _, val_targets = evaluate_model(model, val_loader, criterion, device)
    threshold, val_ok_conf, val_err_conf = calibrate_threshold(val_probs, val_targets)

    test_loss, test_acc, test_f1, test_probs, test_preds, test_targets = evaluate_model(model, test_loader, criterion, device)
    test_prec = float(precision_score(test_targets, test_preds, average="macro", zero_division=0))
    test_rec = float(recall_score(test_targets, test_preds, average="macro", zero_division=0))

    # Medir latencia de inferencia ViT (ms/imagen en CPU)
    model.eval()
    sample_tensors = [eval_tf(Image.fromarray(X_u8[i])).unsqueeze(0).to(device) for i in te_idx[:15]]
    with torch.no_grad():
        _ = model(pixel_values=sample_tensors[0])
        t0 = time.perf_counter()
        for st in sample_tensors:
            _ = model(pixel_values=st)
        vit_ms = ((time.perf_counter() - t0) / len(sample_tensors)) * 1000.0

    # Guardar modelo ViT en formato Hugging Face
    vit_save_dir = out_dir / "modelo_vit_eft"
    vit_save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(vit_save_dir)
    processor.save_pretrained(vit_save_dir)
    vit_size_mb = round(sum(f.stat().st_size for f in vit_save_dir.rglob("*") if f.is_file()) / (1024 * 1024), 2)

    # Benchmark real de modelos Keras previos
    crops_128 = np.array([np.asarray(Image.fromarray(img).resize((128, 128))) for img in X_u8[te_idx]])
    keras_bench = benchmark_keras_models(out_dir, crops_128)

    # Cargar métricas reales previas de v2 y EP2
    v2_summary = json.loads((out_dir / "v2_resumen.json").read_text(encoding="utf-8"))
    ep2_rep = json.loads((out_dir / "test_report.json").read_text(encoding="utf-8"))

    comparison = {
        "cnn_ep2": {
            "nombre": "CNN Propia (EP2)",
            "test_accuracy": float(ep2_rep["accuracy"]),
            "test_f1_macro": float(ep2_rep["macro avg"]["f1-score"]),
            "test_precision_macro": float(ep2_rep["macro avg"]["precision"]),
            "test_recall_macro": float(ep2_rep["macro avg"]["recall"]),
            **keras_bench.get("cnn_ep2", {}),
        },
        "mobilenetv2": {
            "nombre": "MobileNetV2 (v2 Fine-Tuned)",
            "val_accuracy": float(v2_summary["comparacion_validacion"]["mobilenetv2"]["val_accuracy"]),
            "val_f1_macro": float(v2_summary["comparacion_validacion"]["mobilenetv2"]["val_f1_macro"]),
            "test_accuracy": float(v2_summary["test_accuracy"]),
            "test_f1_macro": float(v2_summary["test_f1_macro"]),
            **keras_bench.get("mobilenetv2", {}),
        },
        "vit_frozen": {
            "nombre": "ViT-Base-21k (Solo Cabeza)",
            "val_accuracy": round(frozen_va_acc, 4),
            "val_f1_macro": round(frozen_va_f1, 4),
            "test_accuracy": round(frozen_te_acc, 4),
            "test_f1_macro": round(frozen_te_f1, 4),
        },
        "vit_finetuned": {
            "nombre": "ViT-Base-21k (Fine-Tuned)",
            "model_id": args.model_name,
            "val_accuracy": round(val_acc, 4),
            "val_f1_macro": round(val_f1, 4),
            "test_accuracy": round(test_acc, 4),
            "test_precision_macro": round(test_prec, 4),
            "test_recall_macro": round(test_rec, 4),
            "test_f1_macro": round(test_f1, 4),
            "test_loss": round(test_loss, 4),
            "params": int(total_params),
            "trainable_params_ft": int(trainable_ft),
            "size_mb": vit_size_mb,
            "inference_ms": round(vit_ms, 1),
            "train_seconds": train_seconds,
            "calibrated_threshold": threshold,
        },
    }

    cm = confusion_matrix(test_targets, test_preds, labels=list(range(num_classes)))
    report_dict = classification_report(
        test_targets, test_preds, labels=list(range(num_classes)),
        target_names=class_names, output_dict=True, zero_division=0
    )

    eft_summary = {
        "modelo_ganador": "vit_finetuned" if test_acc > v2_summary["test_accuracy"] or (test_acc == v2_summary["test_accuracy"] and test_f1 > v2_summary["test_f1_macro"]) else "mobilenetv2",
        "reemplazar_en_app": bool(test_acc > v2_summary["test_accuracy"] or (test_acc == v2_summary["test_accuracy"] and test_f1 > v2_summary["test_f1_macro"])),
        "seed": SEED,
        "split": {"train": len(tr_idx), "val": len(va_idx), "test": len(te_idx)},
        "total_fotos": int(len(y_all)),
        "clases": num_classes,
        "rostro_detectado_mediapipe": detected,
        "hiperparametros": {
            "backbone": args.model_name,
            "resolucion": "224x224x3",
            "patch_size": "16x16 (196 patches + [CLS])",
            "batch_size": args.batch_size,
            "fase1_epocas": args.epochs_head,
            "fase1_lr": 3e-3,
            "fase2_epocas": args.epochs_ft,
            "fase2_bloques_descongelados": 4,
            "fase2_lr_encoder": 1.2e-4,
            "fase2_lr_head": 6e-4,
            "optimizer": "AdamW (weight_decay=0.01)",
            "loss": "CrossEntropyLoss (label_smoothing=0.1)",
            "scheduler": "CosineAnnealingLR",
        },
        "comparacion": comparison,
        "history": history,
        "confianza_val_aciertos": [round(float(v), 3) for v in np.sort(val_ok_conf)],
        "confianza_val_errores": [round(float(v), 3) for v in np.sort(val_err_conf)],
    }

    (out_dir / "eft_resumen.json").write_text(json.dumps(eft_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "eft_vit_test_report.json").write_text(json.dumps(report_dict, indent=2, ensure_ascii=False), encoding="utf-8")

    generate_eft_charts(out_dir, history, args.epochs_head, comparison, cm, val_ok_conf, val_err_conf, threshold)

    print("\n================ RESUMEN FINAL EFT ================")
    print(f"CNN EP2          -> Test Acc: {comparison['cnn_ep2']['test_accuracy']*100:.1f}% | F1: {comparison['cnn_ep2']['test_f1_macro']:.3f}")
    print(f"MobileNetV2 v2   -> Test Acc: {comparison['mobilenetv2']['test_accuracy']*100:.1f}% | F1: {comparison['mobilenetv2']['test_f1_macro']:.3f} | {comparison['mobilenetv2'].get('inference_ms','?')} ms")
    print(f"ViT Congelado    -> Test Acc: {frozen_te_acc*100:.1f}% | F1: {frozen_te_f1:.3f}")
    print(f"ViT Fine-Tuned   -> Test Acc: {test_acc*100:.1f}% | F1: {test_f1:.3f} | {vit_ms:.1f} ms | Umbral: {threshold:.2f}")
    print(f"Ganador          -> {eft_summary['modelo_ganador']} (Reemplazar en app: {eft_summary['reemplazar_en_app']})")
    print("===================================================")


if __name__ == "__main__":
    main()
