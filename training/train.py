"""Script de fine-tuning YOLOv8 sur le dataset SARA."""

import argparse
import glob
import os
import shutil
from pathlib import Path

from ultralytics import YOLO

_MODEL_SIZES = {
    "n": "yolov8n.pt",
    "s": "yolov8s.pt",
    "m": "yolov8m.pt",
    "l": "yolov8l.pt",
    "x": "yolov8x.pt",
}


def _find_best_pt(search_root: Path) -> Path | None:
    """Trouve le best.pt le plus récent sous search_root (robuste aux chemins doublés)."""
    candidates = glob.glob(str(search_root / "**" / "best.pt"), recursive=True)
    if not candidates:
        return None
    return Path(max(candidates, key=os.path.getmtime))


def train(
    data_config: str = "config/data.yaml",
    model_size: str = "m",
    epochs: int = 50,
    img_size: int = 640,
    batch_size: int = 8,
    name: str = "sara_train",
    device: str = "cpu",
) -> Path:
    """Lance le fine-tuning YOLOv8 avec augmentations agressives.

    Args:
        data_config: Chemin vers le fichier data.yaml.
        model_size: Taille du modèle ("n", "s", "m", "l", "x").
        epochs: Nombre d'époques d'entraînement.
        img_size: Taille des images d'entraînement.
        batch_size: Taille du batch.
        name: Nom de l'expérience.
        device: Device cible pour l'entraînement (ex: "cpu", "cuda:0").

    Returns:
        Chemin vers les meilleurs poids copiés dans models/trained/best.pt.
    """
    weights_name = _MODEL_SIZES.get(model_size, "yolov8m.pt")
    base_weights = f"models/pretrained/{weights_name}"

    if not Path(base_weights).exists():
        base_weights = weights_name  # ultralytics télécharge depuis le hub

    model = YOLO(base_weights)

    # Chemin absolu pour project — évite le doublement de chemin avec ultralytics
    project_dir = Path.cwd() / "runs"

    model.train(
        data=str(Path(data_config).resolve()),
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        project=str(project_dir),
        name=name,
        device=device,
        exist_ok=True,
        patience=20,
        save=True,
        verbose=True,
        cache=True,
        workers=2,
        # Augmentations agressives
        mosaic=1.0,
        mixup=0.15,
        copy_paste=0.1,
        degrees=10.0,
        shear=5.0,
        perspective=0.001,
        flipud=0.1,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
    )

    # Cherche le best.pt réel (robuste aux chemins inattendus d'ultralytics)
    best_weights = _find_best_pt(project_dir / name)
    if best_weights is None:
        # Fallback : cherche dans tout runs/
        best_weights = _find_best_pt(project_dir)

    dest = Path("models/trained/best.pt")
    dest.parent.mkdir(parents=True, exist_ok=True)

    if best_weights and best_weights.exists():
        shutil.copy2(str(best_weights), str(dest))
        print(f"Poids copiés : {best_weights} → {dest}")
    else:
        print("ERREUR : best.pt introuvable après entraînement.")

    return dest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tuning YOLOv8 pour SARA")
    parser.add_argument(
        "--model-size", choices=list(_MODEL_SIZES.keys()), default="m",
        help="Taille du modèle YOLOv8 (défaut: m).",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Nombre d'époques (défaut: 50)")
    parser.add_argument("--batch", type=int, default=8, help="Taille du batch (défaut: 8)")
    parser.add_argument("--imgsz", type=int, default=640, help="Taille image (défaut: 640)")
    parser.add_argument("--device", default="cpu", help="Device (cpu, cuda:0, etc.)")
    parser.add_argument("--data", default="config/data.yaml", help="Chemin data.yaml")
    parser.add_argument("--name", default="sara_train", help="Nom de l'expérience")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    result_path = train(
        data_config=args.data,
        model_size=args.model_size,
        epochs=args.epochs,
        img_size=args.imgsz,
        batch_size=args.batch,
        device=args.device,
        name=args.name,
    )
    print(f"Entraînement terminé. Meilleurs poids : {result_path}")
