"""Évaluation du modèle SARA (mAP, F1, précision, rappel)."""

import argparse
from pathlib import Path

from ultralytics import YOLO


def validate(
    weights_path: str = "models/trained/best.pt",
    data_config: str = "config/data.yaml",
    img_size: int = 640,
) -> dict:
    """Évalue le modèle sur le jeu de validation.

    Args:
        weights_path: Chemin vers les poids du modèle à évaluer.
        data_config: Chemin vers le fichier data.yaml.
        img_size: Taille des images pour la validation.

    Returns:
        Dictionnaire contenant les métriques d'évaluation.
    """
    if not Path(weights_path).exists():
        raise FileNotFoundError(
            f"Poids introuvables : {weights_path}\n"
            "Lancez d'abord l'entraînement : python training/train.py --data config/data.yaml --device cuda:0"
        )

    model = YOLO(weights_path)
    results = model.val(
        data=str(Path(data_config).resolve()),
        imgsz=img_size,
        verbose=True,
    )

    metrics = {
        "mAP50": float(results.box.map50),
        "mAP50-95": float(results.box.map),
        "precision": float(results.box.mp),
        "recall": float(results.box.mr),
    }

    print("\n=== Résultats de validation ===")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")

    return metrics


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validation du modèle SARA")
    parser.add_argument(
        "--weights", default="models/trained/best.pt",
        help="Chemin vers les poids .pt (défaut: models/trained/best.pt)",
    )
    parser.add_argument(
        "--data", default="config/data.yaml",
        help="Chemin data.yaml (défaut: config/data.yaml)",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Taille image (défaut: 640)")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    validate(weights_path=args.weights, data_config=args.data, img_size=args.imgsz)
