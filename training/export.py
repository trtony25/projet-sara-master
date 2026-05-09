"""Export du modèle SARA vers ONNX pour déploiement edge optimisé."""

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def export_onnx(
    weights_path: str = "models/trained/best.pt",
    output_dir: str = "models/trained",
    img_size: int = 640,
    simplify: bool = True,
    dynamic: bool = False,
) -> Path:
    """Exporte un modèle .pt vers le format ONNX.

    Le fichier ONNX généré est automatiquement détecté par detector.py
    au prochain démarrage — onnxruntime est 2-3x plus rapide que PyTorch
    sur CPU pour l'inférence.

    Args:
        weights_path: Chemin vers le modèle .pt source.
        output_dir: Répertoire de destination du .onnx.
        img_size: Taille d'image fixe pour l'export (défaut: 640).
        simplify: Simplifie le graphe ONNX via onnx-simplifier.
        dynamic: Active les dimensions dynamiques (batch, hauteur, largeur).

    Returns:
        Chemin vers le fichier ONNX généré.

    Raises:
        FileNotFoundError: Si le fichier .pt source n'existe pas.
    """
    src = Path(weights_path)
    if not src.exists():
        raise FileNotFoundError(f"Fichier source introuvable : {src}")

    model = YOLO(str(src))
    exported = model.export(
        format="onnx",
        imgsz=img_size,
        simplify=simplify,
        dynamic=dynamic,
        opset=17,
    )

    # Copie dans output_dir si différent du répertoire source
    exported_path = Path(exported)
    dest = Path(output_dir) / exported_path.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if exported_path.resolve() != dest.resolve():
        shutil.copy2(str(exported_path), str(dest))

    size_mb = dest.stat().st_size / 1024 / 1024
    print(f"Export ONNX terminé : {dest} ({size_mb:.1f} MB)")
    return dest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export YOLOv8 → ONNX pour SARA")
    parser.add_argument("--weights", default="models/trained/best.pt", help="Poids .pt source")
    parser.add_argument("--output-dir", default="models/trained", help="Répertoire de sortie")
    parser.add_argument("--imgsz", type=int, default=640, help="Taille image fixe (défaut: 640)")
    parser.add_argument("--dynamic", action="store_true", help="Activer dimensions dynamiques")
    parser.add_argument("--no-simplify", action="store_true", help="Désactiver onnx-simplifier")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    result = export_onnx(
        weights_path=args.weights,
        output_dir=args.output_dir,
        img_size=args.imgsz,
        simplify=not args.no_simplify,
        dynamic=args.dynamic,
    )
    print(f"Fichier prêt pour déploiement : {result}")
    print("Relancez SARA — best.onnx sera détecté automatiquement.")
