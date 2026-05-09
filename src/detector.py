"""Module de détection d'armes basé sur YOLOv8."""

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import shutil

import numpy as np
import torch
from ultralytics import YOLO

from src.config import ModelConfig

# Modèle HuggingFace utilisé par défaut
_HF_REPO = "Subh775/Firearm_Detection_Yolov8n"
_HF_FILENAME = "weights/best.pt"

# Lock global pour éviter les téléchargements concurrents (ex: main.py + api lifespan)
_download_lock = threading.Lock()


@dataclass
class Detection:
    """Résultat d'une détection unique."""

    bbox: list[float]           # [x1, y1, x2, y2]
    confidence: float
    class_id: int
    class_name: str
    track_id: Optional[int] = field(default=None)  # ByteTrack ID, None si tracking désactivé


class Detector:
    """Charge un modèle YOLOv8 et exécute l'inférence sur des frames.

    Préfère automatiquement le format ONNX si un fichier .onnx existe
    à côté du .pt configuré (2-3x plus rapide sur CPU via onnxruntime).

    Si `watchdog_enabled` est True, un thread de surveillance recharge
    automatiquement le modèle en cas de défaillance.
    """

    def __init__(self, config: ModelConfig) -> None:
        """Initialise le détecteur avec la configuration du modèle.

        Args:
            config: Configuration du modèle (chemins, seuils, device).
        """
        self.config = config
        self._device = self._resolve_device()
        self._auto_download()
        self.model = self._load_model()
        self._model_healthy: bool = True
        self._watchdog_thread: Optional[threading.Thread] = None

        if config.watchdog_enabled:
            self._start_watchdog()

    def _auto_download(self) -> None:
        """Télécharge le modèle depuis HuggingFace si le fichier est absent."""
        pt_path = Path(self.config.weights_path)
        if pt_path.exists():
            return
        fallback = Path(self.config.fallback_weights)
        if fallback.exists():
            return  # Le fallback sera utilisé par _resolve_weights

        # Lock global : empêche deux threads (ex: main.py + api lifespan) de
        # télécharger simultanément et de corrompre le fichier destination.
        with _download_lock:
            # Re-vérifier après acquisition du lock (un autre thread a peut-être déjà téléchargé)
            if pt_path.exists():
                return
            try:
                from huggingface_hub import hf_hub_download
                print(f"[SARA] Modèle introuvable — téléchargement depuis HuggingFace ({_HF_REPO})...")
                pt_path.parent.mkdir(parents=True, exist_ok=True)
                cached = hf_hub_download(repo_id=_HF_REPO, filename=_HF_FILENAME)
                shutil.copy2(cached, str(pt_path))
                print(f"[SARA] Modèle prêt : {pt_path}")
            except Exception as exc:
                print(f"[SARA] Téléchargement automatique échoué : {exc}")
                print("[SARA] Installez huggingface_hub : pip install huggingface_hub")

    def _resolve_device(self) -> str:
        """Résout le device une seule fois à l'initialisation."""
        if self.config.device == "auto":
            return "cuda:0" if torch.cuda.is_available() else "cpu"
        return self.config.device

    def _resolve_weights(self) -> Path:
        """Retourne le meilleur fichier de poids disponible.

        Préfère ONNX sur CPU si le fichier existe. Sinon fallback .pt.

        Returns:
            Chemin vers le fichier de poids à charger.

        Raises:
            FileNotFoundError: Si aucun fichier utilisable n'est trouvé.
        """
        pt_path = Path(self.config.weights_path)
        # Auto-détection ONNX sur CPU (2-3x plus rapide que PyTorch CPU)
        if self._device == "cpu":
            onnx_path = pt_path.with_suffix(".onnx")
            if onnx_path.exists():
                return onnx_path

        if pt_path.exists():
            return pt_path

        fallback = Path(self.config.fallback_weights)
        if self._device == "cpu":
            onnx_fallback = fallback.with_suffix(".onnx")
            if onnx_fallback.exists():
                return onnx_fallback
        if fallback.exists():
            return fallback

        raise FileNotFoundError(
            f"Aucun fichier de poids trouvé: {self.config.weights_path} "
            f"ni {self.config.fallback_weights}"
        )

    def _load_model(self) -> YOLO:
        """Charge le modèle YOLO depuis le meilleur fichier disponible."""
        weights = self._resolve_weights()
        return YOLO(str(weights))

    @property
    def model_healthy(self) -> bool:
        """True si le modèle répond correctement au watchdog."""
        return self._model_healthy

    def health_check(self, timeout: float = 10.0) -> bool:
        """Vérifie que le modèle répond en inférant une frame noire.

        Args:
            timeout: Délai max en secondes avant de considérer le modèle KO.

        Returns:
            True si l'inférence s'est terminée sans erreur dans le délai.
        """
        result = [False]

        def _run() -> None:
            try:
                black = np.zeros((640, 640, 3), dtype=np.uint8)
                self.model(black, conf=0.9, verbose=False)
                result[0] = True
            except Exception:
                result[0] = False

        t = threading.Thread(target=_run, daemon=True)
        t.start()
        t.join(timeout=timeout)
        return result[0]

    def _start_watchdog(self) -> None:
        """Démarre le thread de surveillance du modèle."""
        self._watchdog_thread = threading.Thread(
            target=self._watchdog_loop, daemon=True
        )
        self._watchdog_thread.start()

    def _watchdog_loop(self) -> None:
        """Boucle de surveillance : health check toutes les 30s, rechargement si KO."""
        while True:
            time.sleep(30)
            ok = self.health_check(timeout=10.0)
            self._model_healthy = ok
            if not ok:
                try:
                    self.model = self._load_model()
                    self._model_healthy = True
                except Exception:
                    pass

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Exécute l'inférence sur une frame et retourne les détections.

        Si `tracking_enabled` est True, utilise ByteTrack (persist=True)
        pour assigner un ID stable à chaque objet entre frames.

        Args:
            frame: Image BGR (numpy array) provenant du flux vidéo.

        Returns:
            Liste des détections au-dessus du seuil de confiance.
        """
        if self.config.tracking_enabled:
            results = self.model.track(
                frame,
                conf=self.config.confidence_threshold,
                iou=self.config.iou_threshold,
                device=self._device,
                verbose=False,
                persist=True,
                tracker="bytetrack.yaml",
            )
        else:
            results = self.model(
                frame,
                conf=self.config.confidence_threshold,
                iou=self.config.iou_threshold,
                device=self._device,
                verbose=False,
            )

        detections: list[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                bbox = box.xyxy[0].tolist()
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])
                class_name = result.names.get(class_id, "inconnu")
                track_id = int(box.id[0]) if (box.id is not None) else None
                detections.append(
                    Detection(
                        bbox=bbox,
                        confidence=confidence,
                        class_id=class_id,
                        class_name=class_name,
                        track_id=track_id,
                    )
                )

        return detections
