"""État partagé thread-safe entre le pipeline vidéo et l'API FastAPI."""

import base64
import threading
from collections import deque
from datetime import datetime, timezone
from typing import Optional


class SharedState:
    """Singleton thread-safe exposant l'état temps réel de SARA.

    Mis à jour par le thread worker de main.py.
    Lu par les WebSocket handlers de api.py.
    """

    def __init__(self, history_len: int = 120) -> None:
        self._lock = threading.Lock()
        self.fps: float = 0.0
        self.n_weapons: int = 0
        self.device: str = "cpu"
        self.total_detections: int = 0
        self.frame_count: int = 0
        self._weapon_history: deque = deque(maxlen=history_len)
        self._last_detections: list[dict] = []
        self._frame_jpeg_b64: Optional[str] = None
        self._integrated_mode: bool = False  # True quand lancé depuis main.py

    def update(
        self,
        fps: float,
        n_weapons: int,
        detections: list,
        device: str = "cpu",
        frame_jpeg: Optional[bytes] = None,
    ) -> None:
        """Met à jour l'état depuis le thread worker.

        Args:
            fps: FPS courant lissé.
            n_weapons: Nombre d'armes sur la frame courante.
            detections: Liste de Detection objects.
            device: Device d'inférence ("cpu", "cuda:0", …).
            frame_jpeg: Bytes JPEG de la frame annotée (optionnel).
        """
        with self._lock:
            self.fps = fps
            self.n_weapons = n_weapons
            self.device = device
            self.frame_count += 1
            self._weapon_history.append(n_weapons)
            if n_weapons > 0:
                self.total_detections += n_weapons
                self._last_detections = [
                    {
                        "class": d.class_name,
                        "confidence": round(d.confidence, 3),
                        "bbox": [round(c, 1) for c in d.bbox],
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    }
                    for d in detections
                ]
            if frame_jpeg is not None:
                self._frame_jpeg_b64 = base64.b64encode(frame_jpeg).decode("ascii")

    def snapshot(self) -> dict:
        """Retourne un snapshot JSON-serialisable de l'état courant.

        Returns:
            Dictionnaire avec fps, n_weapons, historique et détections récentes.
        """
        with self._lock:
            return {
                "fps": round(self.fps, 1),
                "n_weapons": self.n_weapons,
                "device": self.device,
                "frame_count": self.frame_count,
                "total_detections": self.total_detections,
                "history": list(self._weapon_history),
                "last_detections": list(self._last_detections),
            }

    def get_frame_b64(self) -> Optional[str]:
        """Retourne le dernier frame JPEG encodé en base64, ou None.

        Returns:
            Chaîne base64 ou None si aucune frame disponible.
        """
        with self._lock:
            return self._frame_jpeg_b64

    def set_integrated_mode(self) -> None:
        """Appelé par main.py avant de lancer le thread API.

        Indique à l'API qu'elle tourne en mode intégré — elle ne doit pas
        créer son propre Detector (le pipeline principal s'en charge).
        """
        with self._lock:
            self._integrated_mode = True

    def is_integrated(self) -> bool:
        """True quand l'API est lancée depuis main.py (mode intégré)."""
        with self._lock:
            return self._integrated_mode


# Singleton module-level — partagé entre main.py et api.py
state = SharedState()
