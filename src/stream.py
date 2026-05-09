"""Pipeline de capture vidéo OpenCV pour SARA."""

import time
from typing import Optional

import cv2
import numpy as np

from src.config import StreamConfig


class VideoStream:
    """Gère la capture vidéo et fournit des frames au détecteur.

    Supporte la reconnexion automatique avec backoff exponentiel si la source
    vidéo se coupe (webcam débranchée, flux RTSP interrompu, etc.).
    """

    def __init__(self, config: StreamConfig) -> None:
        """Initialise le flux vidéo avec la configuration donnée.

        Args:
            config: Configuration du flux vidéo (source, FPS, résolution).
        """
        self.config = config
        self.cap: Optional[cv2.VideoCapture] = None
        self.frame_count: int = 0
        self.running: bool = False
        self._consecutive_failures: int = 0

    def open(self) -> bool:
        """Ouvre la source vidéo configurée.

        Returns:
            True si la source a été ouverte avec succès, False sinon.
        """
        self.cap = cv2.VideoCapture(self.config.source)
        if not self.cap.isOpened():
            return False

        self._apply_capture_settings()
        self.running = True
        self._consecutive_failures = 0
        return True

    def _apply_capture_settings(self) -> None:
        """Applique résolution, FPS et taille de buffer sur la capture."""
        if self.cap is None:
            return
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.resolution.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.resolution.height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, self.config.buffer_size)
        self.cap.set(cv2.CAP_PROP_FPS, self.config.fps_target)

    def _reconnect(self) -> bool:
        """Tente de rouvrir la source vidéo avec backoff exponentiel.

        Effectue jusqu'à `max_retries` tentatives espacées de manière
        exponentielle (base * 2^attempt, plafonné à 16s).

        Returns:
            True si la reconnexion a réussi.
        """
        if self.cap is not None:
            self.cap.release()
            self.cap = None

        base = self.config.reconnect_backoff
        for attempt in range(self.config.max_retries):
            delay = min(base * (2 ** attempt), 16.0)
            time.sleep(delay)
            self.cap = cv2.VideoCapture(self.config.source)
            if self.cap.isOpened():
                self._apply_capture_settings()
                self._consecutive_failures = 0
                return True
            self.cap.release()
            self.cap = None

        return False

    def read_frame(self) -> Optional[np.ndarray]:
        """Lit une frame depuis le flux vidéo, avec reconnexion automatique.

        En cas d'échec de lecture, tente de se reconnecter jusqu'à
        `max_retries` fois avant de mettre `running = False`.

        Returns:
            Frame BGR (numpy array) ou None si la source est épuisée.
        """
        if self.cap is None or not self.cap.isOpened():
            return None

        ret, frame = self.cap.read()
        if ret:
            self.frame_count += 1
            self._consecutive_failures = 0
            return frame

        # Échec de lecture — tentative de reconnexion pour sources live
        self._consecutive_failures += 1
        if self._consecutive_failures >= self.config.max_retries:
            self.running = False
            return None

        if isinstance(self.config.source, str) or self.config.source != 0:
            # Source RTSP/IP ou fichier → reconnexion
            if self._reconnect():
                ret, frame = self.cap.read()
                if ret:
                    self.frame_count += 1
                    return frame

        self.running = False
        return None

    def get_frame_delay(self) -> float:
        """Calcule le délai entre les frames pour atteindre le FPS cible.

        Returns:
            Délai en secondes entre chaque frame.
        """
        return 1.0 / self.config.fps_target

    def release(self) -> None:
        """Libère les ressources de capture vidéo."""
        self.running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self) -> "VideoStream":
        """Ouvre le flux vidéo dans un context manager."""
        self.open()
        return self

    def __exit__(self, *args: object) -> None:
        """Ferme le flux vidéo à la sortie du context manager."""
        self.release()
