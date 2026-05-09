"""Journalisation structurée JSON des détections SARA."""

import json
import logging
import threading
from collections import deque
from datetime import datetime, timezone
from enum import Enum, auto
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np


class _ClipState(Enum):
    IDLE = auto()
    RECORDING = auto()


class ClipRecorder:
    """Enregistre des clips vidéo autour d'une détection d'arme.

    Maintient un buffer circulaire des N dernières frames (pre-event)
    et capture les M frames suivant la détection (post-event).
    Machine à états : IDLE → RECORDING → SAVE → IDLE.
    """

    def __init__(
        self,
        output_dir: Path,
        fps: float,
        pre_seconds: int = 3,
        post_seconds: int = 5,
        resolution: tuple[int, int] = (640, 480),
    ) -> None:
        """Initialise l'enregistreur de clips.

        Args:
            output_dir: Répertoire de sortie des clips vidéo.
            fps: FPS du flux vidéo (pour la durée des clips).
            pre_seconds: Secondes de contexte avant la détection.
            post_seconds: Secondes de contexte après la détection.
            resolution: (width, height) des frames.
        """
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.pre_frames = int(fps * pre_seconds)
        self.post_frames = int(fps * post_seconds)
        self.resolution = resolution

        self._pre_buffer: deque = deque(maxlen=self.pre_frames)
        self._post_buffer: list[np.ndarray] = []
        self._state = _ClipState.IDLE
        self._post_remaining = 0
        self._lock = threading.Lock()
        self._trigger_time: Optional[str] = None

    def push(self, frame: np.ndarray, weapon_detected: bool) -> None:
        """Alimente l'enregistreur avec une nouvelle frame.

        Args:
            frame: Frame BGR courante.
            weapon_detected: True si une arme est détectée sur cette frame.
        """
        with self._lock:
            if self._state == _ClipState.IDLE:
                self._pre_buffer.append(frame.copy())
                if weapon_detected:
                    self._state = _ClipState.RECORDING
                    self._post_remaining = self.post_frames
                    self._post_buffer = [frame.copy()]
                    self._trigger_time = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")

            elif self._state == _ClipState.RECORDING:
                self._post_buffer.append(frame.copy())
                self._post_remaining -= 1
                if self._post_remaining <= 0:
                    # Sauvegarde dans un thread daemon pour ne pas bloquer
                    pre = list(self._pre_buffer)
                    post = list(self._post_buffer)
                    ts = self._trigger_time or datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
                    threading.Thread(
                        target=self._write_clip,
                        args=(pre, post, ts),
                        daemon=True,
                    ).start()
                    self._pre_buffer.clear()
                    self._post_buffer = []
                    self._state = _ClipState.IDLE
                    self._trigger_time = None

    def _write_clip(self, pre: list, post: list, ts: str) -> None:
        """Écrit le clip MP4 sur disque (thread daemon).

        Args:
            pre: Frames avant la détection.
            post: Frames après (et incluant) la détection.
            ts: Horodatage de la détection pour le nom de fichier.
        """
        frames = pre + post
        if not frames:
            return

        w, h = self.resolution
        output_path = self.output_dir / f"clip_{ts}.mp4"
        fourcc = cv2.VideoWriter.fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, self.fps, (w, h))
        try:
            for f in frames:
                resized = cv2.resize(f, (w, h)) if f.shape[:2] != (h, w) else f
                writer.write(resized)
        finally:
            writer.release()


class DetectionLogger:
    """Enregistre les détections dans des fichiers JSON structurés."""

    def __init__(
        self,
        output_dir: str = "logs",
        level: str = "INFO",
        save_frames: bool = False,
        frame_output_dir: str = "logs/frames",
        clip_enabled: bool = False,
        clip_pre_seconds: int = 3,
        clip_post_seconds: int = 5,
        stream_fps: float = 25.0,
        resolution: tuple[int, int] = (640, 480),
    ) -> None:
        """Initialise le logger de détections.

        Args:
            output_dir: Répertoire de sortie des logs JSONL.
            level: Niveau de journalisation.
            save_frames: Si True, sauvegarde les frames contenant des armes.
            frame_output_dir: Répertoire de sortie des frames sauvegardées.
            clip_enabled: Si True, enregistre des clips vidéo autour des détections.
            clip_pre_seconds: Secondes de contexte avant la détection (clips).
            clip_post_seconds: Secondes de contexte après la détection (clips).
            stream_fps: FPS du flux (pour le calcul des longueurs de clips).
            resolution: (width, height) pour les clips vidéo.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.save_frames = save_frames
        self.frame_output_dir = Path(frame_output_dir)
        if save_frames:
            self.frame_output_dir.mkdir(parents=True, exist_ok=True)
        self._file_lock = threading.Lock()

        self.clip_recorder: Optional[ClipRecorder] = None
        if clip_enabled:
            clip_dir = Path(output_dir) / "clips"
            self.clip_recorder = ClipRecorder(
                output_dir=clip_dir,
                fps=stream_fps,
                pre_seconds=clip_pre_seconds,
                post_seconds=clip_post_seconds,
                resolution=resolution,
            )

        self.logger = logging.getLogger("sara")
        self.logger.setLevel(getattr(logging, level.upper(), logging.INFO))

        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(
                logging.Formatter("[%(asctime)s] %(levelname)s — %(message)s")
            )
            self.logger.addHandler(handler)

    def _get_log_file(self) -> Path:
        """Retourne le chemin du fichier log du jour."""
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        return self.output_dir / f"detections_{today}.jsonl"

    def log_detection(
        self,
        frame_number: int,
        bbox: list[float],
        confidence: float,
        class_name: str = "arme",
    ) -> None:
        """Enregistre une détection dans le fichier JSONL du jour.

        Args:
            frame_number: Numéro de la frame.
            bbox: Coordonnées de la boîte englobante [x1, y1, x2, y2].
            confidence: Score de confiance de la détection.
            class_name: Nom de la classe détectée.
        """
        entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "frame": frame_number,
            "class": class_name,
            "confidence": round(confidence, 4),
            "bbox": [round(c, 2) for c in bbox],
        }

        log_file = self._get_log_file()
        with self._file_lock:
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        self.logger.info(
            "Détection: %s (%.2f%%) frame #%d",
            class_name,
            confidence * 100,
            frame_number,
        )

    def push_clip_frame(self, frame: np.ndarray, weapon_detected: bool) -> None:
        """Transmet une frame au ClipRecorder si activé.

        Args:
            frame: Frame BGR courante.
            weapon_detected: True si une arme est détectée.
        """
        if self.clip_recorder is not None:
            self.clip_recorder.push(frame, weapon_detected)

    def save_frame(self, frame: np.ndarray, frame_number: int) -> None:
        """Sauvegarde une frame annotée sur disque dans un thread daemon.

        Args:
            frame: Image BGR annotée à sauvegarder.
            frame_number: Numéro de la frame.
        """
        if not self.save_frames:
            return
        threading.Thread(
            target=self._write_frame,
            args=(frame.copy(), frame_number),
            daemon=True,
        ).start()

    def _write_frame(self, frame: np.ndarray, frame_number: int) -> None:
        """Écrit la frame sur disque (thread daemon)."""
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
        filename = self.frame_output_dir / f"{ts}_frame{frame_number:06d}.jpg"
        try:
            cv2.imwrite(str(filename), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        except Exception:
            pass

    def log_event(self, event: str, details: str = "") -> None:
        """Enregistre un événement système.

        Args:
            event: Type d'événement.
            details: Détails supplémentaires.
        """
        self.logger.info("%s — %s", event, details)
