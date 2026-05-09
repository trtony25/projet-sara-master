"""Point d'entrée principal de SARA — pipeline de détection 3 threads."""

import queue
import sys
import threading
import time
from collections import deque
from typing import Optional

import numpy as np
import uvicorn

import cv2

from src.alert import AlertSystem
from src.config import ModelConfig, load_config, validate_config
from src.detector import Detector
from src.logger import DetectionLogger
from src.shared_state import state as shared_state
from src.stream import VideoStream
from src.webhook import WebhookNotifier


def _run_api(host: str = "0.0.0.0", port: int = 8000) -> None:
    """Lance l'API FastAPI dans un thread daemon."""
    uvicorn.run("src.api:app", host=host, port=port, log_level="warning")


# ─────────────────────────────────────────────
#  Thread READER : VideoStream → raw_queue
# ─────────────────────────────────────────────
def _reader_thread(stream: VideoStream, raw_q: queue.Queue, stop_event: threading.Event) -> None:
    """Lit les frames depuis le flux vidéo et les place dans la queue.

    Drop silencieux si la queue est pleine (évite le blocage du reader).

    Args:
        stream: Flux vidéo ouvert.
        raw_q: Queue vers le thread worker (maxsize=2).
        stop_event: Événement pour arrêter le thread proprement.
    """
    while not stop_event.is_set() and stream.running:
        frame = stream.read_frame()
        if frame is None:
            stop_event.set()
            break
        try:
            raw_q.put_nowait(frame)
        except queue.Full:
            pass  # Drop la frame la plus ancienne implicitement (maxsize=2)
    stop_event.set()


# ─────────────────────────────────────────────
#  Thread WORKER : inférence + alertes + logs
# ─────────────────────────────────────────────
def _worker_thread(
    raw_q: queue.Queue,
    display_q: queue.Queue,
    stop_event: threading.Event,
    detector: Detector,
    general_detector: Optional[Detector],
    alert_system: AlertSystem,
    logger: DetectionLogger,
    webhook: WebhookNotifier,
    config,
    state: dict,
) -> None:
    """Exécute l'inférence et prépare les frames annotées pour l'affichage.

    Args:
        raw_q: Queue source des frames brutes (depuis reader).
        display_q: Queue destination des frames annotées (vers display).
        stop_event: Événement d'arrêt global.
        detector: Détecteur principal (armes).
        general_detector: Détecteur secondaire (objets généraux), ou None.
        alert_system: Système d'alertes.
        logger: Logger de détections.
        webhook: Notificateur webhook.
        config: Configuration SARA chargée.
        state: Dictionnaire partagé pour fps_smooth, frame_count, theme_idx.
    """
    n_frames = config.general_detection.run_every_n_frames
    motion_threshold = config.model.motion_threshold
    prev_gray: Optional[np.ndarray] = None
    last_weapon_detections: list = []
    last_general_detections: list = []
    weapon_history: deque = deque(maxlen=60)
    themes = ["normal", "night", "high_vis"]
    frame_count = 0
    fps_smooth = 0.0

    while not stop_event.is_set():
        try:
            frame = raw_q.get(timeout=0.1)
        except queue.Empty:
            continue

        t0 = time.perf_counter()
        frame_count += 1
        state["frame_count"] = frame_count

        # Détection de mouvement
        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        motion_score = float(cv2.absdiff(prev_gray, curr_gray).mean()) if prev_gray is not None else 999.0
        skip_inference = motion_threshold > 0 and motion_score < motion_threshold
        prev_gray = curr_gray

        if not skip_inference:
            try:
                last_weapon_detections = detector.detect(frame)
            except Exception as e:
                logger.log_event("ERREUR_INFERENCE", str(e))
                last_weapon_detections = []

            if general_detector and frame_count % n_frames == 0:
                try:
                    last_general_detections = general_detector.detect(frame)
                except Exception as e:
                    logger.log_event("ERREUR_GENERAL", str(e))
                    last_general_detections = []

        weapon_detections = last_weapon_detections
        weapon_history.append(len(weapon_detections))

        for det in weapon_detections:
            logger.log_detection(
                frame_number=frame_count,
                bbox=det.bbox,
                confidence=det.confidence,
                class_name=det.class_name,
            )
            webhook.notify(
                class_name=det.class_name,
                confidence=det.confidence,
                bbox=det.bbox,
                frame_number=frame_count,
            )

        if weapon_detections and config.logging.save_frames:
            logger.save_frame(frame, frame_count)

        # Clip forensique
        logger.push_clip_frame(frame, bool(weapon_detections))

        if weapon_detections:
            primary = weapon_detections[0]
            alert_system.trigger(
                class_name=primary.class_name,
                n_weapons=len(weapon_detections),
            )

        # Mode alerte persistante
        if config.alert.persistent:
            alert_system.set_weapon_active(bool(weapon_detections))

        theme_idx = state.get("theme_idx", 0)
        current_theme = themes[theme_idx]
        annotated = frame.copy()
        if config.alert.visual:
            annotated = AlertSystem.draw_alert_overlay(
                annotated,
                weapon_detections=weapon_detections,
                general_detections=last_general_detections,
                theme=current_theme,
            )

        elapsed = time.perf_counter() - t0
        fps_smooth = 0.9 * fps_smooth + 0.1 * (1.0 / elapsed if elapsed > 0 else 0.0)
        state["fps_smooth"] = fps_smooth

        _draw_status_bar(annotated, fps_smooth, len(weapon_detections), detector._device, skip_inference)
        _draw_history_graph(annotated, weapon_history)

        # Mise à jour shared_state pour le dashboard WebSocket
        frame_jpeg: Optional[bytes] = None
        if frame_count % 5 == 0:  # Encode 1 frame sur 5 pour le dashboard (~5 fps stream)
            ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 55])
            if ok:
                frame_jpeg = buf.tobytes()
        shared_state.update(
            fps=fps_smooth,
            n_weapons=len(weapon_detections),
            detections=weapon_detections,
            device=detector._device,
            frame_jpeg=frame_jpeg,
        )

        try:
            display_q.put_nowait(annotated)
        except queue.Full:
            pass


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────
def main() -> None:
    """Lance le pipeline de détection en temps réel (3 threads)."""
    config = load_config()

    config_errors = validate_config(config)
    if config_errors:
        for err in config_errors:
            print(f"[CONFIG] ERREUR: {err}", file=sys.stderr)
        sys.exit(1)

    res = (config.stream.resolution.width, config.stream.resolution.height)

    logger = DetectionLogger(
        output_dir=config.logging.output_dir,
        level=config.logging.level,
        save_frames=config.logging.save_frames,
        frame_output_dir=config.logging.frame_output_dir,
        clip_enabled=config.logging.clip_enabled,
        clip_pre_seconds=config.logging.clip_pre_seconds,
        clip_post_seconds=config.logging.clip_post_seconds,
        stream_fps=float(config.stream.fps_target),
        resolution=res,
    )
    logger.log_event("DÉMARRAGE", "Initialisation de SARA")

    # Signaler à l'API qu'elle tourne en mode intégré (évite un double Detector)
    shared_state.set_integrated_mode()

    # Lancement de l'API FastAPI dans un thread daemon
    api_thread = threading.Thread(target=_run_api, daemon=True, name="api")
    api_thread.start()
    logger.log_event("API", "Dashboard disponible sur http://localhost:8000/dashboard")

    try:
        detector = Detector(config.model)
    except FileNotFoundError as e:
        logger.log_event("ERREUR", str(e))
        sys.exit(1)

    general_detector = None
    if config.general_detection.enabled:
        try:
            general_cfg = ModelConfig(
                weights_path=config.general_detection.weights_path,
                fallback_weights=config.model.fallback_weights,
                confidence_threshold=config.general_detection.confidence_threshold,
                device=config.model.device,
            )
            general_detector = Detector(general_cfg)
            logger.log_event("PRÊT", f"Détection générale activée ({config.general_detection.weights_path})")
        except FileNotFoundError:
            logger.log_event("AVERTISSEMENT", "Modèle général introuvable — contours désactivés")

    alert_system = AlertSystem(config.alert)
    webhook = WebhookNotifier(config.webhook)
    stream = VideoStream(config.stream)

    if not stream.open():
        logger.log_event("ERREUR", "Impossible d'ouvrir la source vidéo")
        sys.exit(1)

    logger.log_event("PRÊT", f"Source: {config.stream.source} | Device: {detector._device}")

    cv2.namedWindow("SARA", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("SARA", res[0], res[1])

    raw_q: queue.Queue = queue.Queue(maxsize=2)
    display_q: queue.Queue = queue.Queue(maxsize=2)
    stop_event = threading.Event()
    themes = ["normal", "night", "high_vis"]
    theme_idx = themes.index(config.alert.theme) if config.alert.theme in themes else 0
    state = {"fps_smooth": 0.0, "frame_count": 0, "theme_idx": theme_idx}

    t_reader = threading.Thread(
        target=_reader_thread,
        args=(stream, raw_q, stop_event),
        daemon=True,
    )
    t_worker = threading.Thread(
        target=_worker_thread,
        args=(raw_q, display_q, stop_event, detector, general_detector,
              alert_system, logger, webhook, config, state),
        daemon=True,
    )

    t_reader.start()
    t_worker.start()

    frame_delay_ms = max(1, int(stream.get_frame_delay() * 1000))
    last_frame: Optional[np.ndarray] = None

    try:
        while not stop_event.is_set():
            try:
                last_frame = display_q.get(timeout=0.05)
            except queue.Empty:
                pass

            if last_frame is not None:
                cv2.imshow("SARA", last_frame)

            key = cv2.waitKey(frame_delay_ms) & 0xFF
            if key == ord("q"):
                stop_event.set()
                break
            if key in (ord("t"), ord("T")):
                state["theme_idx"] = (state["theme_idx"] + 1) % len(themes)
                logger.log_event("THÈME", f"Thème : {themes[state['theme_idx']]}")

    except KeyboardInterrupt:
        logger.log_event("ARRÊT", "Interruption clavier")
    finally:
        stop_event.set()
        alert_system.stop()
        t_reader.join(timeout=2)
        t_worker.join(timeout=2)
        stream.release()
        cv2.destroyAllWindows()
        logger.log_event("ARRÊT", "SARA arrêté proprement")


def _draw_status_bar(
    frame: np.ndarray,
    fps: float,
    n_weapons: int,
    device: str,
    skipped: bool = False,
) -> None:
    """Dessine une barre de statut semi-transparente en bas de la frame.

    Args:
        frame: Image BGR à annoter (modifiée en place).
        fps: FPS courant lissé.
        n_weapons: Nombre d'armes détectées sur la frame.
        device: Device d'inférence utilisé.
        skipped: True si l'inférence a été skippée (mouvement faible).
    """
    h, w = frame.shape[:2]
    bar_h = 28
    roi = frame[h - bar_h:h, 0:w]
    bg = np.full_like(roi, (20, 20, 20))
    cv2.addWeighted(bg, 0.65, roi, 0.35, 0, roi)
    frame[h - bar_h:h, 0:w] = roi

    skip_tag = " [SKIP]" if skipped else ""
    color = (0, 80, 255) if n_weapons > 0 else (180, 180, 180)
    status = f"FPS: {fps:5.1f}  |  Armes: {n_weapons}  |  {device.upper()}{skip_tag}"
    cv2.putText(frame, status, (10, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


def _draw_history_graph(frame: np.ndarray, history: deque) -> None:
    """Dessine un mini-graphe de l'historique des détections (coin bas-droit).

    Args:
        frame: Image BGR à annoter (modifiée en place).
        history: Deque des N dernières valeurs de n_weapons.
    """
    if len(history) < 2:
        return

    h, w = frame.shape[:2]
    gw, gh = 150, 60
    margin = 8
    gx = w - gw - margin
    gy = h - gh - 36

    roi = frame[gy:gy + gh, gx:gx + gw]
    bg = np.full_like(roi, (20, 20, 20))
    cv2.addWeighted(bg, 0.60, roi, 0.40, 0, roi)
    frame[gy:gy + gh, gx:gx + gw] = roi

    vals = list(history)
    max_val = max(max(vals), 1)
    n = len(vals)
    pts = []
    for i, v in enumerate(vals):
        px = gx + int(i / (n - 1) * (gw - 1))
        py = gy + gh - 2 - int(v / max_val * (gh - 4))
        pts.append((px, py))

    for i in range(len(pts) - 1):
        color = (0, 80, 255) if vals[i] > 0 else (80, 80, 80)
        cv2.line(frame, pts[i], pts[i + 1], color, 1)

    cv2.putText(
        frame, "Armes/frame", (gx + 2, gy + 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.30, (150, 150, 150), 1, cv2.LINE_AA,
    )


if __name__ == "__main__":
    main()
