"""Chargement et validation de la configuration SARA."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

import yaml


@dataclass
class ModelConfig:
    """Configuration du modèle de détection principal."""

    weights_path: str = "models/pretrained/firearm_detection.pt"
    fallback_weights: str = "models/pretrained/firearm_detection.pt"
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45
    device: str = "auto"
    weapon_classes: list = field(default_factory=lambda: ["Gun"])
    tracking_enabled: bool = False
    motion_threshold: float = 2.0
    watchdog_enabled: bool = True


@dataclass
class GeneralDetectionConfig:
    """Configuration du modèle de détection générale (contours verts)."""

    enabled: bool = False
    weights_path: str = "models/pretrained/yolov8n.pt"
    confidence_threshold: float = 0.5
    run_every_n_frames: int = 3


@dataclass
class ResolutionConfig:
    """Résolution du flux vidéo."""

    width: int = 640
    height: int = 480


@dataclass
class StreamConfig:
    """Configuration du flux vidéo."""

    source: Union[int, str] = 0
    fps_target: int = 25
    resolution: ResolutionConfig = field(default_factory=ResolutionConfig)
    buffer_size: int = 1
    max_retries: int = 5
    reconnect_backoff: float = 1.0


@dataclass
class AlertConfig:
    """Configuration du système d'alerte."""

    enabled: bool = True
    sound_file: str = "assets/alert.wav"
    visual: bool = True
    cooldown_seconds: int = 5
    theme: str = "normal"
    persistent: bool = False


@dataclass
class LoggingConfig:
    """Configuration de la journalisation."""

    output_dir: str = "logs"
    level: str = "INFO"
    save_frames: bool = False
    frame_output_dir: str = "logs/frames"
    clip_enabled: bool = False
    clip_pre_seconds: int = 3
    clip_post_seconds: int = 5


@dataclass
class WebhookConfig:
    """Configuration des webhooks de notification."""

    enabled: bool = False
    url: str = ""
    secret: str = ""
    min_confidence: float = 0.6


@dataclass
class SaraConfig:
    """Configuration globale de SARA."""

    model: ModelConfig = field(default_factory=ModelConfig)
    general_detection: GeneralDetectionConfig = field(default_factory=GeneralDetectionConfig)
    stream: StreamConfig = field(default_factory=StreamConfig)
    alert: AlertConfig = field(default_factory=AlertConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    webhook: WebhookConfig = field(default_factory=WebhookConfig)


def validate_config(config: SaraConfig) -> list[str]:
    """Valide les valeurs de configuration et retourne la liste des erreurs.

    Args:
        config: Instance de SaraConfig à valider.

    Returns:
        Liste de messages d'erreur. Vide si la configuration est valide.
    """
    errors: list[str] = []

    # Seuils modèle
    if not (0.0 < config.model.confidence_threshold <= 1.0):
        errors.append(
            f"model.confidence_threshold hors plage (0, 1] : {config.model.confidence_threshold}"
        )
    if not (0.0 < config.model.iou_threshold <= 1.0):
        errors.append(
            f"model.iou_threshold hors plage (0, 1] : {config.model.iou_threshold}"
        )

    # Seuil détection générale
    if not (0.0 < config.general_detection.confidence_threshold <= 1.0):
        errors.append(
            f"general_detection.confidence_threshold hors plage (0, 1] : "
            f"{config.general_detection.confidence_threshold}"
        )

    # FPS
    if config.stream.fps_target <= 0:
        errors.append(f"stream.fps_target doit être > 0 : {config.stream.fps_target}")

    # Résolution
    if config.stream.resolution.width <= 0 or config.stream.resolution.height <= 0:
        errors.append(
            f"stream.resolution invalide : "
            f"{config.stream.resolution.width}x{config.stream.resolution.height}"
        )

    # Cooldown
    if config.alert.cooldown_seconds < 0:
        errors.append(
            f"alert.cooldown_seconds doit être >= 0 : {config.alert.cooldown_seconds}"
        )

    # Thème
    valid_themes = {"normal", "night", "high_vis"}
    if config.alert.theme not in valid_themes:
        errors.append(
            f"alert.theme invalide : '{config.alert.theme}'. Valeurs acceptées : {valid_themes}"
        )

    return errors


def load_config(config_path: str = "config/config.yaml") -> SaraConfig:
    """Charge la configuration depuis un fichier YAML.

    Args:
        config_path: Chemin vers le fichier de configuration.

    Returns:
        Instance de SaraConfig avec les valeurs chargées.
    """
    path = Path(config_path)
    if not path.exists():
        return SaraConfig()

    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    model_raw = raw.get("model", {})
    general_raw = raw.get("general_detection", {})
    stream_raw = raw.get("stream", {})
    alert_raw = raw.get("alert", {})
    logging_raw = raw.get("logging", {})
    webhook_raw = raw.get("webhook", {})

    resolution_raw = stream_raw.pop("resolution", {})
    resolution = ResolutionConfig(**resolution_raw)

    return SaraConfig(
        model=ModelConfig(**model_raw),
        general_detection=GeneralDetectionConfig(**general_raw),
        stream=StreamConfig(**stream_raw, resolution=resolution),
        alert=AlertConfig(**alert_raw),
        logging=LoggingConfig(**logging_raw),
        webhook=WebhookConfig(**webhook_raw),
    )
