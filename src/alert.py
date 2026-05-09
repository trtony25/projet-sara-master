"""Système d'alertes non-bloquant pour SARA."""

import threading
import time
import wave
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.config import AlertConfig

# Fréquences sonores par classe d'arme (Hz)
# Le modèle HuggingFace retourne uniquement "Gun" — les autres entrées
# restent en fallback pour compatibilité avec un modèle fine-tuné.
_CLASS_FREQS: dict[str, float] = {
    "gun": 880.0,
    "firearm": 880.0,
    "weapon": 880.0,
    "arme": 880.0,
}
_DEFAULT_FREQ = 880.0

# Couleurs boîtes par seuil de confiance : (seuil_min, BGR)
_CONF_COLORS = [
    (0.80, (0, 220, 0)),    # vert  > 80 %
    (0.60, (0, 165, 255)),  # orange 60-80 %
    (0.00, (0, 0, 230)),    # rouge  < 60 %
]

# Palettes visuelles selon le thème
_THEMES: dict[str, dict] = {
    "normal": {
        "weapon_box": (0, 0, 230),
        "general_box": (0, 200, 0),
        "weapon_label_bg": (0, 0, 180),
        "general_label_bg": (0, 160, 0),
        "banner_bg": (0, 0, 180),
    },
    "night": {
        "weapon_box": (255, 200, 0),
        "general_box": (0, 255, 200),
        "weapon_label_bg": (180, 140, 0),
        "general_label_bg": (0, 180, 140),
        "banner_bg": (180, 100, 0),
    },
    "high_vis": {
        "weapon_box": (0, 255, 255),
        "general_box": (0, 255, 0),
        "weapon_label_bg": (0, 180, 180),
        "general_label_bg": (0, 180, 0),
        "banner_bg": (0, 200, 200),
    },
}


def _generate_wav(path: Path, freq: float, duration: float = 0.35) -> None:
    """Génère un fichier WAV sinusoïdal simple sans dépendance externe.

    Args:
        path: Chemin de destination du fichier WAV.
        freq: Fréquence fondamentale en Hz.
        duration: Durée du son en secondes.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    sample_rate = 44100
    n_samples = int(sample_rate * duration)
    t = np.linspace(0, duration, n_samples, endpoint=False)
    # Enveloppe ADSR simplifiée : fade-in 5% + fade-out 15%
    envelope = np.ones(n_samples)
    fade_in = int(n_samples * 0.05)
    fade_out = int(n_samples * 0.15)
    envelope[:fade_in] = np.linspace(0, 1, fade_in)
    envelope[-fade_out:] = np.linspace(1, 0, fade_out)
    signal = (np.sin(2 * np.pi * freq * t) * envelope * 32767 * 0.8).astype(np.int16)
    with wave.open(str(path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(signal.tobytes())


class AlertSystem:
    """Déclenche des alertes sonores et visuelles de manière non-bloquante.

    En mode persistant (`config.persistent = True`), le son se rejoue
    automatiquement tant qu'une menace est active. Appeler
    `set_weapon_active(False)` pour stopper la boucle.
    """

    def __init__(self, config: AlertConfig) -> None:
        """Initialise le système d'alerte.

        Args:
            config: Configuration des alertes (son, visuel, cooldown).
        """
        self.config = config
        self._last_alert_time: float = 0.0
        self._lock = threading.Lock()
        self._class_sounds: dict[str, Path] = {}

        # État pour le mode persistant
        self._weapon_active: bool = False
        self._stop_persistent = threading.Event()
        self._persistent_thread: Optional[threading.Thread] = None

        if config.enabled and config.sound_file:
            self._prepare_sounds()

        if config.enabled and config.persistent:
            self._start_persistent_loop()

    def _prepare_sounds(self) -> None:
        """Prépare les fichiers WAV par classe, en les générant si absents."""
        base = Path(self.config.sound_file)
        base.parent.mkdir(parents=True, exist_ok=True)

        # Son par défaut
        if not base.exists():
            _generate_wav(base, _DEFAULT_FREQ)

        # Sons spécifiques par classe
        unique_classes = {cls: freq for cls, freq in _CLASS_FREQS.items()}
        for cls, freq in unique_classes.items():
            cls_path = base.parent / f"alert_{cls.replace('-', '_')}.wav"
            if not cls_path.exists():
                _generate_wav(cls_path, freq)
            self._class_sounds[cls] = cls_path

    def _dynamic_cooldown(self, n_weapons: int) -> float:
        """Calcule le cooldown selon le nombre d'armes détectées.

        Args:
            n_weapons: Nombre d'armes sur la frame courante.

        Returns:
            Durée du cooldown en secondes.
        """
        if n_weapons >= 3:
            return 1.0
        if n_weapons == 2:
            return 3.0
        return float(self.config.cooldown_seconds)

    def trigger(self, class_name: str = "arme", n_weapons: int = 1) -> None:
        """Déclenche une alerte si le cooldown est écoulé.

        Args:
            class_name: Classe de l'arme détectée (pour le son différencié).
            n_weapons: Nombre total d'armes détectées (pour l'escalade sonore).
        """
        if not self.config.enabled:
            return

        cooldown = self._dynamic_cooldown(n_weapons)
        with self._lock:
            if (time.time() - self._last_alert_time) < cooldown:
                return
            self._last_alert_time = time.time()

        if self.config.sound_file:
            sound_path = self._class_sounds.get(
                class_name.lower(),
                Path(self.config.sound_file),
            )
            threading.Thread(target=self._play_sound, args=(sound_path,), daemon=True).start()

    def set_weapon_active(self, active: bool) -> None:
        """Notifie le système si une arme est actuellement détectée.

        Utilisé uniquement en mode persistant pour démarrer/stopper
        la boucle sonore automatique.

        Args:
            active: True si une arme est présente, False sinon.
        """
        self._weapon_active = active

    def _start_persistent_loop(self) -> None:
        """Démarre le thread de répétition sonore persistante."""
        self._stop_persistent.clear()
        self._persistent_thread = threading.Thread(
            target=self._persistent_loop, daemon=True
        )
        self._persistent_thread.start()

    def _persistent_loop(self) -> None:
        """Rejoue le son en boucle tant qu'une arme est active."""
        while not self._stop_persistent.is_set():
            if self._weapon_active and self.config.sound_file:
                sound_path = Path(self.config.sound_file)
                self._play_sound(sound_path)
                time.sleep(max(0.5, min(self._dynamic_cooldown(1), 2.0)))
            else:
                time.sleep(0.2)

    def stop(self) -> None:
        """Arrête proprement le thread persistant si actif."""
        self._stop_persistent.set()
        if self._persistent_thread:
            self._persistent_thread.join(timeout=1)

    def _play_sound(self, sound_path: Path) -> None:
        """Joue le fichier audio d'alerte (non-bloquant).

        Args:
            sound_path: Chemin vers le fichier WAV à jouer.
        """
        if not sound_path.exists():
            sound_path = Path(self.config.sound_file)
        if not sound_path.exists():
            return
        try:
            import platform
            system = platform.system()
            if system == "Windows":
                import winsound
                winsound.PlaySound(str(sound_path), winsound.SND_FILENAME | winsound.SND_ASYNC)
            elif system == "Darwin":
                import subprocess
                subprocess.Popen(["afplay", str(sound_path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                import subprocess
                subprocess.Popen(["aplay", "-q", str(sound_path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass

    @staticmethod
    def draw_alert_overlay(
        frame: np.ndarray,
        weapon_detections: list,
        general_detections: list | None = None,
        theme: str = "normal",
    ) -> np.ndarray:
        """Dessine les boîtes englobantes et le bandeau d'alerte sur la frame.

        Boîtes avec coins en L + badge confidence coloré.
        Bannière d'alerte clignotante à 2 Hz.

        Args:
            frame: Image BGR sur laquelle dessiner (modifiée en place).
            weapon_detections: Détections d'armes — boîtes rouges + alerte.
            general_detections: Toutes les autres détections — boîtes vertes.
            theme: Thème visuel ("normal", "night", "high_vis").

        Returns:
            Frame annotée.
        """
        h, w = frame.shape[:2]
        palette = _THEMES.get(theme, _THEMES["normal"])

        # Boîtes vertes — détections générales
        for det in (general_detections or []):
            x1, y1, x2, y2 = [int(c) for c in det.bbox]
            _draw_l_corners(frame, x1, y1, x2, y2, palette["general_box"], thickness=2)
            label = f"{det.class_name}  {det.confidence:.0%}"
            _draw_label(frame, label, x1, y1, w, h, color=palette["general_label_bg"])

        # Boîtes armes — couleur selon confidence + coins en L
        for det in weapon_detections:
            x1, y1, x2, y2 = [int(c) for c in det.bbox]
            box_color = _confidence_color(det.confidence, theme)
            thickness = 3 if det.confidence >= 0.70 else 2
            _draw_l_corners(frame, x1, y1, x2, y2, box_color, thickness=thickness)
            label = f"{det.class_name.upper()}  {det.confidence:.0%}"
            _draw_label(frame, label, x1, y1, w, h, color=palette["weapon_label_bg"])

        # Bannière d'alerte clignotante (2 Hz)
        if weapon_detections:
            blink_on = (time.time() % 0.5) < 0.25
            alpha = 0.80 if blink_on else 0.30
            banner_h = 44
            roi = frame[0:banner_h, 0:w]
            bg = np.full_like(roi, palette["banner_bg"])
            cv2.addWeighted(bg, alpha, roi, 1.0 - alpha, 0, roi)
            frame[0:banner_h, 0:w] = roi
            cv2.putText(
                frame, "[!] ALERTE - ARME DETECTEE",
                (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA,
            )

        return frame


def _confidence_color(confidence: float, theme: str = "normal") -> tuple:
    """Retourne la couleur BGR correspondant au niveau de confiance.

    En mode "normal" : vert > 80%, orange 60-80%, rouge < 60%.
    En mode "night" / "high_vis" : utilise la couleur de boîte du thème.

    Args:
        confidence: Score de confiance entre 0 et 1.
        theme: Thème visuel courant.

    Returns:
        Tuple BGR.
    """
    if theme != "normal":
        return _THEMES.get(theme, _THEMES["normal"])["weapon_box"]
    for threshold, color in _CONF_COLORS:
        if confidence >= threshold:
            return color
    return _CONF_COLORS[-1][1]


def _draw_l_corners(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple,
    thickness: int = 2,
    corner_len: int = 15,
) -> None:
    """Dessine 4 coins en L autour d'une boîte englobante.

    Args:
        frame: Image BGR à annoter.
        x1, y1, x2, y2: Coordonnées de la boîte.
        color: Couleur BGR des segments.
        thickness: Épaisseur des traits.
        corner_len: Longueur de chaque bras du L en pixels.
    """
    # Coin haut-gauche
    cv2.line(frame, (x1, y1), (x1 + corner_len, y1), color, thickness)
    cv2.line(frame, (x1, y1), (x1, y1 + corner_len), color, thickness)
    # Coin haut-droit
    cv2.line(frame, (x2, y1), (x2 - corner_len, y1), color, thickness)
    cv2.line(frame, (x2, y1), (x2, y1 + corner_len), color, thickness)
    # Coin bas-gauche
    cv2.line(frame, (x1, y2), (x1 + corner_len, y2), color, thickness)
    cv2.line(frame, (x1, y2), (x1, y2 - corner_len), color, thickness)
    # Coin bas-droit
    cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color, thickness)
    cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color, thickness)


def _draw_label(
    frame: np.ndarray,
    label: str,
    x: int,
    y: int,
    frame_width: int,
    frame_height: int,
    color: tuple,
) -> None:
    """Dessine une étiquette avec fond semi-transparent, clampée dans le cadre.

    Args:
        frame: Image BGR à annoter.
        label: Texte à afficher.
        x: Coordonnée x gauche de la boîte de détection.
        y: Coordonnée y haute de la boîte de détection.
        frame_width: Largeur de la frame pour le clamping horizontal.
        frame_height: Hauteur de la frame pour le clamping vertical.
        color: Couleur BGR du fond de l'étiquette.
    """
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
    (tw, th), baseline = cv2.getTextSize(label, font, scale, thick)

    lx1 = x
    lx2 = min(x + tw + 8, frame_width)
    ly1 = max(0, y - th - baseline - 6)
    ly2 = min(y, frame_height)

    if ly2 <= ly1 or lx2 <= lx1:
        return

    roi = frame[ly1:ly2, lx1:lx2]
    bg = np.full_like(roi, color)
    cv2.addWeighted(bg, 0.75, roi, 0.25, 0, roi)
    frame[ly1:ly2, lx1:lx2] = roi

    cv2.putText(frame, label, (lx1 + 4, ly2 - baseline - 2),
                font, scale, (255, 255, 255), thick, cv2.LINE_AA)
