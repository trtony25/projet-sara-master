"""Tests unitaires pour le système d'alertes."""

import time
import unittest
from unittest.mock import patch

import numpy as np

from src.alert import AlertSystem
from src.config import AlertConfig
from src.detector import Detection


class TestAlertSystem(unittest.TestCase):
    """Tests pour le système d'alerte non-bloquant."""

    def setUp(self) -> None:
        """Prépare une configuration d'alerte pour les tests."""
        self.config = AlertConfig(
            enabled=True,
            sound_file="fake.wav",
            visual=True,
            cooldown_seconds=2,
        )
        self.alert = AlertSystem(self.config)

    def test_cooldown_prevents_repeat(self) -> None:
        """Vérifie que le cooldown empêche les alertes répétées."""
        with patch.object(self.alert, "_play_sound"):
            self.alert.trigger()  # Première alerte — passe
            first_time = self.alert._last_alert_time
            self.alert.trigger()  # Deuxième alerte dans le cooldown — ignorée
            self.assertEqual(self.alert._last_alert_time, first_time)

    def test_cooldown_expires(self) -> None:
        """Vérifie que le cooldown expire correctement après la durée configurée."""
        self.alert._last_alert_time = time.time() - 10  # Cooldown expiré (2s configuré)
        with patch.object(self.alert, "_play_sound"):
            self.alert.trigger()
            self.assertGreater(self.alert._last_alert_time, time.time() - 1)

    def test_disabled_alert_does_nothing(self) -> None:
        """Vérifie qu'une alerte désactivée ne déclenche rien."""
        self.config.enabled = False
        alert = AlertSystem(self.config)
        alert.trigger()  # Ne doit pas lever d'exception

    def test_draw_alert_overlay_weapon_only(self) -> None:
        """Vérifie que l'overlay arme seule est dessiné sans erreur."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        det = Detection(
            bbox=[100.0, 100.0, 200.0, 200.0],
            confidence=0.75,
            class_id=0,
            class_name="arme",
        )
        result = AlertSystem.draw_alert_overlay(frame, weapon_detections=[det])
        self.assertEqual(result.shape, (480, 640, 3))

    def test_draw_alert_overlay_with_general(self) -> None:
        """Vérifie que l'overlay mixte armes + général fonctionne."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        weapon = Detection(bbox=[10.0, 10.0, 100.0, 100.0], confidence=0.9, class_id=0, class_name="arme")
        general = Detection(bbox=[200.0, 200.0, 300.0, 300.0], confidence=0.7, class_id=1, class_name="person")
        result = AlertSystem.draw_alert_overlay(frame, weapon_detections=[weapon], general_detections=[general])
        self.assertEqual(result.shape, (480, 640, 3))

    def test_draw_alert_overlay_no_alert_when_no_weapons(self) -> None:
        """Vérifie que le bandeau n'apparait pas sans arme."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        general = Detection(bbox=[200.0, 200.0, 300.0, 300.0], confidence=0.7, class_id=1, class_name="person")
        frame_before = frame.copy()
        AlertSystem.draw_alert_overlay(frame, weapon_detections=[], general_detections=[general])
        # Le bandeau rouge (0,0,180) en haut ne doit pas apparaître
        self.assertFalse(np.array_equal(frame[:44], np.full_like(frame[:44], (0, 0, 180))))


if __name__ == "__main__":
    unittest.main()
