"""Tests unitaires pour le module de détection."""

import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from src.config import ModelConfig
from src.detector import Detection, Detector


class TestDetection(unittest.TestCase):
    """Tests pour la dataclass Detection."""

    def test_creation(self) -> None:
        """Vérifie la création d'une détection."""
        det = Detection(
            bbox=[100.0, 200.0, 300.0, 400.0],
            confidence=0.85,
            class_id=0,
            class_name="arme",
        )
        self.assertEqual(det.class_name, "arme")
        self.assertAlmostEqual(det.confidence, 0.85)
        self.assertEqual(len(det.bbox), 4)


class TestDetector(unittest.TestCase):
    """Tests pour le détecteur YOLOv8."""

    @patch("src.detector.YOLO")
    @patch("src.detector.Path.exists", return_value=True)
    def test_detect_returns_list(self, mock_exists: MagicMock, mock_yolo: MagicMock) -> None:
        """Vérifie que detect() retourne une liste de détections."""
        mock_model = MagicMock()
        mock_yolo.return_value = mock_model

        mock_box = MagicMock()
        mock_box.xyxy = [np.array([10, 20, 30, 40])]
        mock_box.conf = [np.array(0.9)]
        mock_box.cls = [np.array(0)]

        mock_result = MagicMock()
        mock_result.boxes = [mock_box]
        mock_result.names = {0: "arme"}
        mock_model.return_value = [mock_result]

        config = ModelConfig(weights_path="fake.pt")
        detector = Detector(config)

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        detections = detector.detect(frame)

        self.assertIsInstance(detections, list)
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0].class_name, "arme")

    @patch("src.detector.Path.exists", return_value=False)
    def test_missing_weights_raises(self, mock_exists: MagicMock) -> None:
        """Vérifie qu'une erreur est levée si les poids sont absents."""
        config = ModelConfig(weights_path="missing.pt", fallback_weights="also_missing.pt")
        with self.assertRaises(FileNotFoundError):
            Detector(config)


if __name__ == "__main__":
    unittest.main()
