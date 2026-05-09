"""Tests unitaires pour le logger de détections."""

import json
import tempfile
import unittest
from pathlib import Path

from src.logger import DetectionLogger


def _read_jsonl(path: Path) -> list[dict]:
    """Lit un fichier JSONL et retourne la liste des entrées."""
    entries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


class TestDetectionLogger(unittest.TestCase):
    """Tests pour le logger JSONL structuré."""

    def setUp(self) -> None:
        """Crée un répertoire temporaire pour les logs de test."""
        self.temp_dir = tempfile.mkdtemp()
        self.logger = DetectionLogger(output_dir=self.temp_dir)

    def test_log_detection_creates_file(self) -> None:
        """Vérifie qu'un fichier de log JSONL est créé après une détection."""
        self.logger.log_detection(
            frame_number=1,
            bbox=[100.0, 200.0, 300.0, 400.0],
            confidence=0.85,
            class_name="arme",
        )

        log_files = list(Path(self.temp_dir).glob("detections_*.jsonl"))
        self.assertEqual(len(log_files), 1)

    def test_log_detection_content(self) -> None:
        """Vérifie le contenu d'une entrée de log."""
        self.logger.log_detection(
            frame_number=42,
            bbox=[10.0, 20.0, 30.0, 40.0],
            confidence=0.92,
        )

        log_files = list(Path(self.temp_dir).glob("detections_*.jsonl"))
        data = _read_jsonl(log_files[0])

        self.assertEqual(len(data), 1)
        entry = data[0]
        self.assertEqual(entry["frame"], 42)
        self.assertAlmostEqual(entry["confidence"], 0.92, places=2)
        self.assertIn("timestamp", entry)
        self.assertEqual(entry["class"], "arme")

    def test_multiple_detections_append(self) -> None:
        """Vérifie que plusieurs détections s'ajoutent au même fichier."""
        for i in range(3):
            self.logger.log_detection(
                frame_number=i,
                bbox=[0.0, 0.0, 10.0, 10.0],
                confidence=0.7,
            )

        log_files = list(Path(self.temp_dir).glob("detections_*.jsonl"))
        data = _read_jsonl(log_files[0])

        self.assertEqual(len(data), 3)


if __name__ == "__main__":
    unittest.main()
