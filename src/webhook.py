"""Envoi de webhooks HMAC-SHA256 lors des détections d'armes."""

import hashlib
import hmac
import json
import threading
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Optional

from src.config import WebhookConfig


class WebhookNotifier:
    """Envoie des notifications HTTP POST signées sur chaque détection d'arme.

    Le payload JSON est signé via HMAC-SHA256 avec la clé configurée.
    L'envoi est asynchrone (thread daemon) pour ne pas bloquer la boucle vidéo.
    """

    def __init__(self, config: WebhookConfig) -> None:
        """Initialise le notificateur webhook.

        Args:
            config: Configuration du webhook (url, secret, min_confidence).
        """
        self.config = config

    def notify(
        self,
        class_name: str,
        confidence: float,
        bbox: list[float],
        frame_number: int = 0,
    ) -> None:
        """Envoie une notification webhook si le seuil de confiance est atteint.

        Args:
            class_name: Classe de l'arme détectée.
            confidence: Score de confiance entre 0 et 1.
            bbox: Boîte englobante [x1, y1, x2, y2].
            frame_number: Numéro de la frame source.
        """
        if not self.config.enabled or not self.config.url:
            return
        if confidence < self.config.min_confidence:
            return

        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "frame": frame_number,
            "class": class_name,
            "confidence": round(confidence, 4),
            "bbox": [round(c, 2) for c in bbox],
        }
        threading.Thread(
            target=self._send,
            args=(payload,),
            daemon=True,
        ).start()

    def _send(self, payload: dict) -> None:
        """Exécute l'envoi HTTP POST dans un thread daemon.

        Le header X-SARA-Signature contient `sha256=<hmac_hex>`.

        Args:
            payload: Données JSON à envoyer.
        """
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        signature = self._sign(body)

        req = urllib.request.Request(
            url=self.config.url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "X-SARA-Signature": f"sha256={signature}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=5):
                pass
        except (urllib.error.URLError, Exception):
            pass

    def _sign(self, body: bytes) -> str:
        """Calcule la signature HMAC-SHA256 du body.

        Args:
            body: Corps de la requête en bytes.

        Returns:
            Signature hexadécimale.
        """
        secret = self.config.secret.encode("utf-8") if self.config.secret else b""
        return hmac.new(secret, body, hashlib.sha256).hexdigest()
