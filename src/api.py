"""API REST + WebSocket FastAPI pour SARA."""

import asyncio
import csv
import hashlib
import io
import json
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, AsyncGenerator

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, HTTPException, Security, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles

from src.config import load_config, validate_config
from src.detector import Detector
from src.logger import DetectionLogger
from src.shared_state import state as shared_state

_detector: Detector | None = None
_logger: DetectionLogger | None = None
_api_key_hashes: set[str] = set()

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

_STATIC_DIR = Path(__file__).parent / "static"
_DASHBOARD_HTML = _STATIC_DIR / "index.html"


def _load_api_keys() -> set[str]:
    raw = os.environ.get("SARA_API_KEYS", "")
    keys = [k.strip() for k in raw.split(",") if k.strip()]
    return {hashlib.sha256(k.encode()).hexdigest() for k in keys}


async def _verify_api_key(key: Annotated[str | None, Security(_api_key_header)]) -> None:
    if not _api_key_hashes:
        return
    if not key:
        raise HTTPException(status_code=401, detail="Clé API manquante")
    if hashlib.sha256(key.encode()).hexdigest() not in _api_key_hashes:
        raise HTTPException(status_code=401, detail="Clé API invalide")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    global _detector, _logger, _api_key_hashes
    config = load_config()
    errors = validate_config(config)
    if errors:
        for err in errors:
            print(f"[CONFIG] ERREUR: {err}")

    _api_key_hashes = _load_api_keys()

    # Le Detector est créé ici uniquement quand l'API est lancée seule (uvicorn direct).
    # Quand main.py lance l'API en thread daemon, il appelle shared_state.set_integrated_mode()
    # avant — on évite ainsi un double chargement du modèle en mémoire.
    if not shared_state.is_integrated():
        _detector = Detector(config.model)

    _logger = DetectionLogger(
        output_dir=config.logging.output_dir,
        level=config.logging.level,
        save_frames=config.logging.save_frames,
        frame_output_dir=config.logging.frame_output_dir,
    )
    _logger.log_event("API_DÉMARRAGE", "Serveur SARA prêt")
    yield
    _logger.log_event("API_ARRÊT", "Serveur SARA arrêté")


app = FastAPI(
    title="SARA API",
    description="Système Autonome de Reconnaissance d'Armes",
    version="1.2.0",
    lifespan=lifespan,
)


# ─────────────────────────────────────────────
#  Dashboard
# ─────────────────────────────────────────────

@app.get("/dashboard", response_class=HTMLResponse, include_in_schema=False)
async def dashboard() -> HTMLResponse:
    """Sert le dashboard de surveillance temps réel."""
    if not _DASHBOARD_HTML.exists():
        raise HTTPException(status_code=404, detail="Dashboard non disponible")
    return HTMLResponse(content=_DASHBOARD_HTML.read_text(encoding="utf-8"))


# ─────────────────────────────────────────────
#  WebSocket — stats temps réel
# ─────────────────────────────────────────────

@app.websocket("/ws/stream")
async def ws_stream(websocket: WebSocket) -> None:
    """Diffuse l'état SARA (fps, armes, détections) toutes les 500ms."""
    await websocket.accept()
    try:
        while True:
            snapshot = shared_state.snapshot()
            await websocket.send_text(json.dumps(snapshot))
            await asyncio.sleep(0.5)
    except (WebSocketDisconnect, Exception):
        pass


# ─────────────────────────────────────────────
#  WebSocket — frames live (JPEG base64)
# ─────────────────────────────────────────────

@app.websocket("/ws/frames")
async def ws_frames(websocket: WebSocket) -> None:
    """Diffuse la frame annotée en JPEG base64 toutes les 200ms."""
    await websocket.accept()
    try:
        while True:
            b64 = shared_state.get_frame_b64()
            if b64:
                await websocket.send_text(b64)
            await asyncio.sleep(0.2)
    except (WebSocketDisconnect, Exception):
        pass


# ─────────────────────────────────────────────
#  Endpoints REST
# ─────────────────────────────────────────────

@app.get("/health")
async def health() -> dict:
    """Statut du serveur (sans authentification)."""
    # En mode intégré, le pipeline tourne si shared_state reçoit des frames
    if shared_state.is_integrated():
        running = shared_state.snapshot()["frame_count"] > 0
        return {"status": "ok", "model_loaded": True, "model_healthy": running}
    return {
        "status": "ok",
        "model_loaded": _detector is not None,
        "model_healthy": _detector.model_healthy if _detector else False,
    }


@app.post("/detect", dependencies=[Depends(_verify_api_key)])
async def detect(file: UploadFile = File(...)) -> JSONResponse:
    """Analyse une image et retourne les détections."""
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if frame is None:
        return JSONResponse(status_code=400, content={"error": "Image invalide"})
    if _detector is None:
        return JSONResponse(status_code=503, content={"error": "Modèle non chargé"})

    detections = _detector.detect(frame)
    results = []
    for det in detections:
        results.append({
            "class": det.class_name,
            "confidence": round(det.confidence, 4),
            "bbox": [round(c, 2) for c in det.bbox],
        })
        if _logger:
            _logger.log_detection(0, det.bbox, det.confidence, det.class_name)

    return JSONResponse(content={"detections": results, "count": len(results)})


# ─────────────────────────────────────────────
#  Rapports CSV / PDF
# ─────────────────────────────────────────────

def _read_jsonl(date_str: str, logs_dir: str = "logs") -> list[dict]:
    """Lit le fichier JSONL du jour donné.

    Args:
        date_str: Date au format YYYY-MM-DD.
        logs_dir: Répertoire des logs.

    Returns:
        Liste des entrées de détection.
    """
    path = Path(logs_dir) / f"detections_{date_str}.jsonl"
    if not path.exists():
        return []
    entries = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return entries


@app.get("/report", dependencies=[Depends(_verify_api_key)])
async def report(
    date: str | None = None,
    format: str = "csv",
) -> Response:
    """Exporte les détections d'une journée en CSV ou PDF.

    Args:
        date: Date au format YYYY-MM-DD (défaut: aujourd'hui UTC).
        format: "csv" ou "pdf".

    Returns:
        Fichier téléchargeable.
    """
    if date is None:
        date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    # Validation basique du format de date
    try:
        datetime.strptime(date, "%Y-%m-%d")
    except ValueError:
        raise HTTPException(status_code=400, detail="Format de date invalide (attendu: YYYY-MM-DD)")

    entries = _read_jsonl(date)

    if format.lower() == "csv":
        return _build_csv(entries, date)
    elif format.lower() == "pdf":
        return _build_pdf(entries, date)
    else:
        raise HTTPException(status_code=400, detail="Format invalide. Valeurs acceptées : csv, pdf")


def _build_csv(entries: list[dict], date: str) -> Response:
    """Génère un fichier CSV depuis les entrées de détection.

    Args:
        entries: Liste des détections JSONL.
        date: Date pour le nom de fichier.

    Returns:
        StreamingResponse avec Content-Type text/csv.
    """
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["timestamp", "frame", "class", "confidence", "x1", "y1", "x2", "y2"])
    for e in entries:
        bbox = e.get("bbox", [0, 0, 0, 0])
        writer.writerow([
            e.get("timestamp", ""),
            e.get("frame", ""),
            e.get("class", ""),
            e.get("confidence", ""),
            *bbox,
        ])
    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="sara_{date}.csv"'},
    )


def _build_pdf(entries: list[dict], date: str) -> Response:
    """Génère un rapport PDF depuis les entrées de détection.

    Utilise fpdf2 (requis). Si non installé, retourne une erreur 501.

    Args:
        entries: Liste des détections JSONL.
        date: Date pour le titre et le nom de fichier.

    Returns:
        Response avec Content-Type application/pdf.
    """
    try:
        from fpdf import FPDF
    except ImportError:
        raise HTTPException(
            status_code=501,
            detail="fpdf2 non installé. Exécutez : pip install fpdf2",
        )

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, f"SARA — Rapport de détections du {date}", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 8, f"Total : {len(entries)} détection(s)", ln=True)
    pdf.ln(4)

    # En-têtes tableau
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_fill_color(40, 40, 40)
    pdf.set_text_color(255, 255, 255)
    cols = [("Heure", 28), ("Frame", 18), ("Classe", 30), ("Conf.", 18), ("BBox", 96)]
    for label, w in cols:
        pdf.cell(w, 7, label, border=1, fill=True)
    pdf.ln()

    # Lignes
    pdf.set_font("Helvetica", "", 8)
    pdf.set_text_color(0, 0, 0)
    for i, e in enumerate(entries):
        pdf.set_fill_color(245, 245, 245) if i % 2 == 0 else pdf.set_fill_color(255, 255, 255)
        ts = e.get("timestamp", "")[:19].replace("T", " ")
        bbox = e.get("bbox", [0, 0, 0, 0])
        bbox_str = f"[{','.join(f'{v:.0f}' for v in bbox)}]"
        conf = e.get("confidence", 0)
        pdf.cell(28, 6, ts, border=1, fill=True)
        pdf.cell(18, 6, str(e.get("frame", "")), border=1, fill=True)
        pdf.cell(30, 6, str(e.get("class", ""))[:15], border=1, fill=True)
        pdf.cell(18, 6, f"{conf:.1%}", border=1, fill=True)
        pdf.cell(96, 6, bbox_str, border=1, fill=True)
        pdf.ln()

    pdf_bytes = pdf.output()
    return Response(
        content=bytes(pdf_bytes),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="sara_{date}.pdf"'},
    )
