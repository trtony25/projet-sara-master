# SARA — Système Autonome de Reconnaissance d'Armes

Détection d'armes en temps réel via YOLOv8. Fonctionne **entièrement hors-ligne** sur CPU, GPU, Raspberry Pi ou caméra IP.

---

## Sommaire

- [Prérequis](#prérequis)
- [Installation](#installation)
- [Démarrage rapide](#démarrage-rapide)
- [Dashboard web](#dashboard-web)
- [API REST](#api-rest)
- [Entraînement](#entraîner-le-modèle)
- [Optimisation ONNX](#optimisation-onnx-edge)
- [Configuration complète](#configuration-complète)
- [Structure du projet](#structure-du-projet)
- [Tests](#tests)
- [Docker](#docker)

---

## Prérequis

- Python **3.10+**
- Webcam, fichier vidéo ou flux RTSP
- ~500 Mo d'espace disque (modèle téléchargé automatiquement au premier démarrage)

---

## Installation

```bash
git clone https://github.com/gbrlvdr/projet-sara.git
cd projet-sara
pip install -r requirements.txt
```

> **GPU (optionnel)** — pour utiliser CUDA, installer la version CUDA de PyTorch avant les autres dépendances :
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
> pip install -r requirements.txt
> ```
> Compatible RTX 30xx/40xx (CUDA 12.6+). Pour d'autres versions CUDA voir https://pytorch.org/get-started/locally/

---

## Démarrage rapide

```bash
python main.py
```

- Ouvre la webcam (`source: 0` dans `config/config.yaml`)
- Affiche le flux annoté avec détections en overlay
- **Q** — quitter
- **T** — changer de thème visuel (NORMAL → NIGHT → HIGH_VIS)

**Utiliser un fichier vidéo ou flux RTSP :**

```yaml
# config/config.yaml
stream:
  source: "data/raw/ma_video.mp4"
  # ou source: "rtsp://192.168.1.10:554/stream"
```

---

## Dashboard web

Le dashboard est **automatiquement disponible** dès que `python main.py` est lancé — aucun terminal séparé nécessaire.

```bash
python main.py
```

Ouvrir **http://localhost:8000/dashboard**

Le dashboard affiche en temps réel :
- Flux vidéo annoté (WebSocket, ~5 fps)
- FPS du pipeline, nombre d'armes, total détections
- Graphique historique des détections (120 dernières frames)
- Liste des détections récentes avec classe, confiance et heure

> `main.py` lance automatiquement l'API FastAPI sur le port 8000 dans un thread daemon.

---

## API REST

L'API est lancée automatiquement par `main.py`. Pour la lancer seule (dev/test) :

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

### Endpoints

| Méthode | Endpoint | Auth | Description |
|---------|----------|------|-------------|
| `GET` | `/health` | Non | Statut du serveur et du modèle |
| `POST` | `/detect` | Optionnelle | Détection sur image uploadée |
| `GET` | `/report` | Optionnelle | Export CSV ou PDF des détections |
| `GET` | `/dashboard` | Non | Dashboard de surveillance |
| `WS` | `/ws/stream` | Non | Stats JSON toutes 500ms |
| `WS` | `/ws/frames` | Non | Flux JPEG base64 toutes 200ms |

### Exemples

**Santé :**
```bash
curl http://localhost:8000/health
# {"status":"ok","model_loaded":true,"model_healthy":true}
```

**Détecter une image :**
```bash
curl -X POST http://localhost:8000/detect \
  -F "file=@photo.jpg"
# {"detections":[{"class":"Gun","confidence":0.87,"bbox":[120,45,310,280]}],"count":1}
```

**Rapport CSV du jour :**
```bash
curl "http://localhost:8000/report?format=csv" -o rapport.csv
```

**Rapport PDF d'un jour précis :**
```bash
curl "http://localhost:8000/report?date=2026-05-02&format=pdf" -o rapport.pdf
```

### Authentification API key (optionnelle)

Définir la variable d'environnement `SARA_API_KEYS` avant de lancer l'API :

```bash
# Linux / macOS
export SARA_API_KEYS="ma_cle_secrete"

# Windows
set SARA_API_KEYS=ma_cle_secrete
```

Ou copier `.env.example` → `.env` et configurer les clés (charger avec `python-dotenv` ou équivalent).

Ensuite passer le header dans chaque requête :

```bash
curl -H "X-API-Key: ma_cle_secrete" http://localhost:8000/detect -F "file=@photo.jpg"
```

> Sans `SARA_API_KEYS`, l'API est ouverte (rétrocompatibilité). L'endpoint `/health` est toujours public.

---

## Entraîner le modèle

Le modèle par défaut ([Firearm_Detection_Yolov8n](https://huggingface.co/Subh775/Firearm_Detection_Yolov8n), mAP50=89%) détecte une classe unique **Gun** et se télécharge automatiquement au premier démarrage — **aucun entraînement requis pour l'utilisation normale**.

Pour fine-tuner sur vos propres classes :

### 1. Préparer le dataset

Fournir un dataset YOLOv8 dans `data/weapon_dataset/` (structure `train/images`, `valid/images`, `test/images`) et mettre à jour `config/data.yaml` (`nc`, `names`).

Exemple via Roboflow :
```bash
python -c "
from roboflow import Roboflow
rf = Roboflow(api_key='VOTRE_CLE_API')
project = rf.workspace('MON_WORKSPACE').project('MON_PROJET')
dataset = project.version(1).download('yolov8', location='./data/weapon_dataset')
"
```

### 2. Lancer l'entraînement

```bash
# Sur GPU (recommandé) — spécifier --data est obligatoire
python training/train.py --data config/data.yaml --model-size s --epochs 100 --batch 16 --device cuda:0

# Sur CPU (lent)
python training/train.py --data config/data.yaml --model-size s --epochs 100 --device cpu

# Options disponibles
python training/train.py --help
```

> **Important** : toujours passer `--data config/data.yaml` explicitement.
> Sans ce paramètre, YOLOv8 peut utiliser un fichier généré automatiquement
> avec une seule classe, ce qui empêche le modèle d'apprendre correctement.

| Option | Défaut | Description |
|--------|--------|-------------|
| `--data` | `config/data.yaml` | **Chemin data.yaml — toujours spécifier** |
| `--model-size` | `m` | Taille YOLOv8 : `n` `s` `m` `l` `x` |
| `--epochs` | `50` | Nombre d'époques (100 recommandé) |
| `--batch` | `8` | Taille du batch (16 sur GPU 8GB+) |
| `--imgsz` | `640` | Résolution d'entraînement |
| `--device` | `cpu` | `cpu`, `cuda:0`, ou `0` |

Le meilleur modèle est copié automatiquement dans `models/trained/best.pt`.

### 3. Valider

```bash
python training/validate.py
```

Métriques affichées : **mAP50**, **mAP50-95**, **Precision**, **Recall**.

---

## Optimisation ONNX (edge)

Exporter le modèle en ONNX pour un démarrage **2-3x plus rapide sur CPU** :

```bash
python training/export.py --weights models/trained/best.pt
```

SARA détecte automatiquement `best.onnx` au prochain démarrage et l'utilise via `onnxruntime`.

```bash
# Options
python training/export.py --help
# --weights     Chemin .pt source     (défaut: models/trained/best.pt)
# --output-dir  Répertoire de sortie  (défaut: models/trained)
# --imgsz       Taille image fixe     (défaut: 640)
# --dynamic     Activer dims dynamiques
# --no-simplify Désactiver simplification du graphe
```

> L'export ONNX nécessite que `onnxruntime` soit installé (inclus dans `requirements.txt`).

---

## Configuration complète

Tous les paramètres sont dans `config/config.yaml` :

```yaml
model:
  weights_path: "models/pretrained/firearm_detection.pt"    # Téléchargé automatiquement (HuggingFace)
  fallback_weights: "models/pretrained/firearm_detection.pt" # Identique — modifié après fine-tuning
  confidence_threshold: 0.25    # Seuil de confiance (0.0–1.0)
  iou_threshold: 0.45           # Seuil NMS (0.0–1.0)
  device: "auto"                # "cpu", "cuda:0", ou "auto"
  tracking_enabled: false       # ByteTrack entre frames (supprime faux positifs)
  motion_threshold: 2.0         # Skip inférence si mouvement < seuil (économie CPU)
  watchdog_enabled: true        # Recharge le modèle automatiquement si KO

general_detection:
  enabled: false                # Détection générale (contours verts)
  weights_path: "models/pretrained/yolov8n.pt"
  confidence_threshold: 0.5
  run_every_n_frames: 3

stream:
  source: 0                     # 0 = webcam, chemin fichier, ou URL RTSP
  fps_target: 25
  resolution:
    width: 640
    height: 480
  buffer_size: 1
  max_retries: 5                # Tentatives de reconnexion si source perdue
  reconnect_backoff: 1.0        # Délai de base backoff exponentiel (secondes)

alert:
  enabled: true
  sound_file: "assets/alert.wav"  # Généré automatiquement si absent
  visual: true
  cooldown_seconds: 5           # Cooldown entre alertes (dynamique selon n_weapons)
  theme: "normal"               # "normal", "night", "high_vis" (touche T en runtime)
  persistent: false             # Son en boucle tant qu'une arme est détectée

logging:
  output_dir: "logs"
  level: "INFO"
  save_frames: false            # Sauvegarder les frames avec armes (logs/frames/)
  frame_output_dir: "logs/frames"
  clip_enabled: false           # Enregistrer des clips vidéo autour des détections
  clip_pre_seconds: 3           # Secondes de contexte avant la détection
  clip_post_seconds: 5          # Secondes de contexte après la détection

webhook:
  enabled: false
  url: ""                       # URL POST à appeler sur chaque détection
  secret: ""                    # Clé HMAC-SHA256 pour signer le payload
  min_confidence: 0.6           # Seuil minimum pour déclencher le webhook
```

### Sons d'alerte

Les fichiers WAV sont **générés automatiquement** au premier démarrage dans `assets/` — aucun fichier audio externe requis.

Son d'alerte sur détection d'arme (`Gun`, 880 Hz). Pour personnaliser, remplacer `assets/alert.wav` par votre propre fichier.

---

## Structure du projet

```
projet-sara/
├── config/
│   ├── config.yaml          # Configuration principale
│   └── data.yaml            # Configuration dataset YOLOv8 (fine-tuning uniquement)
├── models/
│   └── pretrained/          # firearm_detection.pt (téléchargé automatiquement)
│   └── trained/             # best.pt (après fine-tuning), best.onnx (après export)
├── assets/                  # Fichiers WAV (auto-générés)
├── src/
│   ├── alert.py             # Alertes sonores + overlay vidéo
│   ├── api.py               # API FastAPI (REST + WebSocket + dashboard)
│   ├── config.py            # Dataclasses + chargement + validation config
│   ├── detector.py          # Inférence YOLOv8 (ONNX auto-detect, watchdog, HF download)
│   ├── logger.py            # Journalisation JSONL + save_frames + clips
│   ├── shared_state.py      # État partagé pipeline ↔ API (WebSocket)
│   ├── stream.py            # Capture vidéo (reconnexion auto backoff)
│   ├── webhook.py           # Notifications webhook HMAC-SHA256
│   └── static/
│       └── index.html       # Dashboard web
├── training/
│   ├── train.py             # Fine-tuning YOLOv8 (argparse, augmentations)
│   ├── validate.py          # Métriques mAP / Precision / Recall
│   └── export.py            # Export ONNX (argparse)
├── tests/                   # Tests unitaires (pytest)
├── logs/                    # Logs JSONL quotidiens (auto-créé)
├── .env.example             # Variables d'environnement
├── Dockerfile
├── requirements.txt
└── main.py                  # Point d'entrée (pipeline 3 threads + API auto)
```

---

## Tests

```bash
python -m pytest tests/ -v
```

---

## Docker

```bash
docker build -t sara .

# Webcam Linux
docker run --device=/dev/video0 sara

# Fichier vidéo
docker run -v "$(pwd)/data:/app/data" sara \
  python main.py  # après avoir modifié source dans config.yaml
```

---

## Modèle

Le modèle par défaut est [Firearm_Detection_Yolov8n](https://huggingface.co/Subh775/Firearm_Detection_Yolov8n) (HuggingFace), téléchargé automatiquement au premier démarrage.

| Métrique | Valeur |
|----------|--------|
| Architecture | YOLOv8n |
| mAP50 | **89%** |
| Classe | Gun (générique) |
| Source | HuggingFace — `Subh775/Firearm_Detection_Yolov8n` |

Pour fine-tuner sur des classes personnalisées, voir la section [Entraîner le modèle](#entraîner-le-modèle).

---

## Logs et forensique

- **Logs JSONL** : `logs/detections_YYYY-MM-DD.jsonl` — une entrée par détection
- **Frames** : `logs/frames/` — activé via `logging.save_frames: true`
- **Clips vidéo** : `logs/clips/` — activé via `logging.clip_enabled: true`
- **Export rapport** : `GET /report?date=YYYY-MM-DD&format=csv` ou `pdf`

Format d'une entrée log :
```json
{"timestamp":"2026-05-02T14:30:45Z","frame":1234,"class":"Gun","confidence":0.87,"bbox":[120,45,310,280]}
```

---

## Webhooks

Pour intégrer SARA à un SIEM, Slack ou n'importe quel service externe :

```yaml
# config/config.yaml
webhook:
  enabled: true
  url: "https://hooks.slack.com/services/..."
  secret: "ma_cle_secrete"
  min_confidence: 0.7
```

Payload envoyé :
```json
{"timestamp":"2026-05-02T14:30:45Z","frame":1234,"class":"Gun","confidence":0.87,"bbox":[120,45,310,280]}
```

Header de vérification : `X-SARA-Signature: sha256=<hmac_hex>`

---

## Licence

Modèle HuggingFace Firearm_Detection_Yolov8n — [Apache 2.0](https://huggingface.co/Subh775/Firearm_Detection_Yolov8n)
