FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libasound2 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Pré-télécharger le modèle HuggingFace au build (évite le téléchargement au démarrage)
RUN python -c "\
from huggingface_hub import hf_hub_download; \
import shutil, pathlib; \
pathlib.Path('models/pretrained').mkdir(parents=True, exist_ok=True); \
shutil.copy2(hf_hub_download('Subh775/Firearm_Detection_Yolov8n', 'best.pt'), 'models/pretrained/firearm_detection.pt'); \
print('Modele pret.')"

CMD ["python", "main.py"]
