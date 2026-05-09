#!/bin/bash
echo "============================================"
echo " SARA - Installation environnement GPU"
echo "============================================"

python3 -m venv .venv
source .venv/bin/activate

echo ""
echo "[1/4] Installation PyTorch CUDA 12.6 (RTX 30xx/40xx)..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

echo ""
echo "[2/4] Installation des dependances SARA..."
pip install -r requirements.txt

echo ""
echo "[3/4] Telechargement du modele Firearm Detection (HuggingFace)..."
python -c "
from huggingface_hub import hf_hub_download
import shutil, pathlib
pathlib.Path('models/pretrained').mkdir(parents=True, exist_ok=True)
shutil.copy2(hf_hub_download('Subh775/Firearm_Detection_Yolov8n', 'best.pt'), 'models/pretrained/firearm_detection.pt')
print('Modele pret : models/pretrained/firearm_detection.pt')
"

echo ""
echo "[4/4] Verification GPU..."
python -c "import torch; print('CUDA dispo:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'aucun')"

echo ""
echo "Installation terminee. Lancez : python main.py"
