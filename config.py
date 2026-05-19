"""
Только по-настоящему глобальные вещи: пути к папкам и устройство.
Всё остальное — параметры классов Data, Features, Model.
"""
from pathlib import Path
import torch

ROOT    = Path(__file__).parent

DATA    = ROOT / 'data'
MODELS  = ROOT / 'models'
RESULTS = ROOT / 'results'

DEVICE  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
