"""
Обучение модели классификации эмоций.

Шаги:
  1. Загрузить .fif файлы (созданные prepare/from_deap.py или from_barometer.py)
  2. Извлечь признаки EEG / PPG / GSR (кешируются в data/features/)
  3. Обучить модель (LOSO или Subject-Dependent протокол)
  4. Сохранить модель, метрики и графики

Как запустить:
  python run_training.py                           # LOSO, папка data/epochs/deap/
  python run_training.py --protocol sd             # Subject-Dependent
  python run_training.py --epochs_dir data/epochs/barometer/

Что сохраняется:
  models/deap_loso.pt          — веса обученной модели
  results/loso_results.json    — точность по каждому субъекту
  results/loso_accuracy.png    — график точности
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.data import Data
from src.features import Features
from src.model import Model
from src.nets import TemporalNet
from src.report import Report

# ── Настройки ─────────────────────────────────────────────────────────────────
FEATURES_DIR = Path('data/features')
MODELS_DIR   = Path('models')
RESULTS_DIR  = Path('results')

# Параметры извлечения признаков
WIN_SEC    = 2.0    # длина окна, секунды
STRIDE_SEC = 1.0    # шаг окна, секунды

# Гиперпараметры обучения
EPOCHS       = 100
LR           = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE   = 16
PATIENCE     = 15


def load_or_extract(fif_path: Path, cache_dir: Path) -> Features:
    """
    Загружает признаки из кеша или извлекает из .fif файла.
    Кеш сохраняется в cache_dir/<stem>.npz.
    """
    cache = cache_dir / f'{fif_path.stem}.npz'
    if cache.exists():
        f = Features(cache)
        print(f'  {fif_path.stem}: из кеша  EEG{f.eeg.shape}')
    else:
        print(f'  {fif_path.stem}: извлечение...', end=' ', flush=True)
        data = Data().from_fif(fif_path)
        f = Features(data)
        f.extract_eeg_de_hjorth(WIN_SEC, STRIDE_SEC)
        f.extract_ppg_hrv(WIN_SEC, STRIDE_SEC)
        f.extract_gsr_eda(WIN_SEC, STRIDE_SEC)
        cache_dir.mkdir(parents=True, exist_ok=True)
        f.save(cache)
        print(f'EEG{f.eeg.shape}  PPG{f.ppg.shape}  GSR{f.gsr.shape}')
    return f


def main():
    parser = argparse.ArgumentParser(description='Обучение TemporalNet')
    parser.add_argument('--protocol',   choices=['loso', 'sd'], default='loso',
                        help='Протокол: loso (кросс-субъектный) или sd (внутрисубъектный)')
    parser.add_argument('--epochs_dir', type=Path, default=Path('data/epochs/deap'),
                        help='Папка с .fif файлами субъектов')
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Загрузка признаков ────────────────────────────────────────────────────
    fif_files = sorted(args.epochs_dir.glob('*_epo.fif'))
    if not fif_files:
        print(f'Ошибка: нет .fif файлов в {args.epochs_dir}')
        print('Сначала запустите: python prepare/from_deap.py')
        sys.exit(1)

    print(f'Загрузка признаков из {args.epochs_dir} ({len(fif_files)} субъектов)...')
    features_dict = {}
    for fif_path in fif_files:
        sid = int(''.join(filter(str.isdigit, fif_path.stem)))
        features_dict[sid] = load_or_extract(fif_path, FEATURES_DIR)

    print(f'\nЗагружено субъектов: {len(features_dict)}\n')

    # ── Обучение ──────────────────────────────────────────────────────────────
    model = Model(net=TemporalNet)

    if args.protocol == 'loso':
        results = model.train_loso(
            features_dict,
            epochs=EPOCHS, lr=LR, weight_decay=WEIGHT_DECAY,
            batch_size=BATCH_SIZE, patience=PATIENCE,
        )
    else:
        results = model.train_sd(
            features_dict,
            epochs=EPOCHS, lr=LR, weight_decay=WEIGHT_DECAY,
            batch_size=BATCH_SIZE, patience=PATIENCE,
        )

    # ── Сохранение ────────────────────────────────────────────────────────────
    model_path  = MODELS_DIR  / f'deap_{args.protocol}.pt'
    result_path = RESULTS_DIR / f'{args.protocol}_results.json'

    model.save(model_path)

    with open(result_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f'\nМетрики: {result_path}')

    # ── График ────────────────────────────────────────────────────────────────
    report = Report()
    setattr(report, args.protocol, results)
    report.plot(save_dir=RESULTS_DIR)

    print(f'\nОбучение завершено.')
    print(f'  Модель:  {model_path}')
    print(f'  Метрики: {result_path}')
    print(f'  Графики: {RESULTS_DIR}/')


if __name__ == '__main__':
    main()
