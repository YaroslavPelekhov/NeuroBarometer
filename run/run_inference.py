"""
Инференс: предсказание эмоций для новой записи.

Шаги:
  1. Загрузить .fif файл записи
  2. Извлечь признаки EEG / PPG / GSR
  3. Загрузить обученную модель
  4. Получить предсказания
  5. Сохранить результаты

Как запустить (из корня репозитория):
  python run/run_inference.py \
    --model  models/deap_loso.pt \
    --epochs data/epochs/barometer/session01_epo.fif

  # Несколько моделей на одну запись (эмоции + когнитивная нагрузка):
  python run/run_inference.py \
    --model  models/deap_loso.pt models/cogn_loso.pt \
    --epochs data/epochs/barometer/session01_epo.fif

Что сохраняется:
  results/inference_session01.csv   — предсказания по триалам
  results/inference_session01.json  — то же + точность (если есть метки)

Гиперпараметры: run/hparams.py
"""
import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(Path(__file__).parent))

from hparams import WIN_SEC, STRIDE_SEC
from config import DATA, RESULTS
from src.data import Data
from src.features import Features
from src.model import Model
from src.report import Report

FEATURES_DIR = DATA / 'features'


def main():
    parser = argparse.ArgumentParser(description='Инференс TemporalNet')
    parser.add_argument('--model',  required=True, nargs='+',
                        help='Путь к .pt файлу(ам) модели')
    parser.add_argument('--epochs', required=True,
                        help='Путь к .fif файлу записи')
    parser.add_argument('--out',    default=None,
                        help='Имя результата (без расширения); по умолчанию — имя .fif файла')
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)

    # ── Загрузка записи ───────────────────────────────────────────────────────
    fif_path = Path(args.epochs)
    print(f'Загрузка записи: {fif_path}')
    data = Data().from_fif(fif_path)
    print(f'  {len(data.epochs)} триалов, {len(data.epochs.ch_names)} каналов')

    # ── Извлечение признаков (с кешем) ────────────────────────────────────────
    cache = FEATURES_DIR / f'{fif_path.stem}.npz'
    if cache.exists():
        print('  Признаки из кеша')
        features = Features(cache)
    else:
        print('  Извлечение признаков...')
        features = Features(data)
        features.extract_eeg_de_hjorth(WIN_SEC, STRIDE_SEC)
        features.extract_ppg_hrv(WIN_SEC, STRIDE_SEC)
        features.extract_gsr_eda(WIN_SEC, STRIDE_SEC)
        FEATURES_DIR.mkdir(parents=True, exist_ok=True)
        features.save(cache)

    # ── Инференс (одна или несколько моделей) ─────────────────────────────────
    stem   = args.out or fif_path.stem.replace('_epo', '')
    report = Report()

    for model_path in args.model:
        model_path = Path(model_path)
        model_name = model_path.stem

        print(f'\nЗагрузка модели: {model_path}')
        model  = Model(model_path)
        result = model.fit(features)
        setattr(report, model_name, result)

        # Оценка точности при наличии истинных меток
        labels = features.labels
        if labels is not None and labels[0, 0] != -1:
            v_acc = float((result['valence'] == labels[:, 0]).mean() * 100)
            a_acc = float((result['arousal'] == labels[:, 1]).mean() * 100)
            print(f'  Точность: Val {v_acc:.1f}%  Ar {a_acc:.1f}%')

    # ── Сохранение ────────────────────────────────────────────────────────────
    report.save(RESULTS / f'inference_{stem}.json')

    # Экспорт в CSV для первой модели
    first_model = Path(args.model[0]).stem
    if hasattr(report, first_model):
        df = report.to_dataframe(first_model)
        if data.epochs.metadata is not None:
            for col in ('stimulus', 'duration_sec'):
                if col in data.epochs.metadata.columns:
                    df[col] = data.epochs.metadata[col].values
        csv_path = RESULTS / f'inference_{stem}.csv'
        df.to_csv(csv_path, index=False, encoding='utf-8')
        print(f'\nТаблица:\n{df.to_string(index=False)}')
        print(f'\nCSV: {csv_path}')


if __name__ == '__main__':
    main()
