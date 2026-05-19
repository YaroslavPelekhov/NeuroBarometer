"""
Шаг 1б: Конвертация NeuroBarometer BDF + Excel -> MNE .fif

Читает три BDF-файла (EEG, GSR, PPG) и Excel-протокол с таймингами стимулов,
ресемплирует до 128 Гц (как DEAP),
нарезает запись на триалы,
сохраняет в один .fif файл.

Структура входных файлов:
  eeg-*.bdf          — EEG (20 каналов, 250 Гц)
  polygraph-*.bdf    — GSR/EDA (канал SCR)
  ppg-*.bdf          — PPG/BVP
  protocol.xlsx      — тайминги стимулов (3 строки заголовка)
    Колонки: 'Название стимула', 'Точная длительность (сек)', 'Накопленная длительность (сек)'

Как запустить:
  python prepare/from_barometer.py \\
    --eeg      data/raw_barometer/eeg-*.bdf \\
    --gsr      data/raw_barometer/polygraph-*.bdf \\
    --ppg      data/raw_barometer/ppg-*.bdf \\
    --protocol data/raw_barometer/protocol.xlsx \\
    --out      data/epochs/barometer/session01_epo.fif

  # С метками из анкеты (CSV: trial,valence,arousal):
  python prepare/from_barometer.py ... --labels data/raw_barometer/labels.csv

Как посмотреть результат:
  import mne
  epochs = mne.read_epochs('data/epochs/barometer/session01_epo.fif')
  print(epochs.metadata)   # стимулы и длительности
  epochs.plot()
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data import Data


def main():
    parser = argparse.ArgumentParser(
        description='NeuroBarometer BDF + Excel -> .fif'
    )
    parser.add_argument('--eeg',      required=True, help='EEG .bdf файл')
    parser.add_argument('--gsr',      required=True, help='Polygraph .bdf файл (GSR)')
    parser.add_argument('--ppg',      required=True, help='PPG .bdf файл')
    parser.add_argument('--protocol', required=True, help='Excel протокол .xlsx')
    parser.add_argument('--labels',   default=None,
                        help='CSV с метками: trial,valence,arousal (опционально)')
    parser.add_argument('--out',      required=True, help='Путь для сохранения .fif')
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print('Преобразование файлов NeuroBarometer в формат MNE Epochs...\n')

    data = Data().from_barometer(
        eeg_bdf       = Path(args.eeg),
        gsr_bdf       = Path(args.gsr),
        ppg_bdf       = Path(args.ppg),
        protocol_xlsx = Path(args.protocol),
        labels_csv    = Path(args.labels) if args.labels else None,
    )

    print(f'\nМетаданные:\n{data.epochs.metadata.to_string()}\n')
    data.save(out_path)


if __name__ == '__main__':
    main()
