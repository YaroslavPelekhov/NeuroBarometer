"""
Шаг 1а: Конвертация DEAP .dat -> MNE .fif

Читает файлы датасета DEAP (s01.dat ... s32.dat),
создаёт mne.Epochs (40 триалов x 34 канала x 60 сек),
добавляет бинарные метки валентности и возбуждения,
сохраняет каждого субъекта как отдельный .fif файл.

Результат: data/epochs/deap/s01_epo.fif ... s32_epo.fif

Как запустить:
  python prepare/from_deap.py
  python prepare/from_deap.py --subjects 1 2 3    # только выбранные субъекты
  python prepare/from_deap.py --raw data/raw_deap  # другая папка с .dat файлами

Как посмотреть результат:
  import mne
  epochs = mne.read_epochs('data/epochs/deap/s01_epo.fif')
  print(epochs)            # общая информация
  print(epochs.metadata)  # метки по триалам
  epochs.plot()            # интерактивный просмотр
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data import Data


def main():
    parser = argparse.ArgumentParser(description='DEAP .dat -> .fif')
    parser.add_argument('--subjects', type=int, nargs='+',
                        default=list(range(1, 33)),
                        help='Номера субъектов (по умолчанию все 32)')
    parser.add_argument('--raw', type=Path, default=Path('data/raw_deap'),
                        help='Папка с .dat файлами')
    parser.add_argument('--out', type=Path, default=Path('data/epochs/deap'),
                        help='Папка для .fif файлов')
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    print(f'Входные данные: {args.raw}')
    print(f'Результат:      {args.out}\n')

    for sid in args.subjects:
        dat_path = args.raw / f's{sid:02d}.dat'
        fif_path = args.out / f's{sid:02d}_epo.fif'

        if not dat_path.exists():
            print(f'  s{sid:02d}: {dat_path.name} не найден — пропускаем')
            continue

        if fif_path.exists():
            print(f'  s{sid:02d}: уже существует — пропускаем')
            continue

        print(f'  s{sid:02d}...', end=' ', flush=True)
        data = Data().from_deap(dat_path, subject_id=sid)
        data.save(fif_path)

    print('\nКонвертация завершена. Для просмотра в Python:')
    print("  import mne; mne.read_epochs('data/epochs/deap/s01_epo.fif').plot()")


if __name__ == '__main__':
    main()
