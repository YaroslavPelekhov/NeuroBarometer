"""
Класс Data — универсальная обёртка для загрузки биосигналов в формат MNE.

Поддерживает три источника:
  DEAP dataset    :  Data().from_deap(dat_path, subject_id)
  NeuroBarometer  :  Data().from_barometer(eeg_bdf, gsr_bdf, ppg_bdf, protocol_xlsx)
  MNE .fif файл   :  Data().from_fif(fif_path)

Сохранение для просмотра в MNE:
  data.save(fif_path)

Данные доступны через:
  data.epochs   → mne.Epochs (n_триалов × n_каналов × n_сэмплов)
"""
import pickle
from pathlib import Path

import mne
import numpy as np
import pandas as pd

# ── Каналы DEAP ───────────────────────────────────────────────────────────────
_DEAP_EEG_CH = [
    'Fp1', 'AF3', 'F3', 'F7', 'FC5', 'FC1', 'C3', 'T7',
    'CP5', 'CP1', 'P3', 'P7', 'PO3', 'O1', 'Oz', 'Pz',
    'P4',  'P8',  'PO4', 'O2', 'T8', 'CP6', 'CP2', 'Cz',
    'C4',  'FC6', 'FC2', 'F8', 'F4', 'AF4', 'Fp2', 'Fz',
]

# ── Каналы NeuroBarometer ─────────────────────────────────────────────────────
_BARO_CH_RAW = [
    'Fp1', 'F7', 'F8', 'T4', 'T6', 'T5', 'T3', 'Fp2',
    'O1',  'P3', 'Pz', 'F3', 'Fz', 'F4', 'C4', 'P4',
    'POz', 'C3', 'Cz', 'O2',
]
_OLD_TO_NEW = {'T3': 'T7', 'T4': 'T8', 'T5': 'P7', 'T6': 'P8'}
_BARO_CH    = [_OLD_TO_NEW.get(ch, ch) for ch in _BARO_CH_RAW]

# Каналы Barometer, совпадающие с DEAP (для кросс-датасетной совместимости)
SHARED_CH = [ch for ch in _BARO_CH if ch in set(_DEAP_EEG_CH)]  # 19 каналов


class Data:
    """Контейнер биосигналов на основе mne.Epochs."""

    def __init__(self):
        self.epochs = None   # mne.Epochs после загрузки
        self.source = None   # строка-описание источника (для логов)

    # ── Загрузка ──────────────────────────────────────────────────────────────

    def from_deap(
        self,
        dat_path:     str | Path,
        subject_id:   int,
        sfreq:        float = 128.0,
        baseline_sec: float = 3.0,
    ) -> 'Data':
        """
        Загружает один субъект из датасета DEAP.

        dat_path     : путь к .dat файлу (например data/raw_deap/s01.dat)
        subject_id   : номер субъекта (для метаданных и имён файлов)
        sfreq        : частота дискретизации (128 Гц у DEAP)
        baseline_sec : длина базелайна для удаления (3 сек у DEAP)

        Структура результата:
          40 триалов × 34 канала × 7680 сэмплов (60 сек × 128 Гц)
          Каналы: 32 EEG + GSR + PPG
          Metadata: trial, valence_raw, arousal_raw, valence (0/1), arousal (0/1)
        """
        dat_path   = Path(dat_path)
        baseline_n = int(baseline_sec * sfreq)

        with open(dat_path, 'rb') as f:
            raw = pickle.load(f, encoding='latin1')

        data   = raw['data'].astype(np.float64)    # (40, 40, 8064)
        labels = raw['labels'].astype(np.float32)  # (40, 4): val, ar, dom, liking

        # Индексы в исходном массиве DEAP: 0-31=EEG, 36=GSR, 38=PPG
        eeg = data[:, :32, baseline_n:].astype(np.float32)   # (40, 32, 7680)
        gsr = data[:, 36,  baseline_n:].astype(np.float32)   # (40, 7680)
        ppg = data[:, 38,  baseline_n:].astype(np.float32)   # (40, 7680)

        # Бинаризация по медиане субъекта обеспечивает сбалансированное распределение классов
        val_bin = (labels[:, 0] > np.median(labels[:, 0])).astype(np.int64)
        ar_bin  = (labels[:, 1] > np.median(labels[:, 1])).astype(np.int64)

        n_trials  = eeg.shape[0]
        n_samples = eeg.shape[2]

        arr = np.concatenate([
            eeg,
            gsr[:, np.newaxis, :],
            ppg[:, np.newaxis, :],
        ], axis=1)  # (40, 34, 7680)

        metadata = pd.DataFrame({
            'trial':       np.arange(1, n_trials + 1),
            'valence_raw': labels[:, 0],
            'arousal_raw': labels[:, 1],
            'valence':     val_bin,
            'arousal':     ar_bin,
        })

        ch_names = _DEAP_EEG_CH + ['GSR', 'PPG']
        ch_types = ['eeg'] * 32 + ['misc', 'misc']
        info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)
        montage = mne.channels.make_standard_montage('standard_1020')
        with mne.utils.use_log_level('WARNING'):
            info.set_montage(montage, on_missing='ignore')

        events = np.column_stack([
            np.arange(n_trials) * n_samples,
            np.zeros(n_trials, dtype=int),
            np.ones(n_trials, dtype=int),
        ])

        with mne.utils.use_log_level('WARNING'):
            self.epochs = mne.EpochsArray(
                data=arr, info=info, events=events,
                tmin=0.0, metadata=metadata, baseline=None,
            )

        self.source = f'deap:s{subject_id:02d}'
        return self

    def from_barometer(
        self,
        eeg_bdf:       str | Path,
        gsr_bdf:       str | Path,
        ppg_bdf:       str | Path,
        protocol_xlsx: str | Path,
        labels_csv:    str | Path | None = None,
        target_sfreq:  float = 128.0,
    ) -> 'Data':
        """
        Загружает запись NeuroBarometer из BDF-файлов и Excel-протокола.

        eeg_bdf        : eeg-*.bdf  (EEG, 250 Гц, 20 каналов)
        gsr_bdf        : polygraph-*.bdf  (канал SCR → GSR)
        ppg_bdf        : ppg-*.bdf
        protocol_xlsx  : Excel с тремя строками заголовка, колонки:
                           'Название стимула'
                           'Точная длительность (сек)'
                           'Накопленная длительность (сек)'
        labels_csv     : CSV с колонками trial,valence,arousal (опционально)
        target_sfreq   : целевая частота дискретизации (128 Гц = как DEAP)

        Триалы разной длины дополняются нулями до максимальной.
        Реальная длина хранится в metadata['n_samples'].
        """
        def load_bdf(path):
            with mne.utils.use_log_level('WARNING'):
                return mne.io.read_raw_bdf(str(path), preload=True, verbose=False)

        print('  Загрузка EEG...', end=' ', flush=True)
        raw_eeg = load_bdf(eeg_bdf)
        print(f'{raw_eeg.info["sfreq"]:.0f} Гц, {len(raw_eeg.ch_names)} каналов')

        print('  Загрузка GSR...', end=' ', flush=True)
        raw_gsr = load_bdf(gsr_bdf)
        print(f'{raw_gsr.info["sfreq"]:.0f} Гц')

        print('  Загрузка PPG...', end=' ', flush=True)
        raw_ppg = load_bdf(ppg_bdf)
        print(f'{raw_ppg.info["sfreq"]:.0f} Гц')

        # Переименование каналов: старый стандарт 10-20 → новый
        rename = {old: new for old, new in _OLD_TO_NEW.items()
                  if old in raw_eeg.ch_names}
        if rename:
            raw_eeg.rename_channels(rename)
        if 'SCR' in raw_gsr.ch_names:
            raw_gsr.rename_channels({'SCR': 'GSR'})

        # Ресемплирование до target_sfreq
        if not np.isclose(raw_eeg.info['sfreq'], target_sfreq):
            print(f'  Ресемплирование -> {target_sfreq:.0f} Гц...')
            for raw in (raw_eeg, raw_gsr, raw_ppg):
                raw.resample(target_sfreq, verbose=False)

        eeg_data = raw_eeg.pick(SHARED_CH).get_data()           # (19, n_total)
        gsr_data = raw_gsr.pick('GSR').get_data()               # (1, n_total)
        ppg_data = raw_ppg.pick(raw_ppg.ch_names[0]).get_data() # (1, n_total)

        # Выравнивание по минимальной длине (файлы могут слегка отличаться)
        min_len  = min(eeg_data.shape[1], gsr_data.shape[1], ppg_data.shape[1])
        data_all = np.concatenate([
            eeg_data[:, :min_len],
            gsr_data[:, :min_len],
            ppg_data[:, :min_len],
        ], axis=0)  # (21, min_len)

        print('  Чтение протокола...')
        protocol = self._parse_protocol(protocol_xlsx)
        n_trials = len(protocol)
        print(f'  Найдено триалов: {n_trials}')

        # Нарезка на триалы с дополнением нулями до максимальной длины
        max_samples = int(protocol['duration_sec'].max() * target_sfreq)
        n_ch        = data_all.shape[0]
        epochs_data = np.zeros((n_trials, n_ch, max_samples), dtype=np.float32)

        for i, row in protocol.iterrows():
            s = int(row['start_sec']    * target_sfreq)
            n = int(row['duration_sec'] * target_sfreq)
            e = min(s + n, data_all.shape[1])
            epochs_data[i, :, :e - s] = data_all[:, s:e].astype(np.float32)

        protocol['n_samples'] = (protocol['duration_sec'] * target_sfreq).astype(int)

        # Метки (опционально)
        if labels_csv is not None:
            lbl = pd.read_csv(labels_csv)
            protocol = protocol.merge(
                lbl[['trial', 'valence', 'arousal']],
                left_on=protocol.index + 1,
                right_on='trial', how='left',
            ).drop(columns='trial')
        else:
            protocol['valence'] = -1
            protocol['arousal'] = -1

        ch_names = SHARED_CH + ['GSR', 'PPG']
        ch_types = ['eeg'] * len(SHARED_CH) + ['misc', 'misc']
        info = mne.create_info(ch_names=ch_names, sfreq=target_sfreq, ch_types=ch_types)
        montage = mne.channels.make_standard_montage('standard_1020')
        with mne.utils.use_log_level('WARNING'):
            info.set_montage(montage, on_missing='ignore')

        events = np.column_stack([
            np.arange(n_trials),
            np.zeros(n_trials, dtype=int),
            np.ones(n_trials, dtype=int),
        ])

        metadata = protocol[['stimulus', 'duration_sec', 'n_samples',
                              'valence', 'arousal']].reset_index(drop=True)

        with mne.utils.use_log_level('WARNING'):
            self.epochs = mne.EpochsArray(
                data=epochs_data, info=info, events=events,
                tmin=0.0, metadata=metadata, baseline=None,
            )

        self.source = f'barometer:{Path(eeg_bdf).name}'
        return self

    def from_fif(self, fif_path: str | Path) -> 'Data':
        """Загружает mne.Epochs из .fif файла."""
        with mne.utils.use_log_level('WARNING'):
            self.epochs = mne.read_epochs(str(fif_path), verbose=False, preload=True)
        self.source = f'fif:{Path(fif_path).name}'
        return self

    # ── Сохранение ─────────────────────────────────────────────────────────────

    def save(self, fif_path: str | Path):
        """
        Сохраняет данные в .fif файл.

        Файл можно открыть в Python для просмотра и редактирования:
          import mne
          epochs = mne.read_epochs('path/to/file_epo.fif')
          print(epochs.metadata)
          epochs.plot()
        """
        fif_path = Path(fif_path)
        fif_path.parent.mkdir(parents=True, exist_ok=True)
        self.epochs.save(str(fif_path), overwrite=True, verbose=False)
        n, n_ch, n_s = self.epochs.get_data().shape
        print(f'Сохранено: {fif_path}')
        print(f'  Структура: {n} триалов x {n_ch} каналов x {n_s} сэмплов')
        print(f'  Просмотр:  import mne; mne.read_epochs("{fif_path}").plot()')

    # ── Вспомогательные ────────────────────────────────────────────────────────

    @staticmethod
    def _parse_protocol(xlsx_path: str | Path) -> pd.DataFrame:
        """Читает Excel-протокол NeuroBarometer (3 строки заголовка)."""
        df = pd.read_excel(xlsx_path, engine='openpyxl', header=2)
        df.columns = df.columns.str.strip()
        ends      = df['Накопленная длительность (сек)'].astype(float).values
        durations = df['Точная длительность (сек)'].astype(float).values
        starts    = np.roll(ends, 1)
        starts[0] = 0.0
        return pd.DataFrame({
            'stimulus':     df['Название стимула'].astype(str).values,
            'start_sec':    starts,
            'duration_sec': durations,
        })
