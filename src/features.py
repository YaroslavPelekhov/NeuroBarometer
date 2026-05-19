"""
Класс Features — извлечение и хранение признаков из Data.

Использование:
  # Извлечение из Data объекта:
  features = Features(data)
  features.extract_eeg_de_hjorth(window_sec=2.0, stride_sec=1.0)
  features.extract_ppg_hrv(window_sec=2.0, stride_sec=1.0)
  features.extract_gsr_eda(window_sec=2.0, stride_sec=1.0)
  features.save('data/features/s01.npz')

  # Загрузка из файла:
  features = Features('data/features/s01.npz')

После извлечения доступны:
  features.eeg    : (n_trials * n_wins, n_eeg_feat)
  features.ppg    : (n_trials * n_wins, 12)
  features.gsr    : (n_trials * n_wins, 8)
  features.labels : (n_trials, 2) — valence, arousal; -1 если метки неизвестны
  features.n_wins : число окон на один триал
"""
from pathlib import Path

import mne
import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt, welch

# Частотные полосы для дифференциальной энтропии EEG
_BANDS = {
    'theta': (5,  7),
    'alpha': (8,  13),
    'beta':  (14, 30),
    'gamma': (31, 45),
}


def _bandpass(x, lo, hi, sfreq):
    sos = butter(4, [lo, hi], btype='bandpass', fs=sfreq, output='sos')
    return sosfiltfilt(sos, x)


def _lowpass(x, cutoff, sfreq):
    sos = butter(4, cutoff, btype='lowpass', fs=sfreq, output='sos')
    return sosfiltfilt(sos, x)


def _windows(n_samples, win_n, stride_n):
    """Список (start, end) для скользящего окна."""
    return [(s, s + win_n) for s in range(0, n_samples - win_n + 1, stride_n)]


class Features:
    """Извлечение и хранение признаков из мультимодальных биосигналов."""

    def __init__(self, source=None):
        """
        source : Data объект, путь к .npz файлу (str/Path), или None (пустой).

        Если source — путь к файлу, данные загружаются автоматически.
        Если source — Data объект, вызывайте extract_* методы для заполнения.
        """
        self.eeg    = None    # (total_wins, n_eeg_feat)
        self.ppg    = None    # (total_wins, 12)
        self.gsr    = None    # (total_wins, 8)
        self.labels = None    # (n_trials, 2)
        self.n_wins = None    # окон в первом триале (для обратной совместимости)
        self.wins_per_trial = None   # [n_wins_t0, n_wins_t1, ...] — для переменных длин
        self.eeg_ch_names   = None   # имена EEG-каналов (для маппинга при инференсе)
        self._epochs = None   # ссылка на mne.Epochs (из Data)

        if source is None:
            pass
        elif isinstance(source, (str, Path)):
            self._load(Path(source))
        else:
            # Предполагаем Data объект
            self._epochs = source.epochs

    # ── Методы извлечения признаков ────────────────────────────────────────────

    def extract_eeg_de_hjorth(
        self,
        window_sec: float = 2.0,
        stride_sec: float = 1.0,
        bands: dict | None = None,
    ) -> 'Features':
        """
        Извлекает EEG признаки для каждого окна:
          - Дифференциальная энтропия (DE) в 4 полосах: theta, alpha, beta, gamma
          - Мобильность и сложность Хьорта

        Итого: 6 признаков x n_eeg_каналов (например, 192 для DEAP с 32 каналами).

        window_sec : длина окна в секундах
        stride_sec : шаг окна в секундах
        bands      : словарь {имя: (lo_hz, hi_hz)} (по умолчанию стандартные)
        """
        if bands is None:
            bands = _BANDS
        self.eeg, labels, self.n_wins, wins_per_trial, ch_names = self._extract_modal(
            modal='eeg',
            extractor=lambda win, sf: self._eeg_feat(win, sf, bands),
            window_sec=window_sec,
            stride_sec=stride_sec,
        )
        if self.labels is None:
            self.labels = labels
        if self.wins_per_trial is None:
            self.wins_per_trial = wins_per_trial
        self.eeg_ch_names = ch_names
        return self

    def extract_ppg_hrv(
        self,
        window_sec: float = 2.0,
        stride_sec: float = 1.0,
    ) -> 'Features':
        """
        Извлекает PPG / HRV признаки (12) для каждого окна:
          ЧСС, SDNN, RMSSD, pNN50, LF, HF, LF/HF,
          амплитуда пиков, std амплитуды, IBI CV,
          частота дыхания (bpm), мощность дыхания.

        window_sec : длина окна в секундах
        stride_sec : шаг окна в секундах
        """
        self.ppg, labels, n_wins, wins_per_trial, _ = self._extract_modal(
            modal='ppg',
            extractor=self._ppg_feat,
            window_sec=window_sec,
            stride_sec=stride_sec,
        )
        if self.labels is None:
            self.labels = labels
        if self.n_wins is None:
            self.n_wins = n_wins
        if self.wins_per_trial is None:
            self.wins_per_trial = wins_per_trial
        return self

    def extract_gsr_eda(
        self,
        window_sec: float = 2.0,
        stride_sec: float = 1.0,
    ) -> 'Features':
        """
        Извлекает GSR / EDA признаки (8) для каждого окна:
          SCL mean/std, GSR mean/std,
          число пиков SCR, средняя амплитуда пиков, AUC, плотность пиков.

        window_sec : длина окна в секундах
        stride_sec : шаг окна в секундах
        """
        self.gsr, labels, n_wins, wins_per_trial, _ = self._extract_modal(
            modal='gsr',
            extractor=self._gsr_feat,
            window_sec=window_sec,
            stride_sec=stride_sec,
        )
        if self.labels is None:
            self.labels = labels
        if self.n_wins is None:
            self.n_wins = n_wins
        if self.wins_per_trial is None:
            self.wins_per_trial = wins_per_trial
        return self

    # ── Сохранение / загрузка ──────────────────────────────────────────────────

    def save(self, path: str | Path):
        """Сохраняет признаки в .npz файл."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {'n_wins': np.array(self.n_wins)}
        if self.labels is not None:
            arrays['labels'] = self.labels
        if self.eeg is not None:
            arrays['eeg'] = self.eeg
        if self.ppg is not None:
            arrays['ppg'] = self.ppg
        if self.gsr is not None:
            arrays['gsr'] = self.gsr
        if self.wins_per_trial is not None:
            arrays['wins_per_trial'] = np.array(self.wins_per_trial, dtype=np.int32)
        if self.eeg_ch_names is not None:
            arrays['eeg_ch_names'] = np.array(self.eeg_ch_names, dtype=object)
        np.savez(str(path), **arrays)
        shapes = {k: v.shape for k, v in arrays.items() if hasattr(v, 'shape') and v.ndim > 0}
        print(f'Признаки сохранены: {path}  {shapes}')

    def _load(self, path: Path):
        """Загружает признаки из .npz файла."""
        d = np.load(str(path), allow_pickle=True)
        self.n_wins = int(d['n_wins'])
        self.labels = d['labels'] if 'labels' in d.files else None
        self.eeg    = d['eeg']    if 'eeg'    in d.files else None
        self.ppg    = d['ppg']    if 'ppg'    in d.files else None
        self.gsr    = d['gsr']    if 'gsr'    in d.files else None
        self.wins_per_trial = (list(d['wins_per_trial'].astype(int))
                               if 'wins_per_trial' in d.files else None)
        self.eeg_ch_names   = (list(d['eeg_ch_names'])
                               if 'eeg_ch_names' in d.files else None)

    # ── Общий метод извлечения ─────────────────────────────────────────────────

    def _extract_modal(self, modal, extractor, window_sec, stride_sec):
        """
        Нарезает сигнал на окна и применяет extractor к каждому окну.

        Возвращает:
          (features_array, labels, n_wins_per_trial)
        """
        epochs = self._epochs
        sfreq  = epochs.info['sfreq']
        win_n  = int(window_sec * sfreq)
        str_n  = int(stride_sec * sfreq)

        ch_names = None
        if modal == 'eeg':
            idx = mne.pick_types(epochs.info, eeg=True, exclude=[])
            ch_names = [epochs.ch_names[i] for i in idx]
            def get_sig(trial):
                return trial[idx]
        else:
            ch = 'GSR' if modal == 'gsr' else 'PPG'
            ch_idx = epochs.ch_names.index(ch)
            def get_sig(trial):
                return trial[ch_idx]

        data = epochs.get_data()
        n_trials = data.shape[0]
        all_feats = []
        n_wins = None
        wins_per_trial = []

        for t in range(n_trials):
            sig = get_sig(data[t])

            # Обрезка zero-padding (данные NeuroBarometer)
            if (epochs.metadata is not None
                    and 'n_samples' in epochs.metadata.columns):
                real_n = int(epochs.metadata.iloc[t]['n_samples'])
                sig = sig[..., :real_n]

            n_samples = sig.shape[-1]
            wins = _windows(n_samples, win_n, str_n)
            if n_wins is None:
                n_wins = len(wins)
            wins_per_trial.append(len(wins))

            for s, e in wins:
                win = sig[..., s:e]
                all_feats.append(extractor(win, sfreq))

        # Метки (trial-level)
        if (epochs.metadata is not None
                and 'valence' in epochs.metadata.columns):
            labels = epochs.metadata[['valence', 'arousal']].values.astype(np.int64)
        else:
            labels = np.full((n_trials, 2), -1, dtype=np.int64)

        return np.array(all_feats, dtype=np.float32), labels, n_wins, wins_per_trial, ch_names

    # ── Вычисление признаков ───────────────────────────────────────────────────

    @staticmethod
    def _eeg_feat(win, sfreq, bands):
        """
        win : (n_ch, n_samples) → (n_ch * 6,)
        6 признаков на канал: DE(theta) DE(alpha) DE(beta) DE(gamma) mobility complexity
        """
        feats = []
        for ch in win:
            for lo, hi in bands.values():
                f = _bandpass(ch, lo, hi, sfreq)
                feats.append(np.log(np.var(f) + 1e-8))
            dx  = np.diff(ch)
            ddx = np.diff(dx)
            vx, vdx, vddx = np.var(ch), np.var(dx), np.var(ddx)
            mob  = np.sqrt(vdx  / (vx  + 1e-8))
            comp = np.sqrt(vddx / (vdx + 1e-8)) / (mob + 1e-8)
            feats.extend([mob, comp])
        return np.array(feats, dtype=np.float32)

    @staticmethod
    def _ppg_feat(win, sfreq):
        """win : (n_samples,) → (12,)"""
        min_dist = int(0.4 * sfreq)
        peaks, _ = find_peaks(win, distance=min_dist)
        if len(peaks) < 2:
            return np.zeros(12, dtype=np.float32)

        rr      = np.diff(peaks) / sfreq * 1000
        mean_hr = 60_000 / (np.mean(rr) + 1e-8)
        sdnn    = float(np.std(rr))
        drr     = np.diff(rr)
        rmssd   = float(np.sqrt(np.mean(drr ** 2))) if len(drr) > 0 else 0.0
        pnn50   = float(np.mean(np.abs(drr) > 50) * 100) if len(drr) > 0 else 0.0

        nperseg = min(len(win), int(4 * sfreq))
        freqs, psd = welch(win.astype(np.float64), fs=sfreq, nperseg=nperseg)
        lf    = float(np.log1p(psd[(freqs >= 0.04) & (freqs <= 0.15)].sum()))
        hf    = float(np.log1p(psd[(freqs >= 0.15) & (freqs <= 0.40)].sum()))
        lf_hf = lf / (hf + 1e-8)

        mean_amp = float(np.mean(win[peaks]))
        std_amp  = float(np.std(win[peaks]))
        ibi_cv   = float(np.std(rr) / (np.mean(rr) + 1e-8))

        resp_mask = (freqs >= 0.1) & (freqs <= 0.5)
        resp_psd  = psd[resp_mask]
        if resp_psd.sum() > 0:
            resp_rate  = float(freqs[resp_mask][resp_psd.argmax()] * 60)
            resp_power = float(np.log1p(resp_psd.sum()))
        else:
            resp_rate, resp_power = 15.0, 0.0

        return np.array([mean_hr, sdnn, rmssd, pnn50,
                         lf, hf, lf_hf, mean_amp, std_amp, ibi_cv,
                         resp_rate, resp_power], dtype=np.float32)

    @staticmethod
    def _gsr_feat(win, sfreq):
        """win : (n_samples,) → (8,)"""
        win    = win.astype(np.float64)
        scl    = _lowpass(win, 0.05, sfreq)
        phasic = win - scl

        prominence = max(0.005, 0.1 * phasic.std())
        peaks, _   = find_peaks(phasic, prominence=prominence)
        n_peaks    = len(peaks)
        mean_amp   = float(np.mean(phasic[peaks])) if n_peaks > 0 else 0.0
        dur_min    = len(win) / sfreq / 60

        return np.array([
            float(np.mean(scl)), float(np.std(scl)),
            float(np.mean(win)), float(np.std(win)),
            float(n_peaks), mean_amp,
            float(np.trapz(np.clip(phasic, 0, None)) / sfreq),
            float(n_peaks) / (dur_min + 1e-8),
        ], dtype=np.float32)
