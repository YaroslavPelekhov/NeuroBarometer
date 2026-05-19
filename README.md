# NeuroBarometer Pipeline

Классификация эмоций (валентность + возбуждение) по мультимодальным биосигналам
EEG + PPG + GSR.

Поддерживает два источника данных:
- **DEAP** — стандартный датасет для валидации
- **NeuroBarometer** — собственное устройство (BDF-файлы + Excel-протокол)

---

## Установка

```bash
pip install -r requirements.txt
# Для CUDA (рекомендуется):
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

---

## Структура

```
neurobarometer-pipeline/
│
├── prepare/
│   ├── from_deap.py          # Шаг 1а: DEAP .dat -> .fif
│   └── from_barometer.py     # Шаг 1б: BDF + Excel -> .fif
│
├── src/
│   ├── data.py               # Класс Data — загрузка данных
│   ├── features.py           # Класс Features — извлечение признаков
│   ├── nets.py               # TemporalNet — архитектура сети
│   ├── model.py              # Класс Model — обучение и инференс
│   └── report.py             # Класс Report — графики и сохранение
│
├── run_training.py           # Точка входа: обучение
├── run_inference.py          # Точка входа: предсказание
├── config.py                 # Пути к папкам и DEVICE
└── requirements.txt
```

---

## Два блока работы

### Блок 1 — Подготовка данных

Преобразует сырые файлы в MNE .fif формат для просмотра и анализа.

#### DEAP

Положите `.dat` файлы в `data/raw_deap/` и запустите:

```bash
python prepare/from_deap.py
```

Результат: `data/epochs/deap/s01_epo.fif` ... `s32_epo.fif`

#### NeuroBarometer

```bash
python prepare/from_barometer.py \
  --eeg      data/raw_barometer/eeg-xxx.bdf \
  --gsr      data/raw_barometer/polygraph-xxx.bdf \
  --ppg      data/raw_barometer/ppg-xxx.bdf \
  --protocol data/raw_barometer/protocol.xlsx \
  --out      data/epochs/barometer/session01_epo.fif
```

С метками из анкеты (CSV: `trial,valence,arousal`):
```bash
python prepare/from_barometer.py ... --labels data/raw_barometer/labels.csv
```

Просмотр любого .fif файла:
```python
import mne
epochs = mne.read_epochs('data/epochs/deap/s01_epo.fif')
print(epochs.metadata)   # метки по триалам
epochs.plot()            # интерактивный просмотр
```

---

### Блок 2 — Обучение и инференс

#### Обучение

```bash
# LOSO (кросс-субъектный — честный)
python run_training.py --protocol loso

# Subject-Dependent (внутрисубъектный)
python run_training.py --protocol sd

# Из другой папки с .fif файлами
python run_training.py --epochs_dir data/epochs/barometer/
```

Что сохраняется:
- `models/deap_loso.pt` — веса и скейлеры модели
- `results/loso_results.json` — точность по каждому субъекту
- `results/loso_accuracy.png` — график

#### Инференс

```bash
python run_inference.py \
  --model  models/deap_loso.pt \
  --epochs data/epochs/barometer/session01_epo.fif
```

Несколько моделей на одну запись:
```bash
python run_inference.py \
  --model  models/deap_loso.pt models/cogn_loso.pt \
  --epochs data/epochs/barometer/session01_epo.fif
```

Результат: `results/inference_session01.csv` и `.json`

---

## Классы (src/)

### Data
```python
from src.data import Data

data = Data()
data.from_deap('data/raw_deap/s01.dat', subject_id=1)
data.from_barometer('eeg.bdf', 'gsr.bdf', 'ppg.bdf', 'protocol.xlsx')
data.from_fif('data/epochs/deap/s01_epo.fif')
data.save('data/epochs/session_epo.fif')

data.epochs   # mne.Epochs объект
```

### Features
```python
from src.features import Features

features = Features(data)
features.extract_eeg_de_hjorth(window_sec=2.0, stride_sec=1.0)
features.extract_ppg_hrv(window_sec=2.0, stride_sec=1.0)
features.extract_gsr_eda(window_sec=2.0, stride_sec=1.0)
features.save('data/features/s01.npz')

# Загрузка из файла:
features = Features('data/features/s01.npz')
```

### Model
```python
from src.model import Model
from src.nets import TemporalNet

# Обучение:
model = Model(net=TemporalNet)
results = model.train_loso(features_dict)  # {subject_id: Features}
model.save('models/deap_loso.pt')

# Инференс:
model = Model('models/deap_loso.pt')
result = model.fit(features)
# {'valence': array, 'arousal': array, 'val_prob': array, 'ar_prob': array}
```

Если у новой записи другое число EEG-каналов (например, NeuroBarometer vs DEAP),
`model.fit()` автоматически адаптирует размерность: лишние отбрасываются, недостающие заполняются нулями.

### Report
```python
from src.report import Report

report = Report()
report.loso    = results            # от model.train_loso()
report.emo     = result_emo         # от model.fit()
report.cogn    = result_cogn
report.plot(save_dir='results/')    # графики
report.save('results/report.json')  # JSON
report.to_dataframe('emo')          # pandas DataFrame
```

---

## Признаки

| Модальность | Размерность | Описание |
|---|---|---|
| EEG | n_каналов x 6 | DE (theta/alpha/beta/gamma) + Hjorth mobility/complexity |
| PPG | 12 | ЧСС, SDNN, RMSSD, pNN50, LF/HF, амплитуды, частота дыхания |
| GSR | 8 | SCL mean/std, EDA mean/std, пики SCR, AUC, плотность пиков |

DEAP: 32 EEG канала → 192 EEG признака  
NeuroBarometer: 19 каналов → 114 EEG признаков

---

## Результаты на DEAP

| Протокол | Валентность | Возбуждение |
|---|---|---|
| LOSO (кросс-субъектный) | ~79% | ~67% |
| SD (внутрисубъектный)   | ~79% | ~73% |
| Baseline (случайный)    | 50%  | 50%  |
