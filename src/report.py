"""
Класс Report — сбор и визуализация результатов.

Использование:
  report = Report()
  report.valence = results_loso        # dict от model.train_loso()
  report.arousal = results_loso        # или разные словари
  report.plot(save_dir='results/')
  report.save('results/report.json')

Или для нескольких моделей:
  report = Report()
  report.emo  = result_emo     # dict от model.fit()
  report.cogn = result_cogn
  report.save('results/session01_report.json')
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class Report:
    """Хранит результаты и умеет их визуализировать и сохранять."""

    def __init__(self):
        # Атрибуты устанавливаются вызывающим кодом:
        #   report.valence = results_dict     (результат train_loso / train_sd)
        #   report.emo     = prediction_dict  (результат model.fit)
        #   report.cogn    = prediction_dict
        pass

    # ── Визуализация ───────────────────────────────────────────────────────────

    def plot(self, save_dir: str | Path = 'results') -> 'Report':
        """
        Строит графики для всех имеющихся результатов.

        Для результатов обучения (dict вида {subject_id: {'val': .., 'ar': ..}}):
          → столбчатая диаграмма точности по субъектам

        save_dir : директория для сохранения графиков
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        for attr in vars(self):
            val = getattr(self, attr)
            if self._is_training_result(val):
                path = save_dir / f'{attr}_accuracy.png'
                self._plot_subject_accuracy(val, str(path), title=attr)

        return self

    def save(self, path: str | Path) -> 'Report':
        """Сохраняет все результаты в JSON файл."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {}
        for attr in vars(self):
            val = getattr(self, attr)
            try:
                # Преобразование типов NumPy в стандартные типы Python для JSON-сериализации
                data[attr] = json.loads(
                    json.dumps(val, default=self._json_default)
                )
            except Exception:
                data[attr] = str(val)

        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f'Отчёт сохранён: {path}')
        return self

    def to_dataframe(self, result_attr: str) -> pd.DataFrame:
        """
        Преобразует результат model.fit() в DataFrame.

        result_attr : имя атрибута (например 'emo')
        """
        val = getattr(self, result_attr)
        return pd.DataFrame({
            'trial':        range(1, len(val['valence']) + 1),
            'valence_pred': val['valence'],
            'arousal_pred': val['arousal'],
            'val_prob':     np.round(val['val_prob'], 3),
            'ar_prob':      np.round(val['ar_prob'], 3),
        })

    # ── Вспомогательные ────────────────────────────────────────────────────────

    @staticmethod
    def _is_training_result(val) -> bool:
        """Проверяет, является ли значение словарём результатов обучения."""
        return (
            isinstance(val, dict)
            and 'mean' in val
            and isinstance(list(val.values())[0], dict)
            and 'val' in list(val.values())[0]
        )

    @staticmethod
    def _json_default(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f'Неподдерживаемый тип для JSON-сериализации: {type(obj)}')

    @staticmethod
    def _plot_subject_accuracy(results: dict, save_path: str, title: str = ''):
        """Столбчатая диаграмма точности по субъектам."""
        subjects = sorted(k for k in results if k != 'mean')
        val_accs = [results[s]['val'] for s in subjects]
        ar_accs  = [results[s]['ar']  for s in subjects]
        mean_val = results['mean']['val']
        mean_ar  = results['mean']['ar']

        x     = np.arange(len(subjects))
        width = 0.4
        fig, ax = plt.subplots(figsize=(14, 5))

        b1 = ax.bar(x - width / 2, val_accs, width,
                    label='Валентность', color='steelblue', alpha=0.85)
        b2 = ax.bar(x + width / 2, ar_accs,  width,
                    label='Возбуждение', color='tomato', alpha=0.85)

        ax.axhline(mean_val, color='steelblue', linestyle='--', linewidth=1.2,
                   label=f'Ср. Вал = {mean_val:.1f}%')
        ax.axhline(mean_ar,  color='tomato',    linestyle='--', linewidth=1.2,
                   label=f'Ср. Воз = {mean_ar:.1f}%')
        ax.axhline(50, color='gray', linestyle=':', linewidth=1.0,
                   label='Случайный уровень 50%')

        for bar in list(b1) + list(b2):
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5,
                        f'{h:.0f}', ha='center', va='bottom', fontsize=6)

        ax.set_xlabel('Субъект')
        ax.set_ylabel('Точность (%)')
        ax.set_title(f'Точность классификации — {title}')
        ax.set_xticks(x)
        ax.set_xticklabels([f's{s:02d}' for s in subjects], rotation=45)
        ax.set_ylim(0, 105)
        ax.legend(loc='lower right', fontsize=9)
        ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f'График: {save_path}')
