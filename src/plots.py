"""
Графики результатов.
"""
import matplotlib.pyplot as plt
import numpy as np


def plot_subject_accuracy(results: dict, save_path: str):
    """
    Столбчатая диаграмма точности по субъектам.

    results: {subject_id: {'val': ..., 'ar': ...}, ..., 'mean': {...}}
    """
    subjects = [k for k in results if k != 'mean']
    subjects = sorted(subjects)

    val_accs = [results[s]['val'] for s in subjects]
    ar_accs  = [results[s]['ar']  for s in subjects]
    mean_val = results['mean']['val']
    mean_ar  = results['mean']['ar']

    x = np.arange(len(subjects))
    width = 0.4

    fig, ax = plt.subplots(figsize=(14, 5))

    bars1 = ax.bar(x - width/2, val_accs, width, label='Валентность',
                   color='steelblue', alpha=0.85)
    bars2 = ax.bar(x + width/2, ar_accs,  width, label='Возбуждение',
                   color='tomato', alpha=0.85)

    # Горизонтальные линии средних
    ax.axhline(mean_val, color='steelblue', linestyle='--', linewidth=1.2,
               label=f'Ср. Валентность = {mean_val:.1f}%')
    ax.axhline(mean_ar,  color='tomato',    linestyle='--', linewidth=1.2,
               label=f'Ср. Возбуждение  = {mean_ar:.1f}%')
    ax.axhline(50, color='gray', linestyle=':', linewidth=1.0, label='Случайный уровень 50%')

    ax.set_xlabel('Субъект')
    ax.set_ylabel('Точность (%)')
    ax.set_title('Точность классификации эмоций по субъектам')
    ax.set_xticks(x)
    ax.set_xticklabels([f's{s:02d}' for s in subjects], rotation=45)
    ax.set_ylim(0, 105)
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(axis='y', alpha=0.3)

    # Значения над столбцами
    for bar in bars1:
        h = bar.get_height()
        if h > 0:
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.5,
                    f'{h:.0f}', ha='center', va='bottom', fontsize=6)
    for bar in bars2:
        h = bar.get_height()
        if h > 0:
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.5,
                    f'{h:.0f}', ha='center', va='bottom', fontsize=6)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f'График сохранён: {save_path}')


def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray,
                   label: str, save_path: str):
    """
    Матрица ошибок для бинарной классификации.
    """
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
    cm   = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=['Low', 'High'])

    fig, ax = plt.subplots(figsize=(4, 4))
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(f'Матрица ошибок — {label}')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f'Матрица ошибок: {save_path}')
