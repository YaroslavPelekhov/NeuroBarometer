"""
Класс Model — обёртка над нейронной сетью для обучения и инференса.

Обучение:
  model = Model(net=TemporalNet)
  results = model.train_loso(features_dict)   # {subject_id: Features}
  model.save('models/deap_loso.pt')

Инференс:
  model = Model('models/deap_loso.pt')
  result = model.fit(features)
  # result: {'valence': array, 'arousal': array, 'val_prob': array, 'ar_prob': array}

Несовпадение числа EEG-каналов (DEAP vs NeuroBarometer):
  model.fit() автоматически выполняет маппинг каналов или адаптацию размерности;
  недостающие признаки заполняются нулями.
"""
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class Model:

    def __init__(self, source=None, net=None, **net_kwargs):
        """
        source     : путь к .pt файлу для загрузки модели, или None (новая)
        net        : класс сети, например TemporalNet
                     (если None — используется TemporalNet по умолчанию)
        net_kwargs : аргументы конструктора сети (in_ppg, in_gsr и т.д.)
                     in_eeg задаётся автоматически из данных при обучении
        """
        self.net      = None    # экземпляр сети (nn.Module)
        self.meta     = {}      # метаданные: точность, параметры, in_eeg, n_wins
        self._scalers = {}      # StandardScaler по ключу ('eeg', 'ppg', 'gsr')
        self._net_cls = net
        self._net_kw  = net_kwargs

        if source is not None:
            self.load(source)

    # ── Обучение ──────────────────────────────────────────────────────────────

    def train_loso(
        self,
        features_dict: dict,
        epochs:        int   = 100,
        lr:            float = 1e-3,
        weight_decay:  float = 1e-4,
        batch_size:    int   = 16,
        patience:      int   = 15,
    ) -> dict:
        """
        Leave-One-Subject-Out кросс-валидация.

        features_dict : {subject_id: Features}
          Каждый Features должен содержать .eeg, .ppg, .gsr, .labels, .n_wins

        Возвращает словарь результатов:
          {subject_id: {'val': acc%, 'ar': acc%}, ..., 'mean': {'val': .., 'ar': ..}}

        После вызова self.net содержит финальную модель,
        обученную на всех субъектах.
        """
        ids    = sorted(features_dict.keys())
        n_wins = features_dict[ids[0]].n_wins

        # По-субъектная Z-нормализация устраняет индивидуальные различия
        # в абсолютных амплитудах сигналов — стандартный приём для межсубъектного EEG.
        features_dict = self._per_subj_scale(features_dict)

        results = {}

        print(f'LOSO: {len(ids)} субъектов, {n_wins} окон/триал, устройство: {DEVICE}')

        for test_id in ids:
            train_ids = [i for i in ids if i != test_id]

            Xtr, ytr = self._concat(features_dict, train_ids)
            Xte, yte = self._concat(features_dict, [test_id])
            Xtr, Xte = self._fit_scale(Xtr, Xte)

            self.net = self._make_net(Xtr['eeg'].shape[1]).to(DEVICE)
            v, a = self._train_fold(
                Xtr, ytr, Xte, yte, n_wins,
                epochs, lr, weight_decay, batch_size, patience,
            )
            results[test_id] = {'val': round(v, 1), 'ar': round(a, 1)}
            print(f'  s{test_id:02d}: Val {v:.1f}%  Ar {a:.1f}%')

        mv = float(np.mean([r['val'] for r in results.values()]))
        ma = float(np.mean([r['ar']  for r in results.values()]))
        results['mean'] = {'val': round(mv, 2), 'ar': round(ma, 2)}
        print(f'Средняя LOSO: Val {mv:.2f}%  Ar {ma:.2f}%')

        # Финальная модель — обучаем на всех субъектах
        Xall, yall = self._concat(features_dict, ids)
        scalers = {}
        for k in ('eeg', 'ppg', 'gsr'):
            sc = StandardScaler().fit(Xall[k])
            Xall[k] = sc.transform(Xall[k])
            scalers[k] = sc
        self._scalers = scalers

        in_eeg = Xall['eeg'].shape[1]
        self.net = self._make_net(in_eeg).to(DEVICE)
        self._train_fold(Xall, yall, Xall, yall, n_wins,
                         epochs, lr, weight_decay, batch_size, patience)

        self.meta.update({
            'protocol': 'loso',
            'val_acc':  mv,
            'ar_acc':   ma,
            'in_eeg':   in_eeg,
            'n_wins':   n_wins,
        })
        return results

    def train_sd(
        self,
        features_dict: dict,
        n_folds:       int   = 5,
        epochs:        int   = 100,
        lr:            float = 1e-3,
        weight_decay:  float = 1e-4,
        batch_size:    int   = 16,
        patience:      int   = 15,
    ) -> dict:
        """
        Subject-Dependent: GroupKFold внутри каждого субъекта.

        features_dict : {subject_id: Features}
        n_folds       : число фолдов для кросс-валидации

        Возвращает словарь результатов аналогичного вида.
        """
        from sklearn.model_selection import GroupKFold

        ids    = sorted(features_dict.keys())
        n_wins = features_dict[ids[0]].n_wins

        # По-субъектная Z-нормализация
        features_dict = self._per_subj_scale(features_dict)

        results = {}

        print(f'SD: {len(ids)} субъектов, {n_folds}-fold, устройство: {DEVICE}')

        for sid in ids:
            f        = features_dict[sid]
            n_trials = len(f.labels)
            groups   = np.repeat(np.arange(n_trials), n_wins)   # window → trial id
            X        = {'eeg': f.eeg, 'ppg': f.ppg, 'gsr': f.gsr}

            fold_vals, fold_ars = [], []
            gkf = GroupKFold(n_splits=n_folds)

            for tr_idx, te_idx in gkf.split(f.eeg, groups=groups):
                # Получаем id триалов в каждом сплите
                tr_trials = np.unique(groups[tr_idx])
                te_trials = np.unique(groups[te_idx])

                Xtr = {k: v[tr_idx] for k, v in X.items()}
                Xte = {k: v[te_idx] for k, v in X.items()}

                # Метки trial-level (не window-level)
                ytr = f.labels[tr_trials]
                yte = f.labels[te_trials]

                Xtr, Xte = self._fit_scale(Xtr, Xte)
                self.net  = self._make_net(Xtr['eeg'].shape[1]).to(DEVICE)
                v, a = self._train_fold(
                    Xtr, ytr, Xte, yte, n_wins,
                    epochs, lr, weight_decay, batch_size, patience,
                )
                fold_vals.append(v)
                fold_ars.append(a)

            v, a = float(np.mean(fold_vals)), float(np.mean(fold_ars))
            results[sid] = {'val': round(v, 1), 'ar': round(a, 1)}
            print(f'  s{sid:02d}: Val {v:.1f}%  Ar {a:.1f}%')

        mv = float(np.mean([r['val'] for r in results.values()]))
        ma = float(np.mean([r['ar']  for r in results.values()]))
        results['mean'] = {'val': round(mv, 2), 'ar': round(ma, 2)}
        print(f'Средняя SD: Val {mv:.2f}%  Ar {ma:.2f}%')

        self.meta.update({'protocol': 'sd', 'val_acc': mv, 'ar_acc': ma})
        return results

    # ── Инференс ──────────────────────────────────────────────────────────────

    def fit(self, features) -> dict:
        """
        Предсказание для одной записи.

        features : Features объект (должен содержать .eeg, .ppg, .gsr, .n_wins)

        Обработка несовпадения числа EEG-признаков:
          - если у записи больше EEG-каналов чем у модели — лишние отбрасываются
          - если меньше — недостающие заполняются нулями

        Возвращает:
          {'valence': (n_trials,), 'arousal': (n_trials,),
           'val_prob': (n_trials,), 'ar_prob': (n_trials,)}
        """
        if self.net is None:
            raise RuntimeError(
                'Модель не загружена. Используйте Model("path.pt") '
                'или вызовите train_loso() / train_sd().'
            )
        self.net.eval()

        eeg = features.eeg.copy()
        ppg = features.ppg.copy()
        gsr = features.gsr.copy()

        in_eeg = self.meta.get('in_eeg', eeg.shape[1])

        # Маппинг EEG-каналов в порядок обучающего датасета.
        # Если каналы NeuroBarometer (SHARED_CH), переставляем в DEAP-порядок.
        eeg_ch = getattr(features, 'eeg_ch_names', None)
        if eeg_ch is not None and eeg.shape[1] != in_eeg:
            from src.data import _DEAP_EEG_CH
            n_feat_per_ch = eeg.shape[1] // len(eeg_ch)
            eeg_out = np.zeros((eeg.shape[0], in_eeg), dtype=np.float32)
            for b_idx, ch in enumerate(eeg_ch):
                if ch in _DEAP_EEG_CH:
                    d_idx = _DEAP_EEG_CH.index(ch)
                    dst_s = d_idx * n_feat_per_ch
                    dst_e = dst_s + n_feat_per_ch
                    if dst_e <= in_eeg:
                        eeg_out[:, dst_s:dst_e] = eeg[:, b_idx*n_feat_per_ch:(b_idx+1)*n_feat_per_ch]
            eeg = eeg_out
        elif eeg.shape[1] != in_eeg:
            # Адаптация размерности без маппинга каналов (обратная совместимость)
            adapted = np.zeros((eeg.shape[0], in_eeg), dtype=np.float32)
            adapted[:, :min(eeg.shape[1], in_eeg)] = eeg[:, :min(eeg.shape[1], in_eeg)]
            eeg = adapted

        # Нормализация: по-субъектная Z-нормализация, затем глобальное масштабирование
        for arr in (eeg, ppg, gsr):
            sc = StandardScaler()
            arr[:] = sc.fit_transform(arr)
        if self._scalers:
            eeg = self._scalers['eeg'].transform(eeg)
            ppg = self._scalers['ppg'].transform(ppg)
            gsr = self._scalers['gsr'].transform(gsr)

        # Определяем структуру триалов
        n_wins_model = self.meta.get('n_wins', features.n_wins)
        wins_per_trial = getattr(features, 'wins_per_trial', None)

        if wins_per_trial is not None:
            n_trials = len(wins_per_trial)
        else:
            # Равномерная длина триалов (DEAP-формат)
            n_trials = eeg.shape[0] // n_wins_model
            wins_per_trial = [n_wins_model] * n_trials

        # Формирование тензоров с дополнением нулями до n_wins_model
        def to_padded(arr):
            n_feat = arr.shape[1]
            out = np.zeros((n_trials, n_wins_model, n_feat), dtype=np.float32)
            offset = 0
            for t, nw in enumerate(wins_per_trial):
                take = min(nw, n_wins_model)
                out[t, :take] = arr[offset:offset + take]
                offset += nw
            return torch.from_numpy(out).float().to(DEVICE)

        with torch.no_grad():
            vl, al = self.net(to_padded(eeg), to_padded(ppg), to_padded(gsr))

        vp = torch.softmax(vl, 1)[:, 1].cpu().numpy()
        ap = torch.softmax(al, 1)[:, 1].cpu().numpy()

        return {
            'valence':  (vp > 0.5).astype(int),
            'arousal':  (ap > 0.5).astype(int),
            'val_prob': vp,
            'ar_prob':  ap,
        }

    # ── Сохранение / загрузка ──────────────────────────────────────────────────

    def save(self, path: str | Path):
        """Сохраняет веса, скейлеры и метаданные в .pt файл."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'state_dict': self.net.state_dict(),
            'meta':       self.meta,
            'scalers':    self._scalers,
        }, path)
        print(f'Модель сохранена: {path}  meta={self.meta}')

    def load(self, path: str | Path):
        """Загружает модель из .pt файла."""
        path    = Path(path)
        payload = torch.load(str(path), map_location='cpu')
        self.meta     = payload.get('meta', {})
        self._scalers = payload.get('scalers', {})
        in_eeg        = self.meta.get('in_eeg', 192)
        self.net      = self._make_net(in_eeg)
        self.net.load_state_dict(payload['state_dict'])
        self.net.to(DEVICE)
        print(f'Модель загружена: {path}  meta={self.meta}')

    # ── Внутренние методы ──────────────────────────────────────────────────────

    def _make_net(self, in_eeg: int) -> nn.Module:
        """Создаёт экземпляр сети с заданной размерностью EEG."""
        if self._net_cls is None:
            from src.nets import TemporalNet
            cls = TemporalNet
        else:
            cls = self._net_cls
        return cls(in_eeg=in_eeg, **self._net_kw)

    @staticmethod
    def _concat(features_dict, ids):
        """
        Объединяет Features нескольких субъектов.
        Возвращает:
          X : {'eeg': (total_wins, feat), 'ppg': ..., 'gsr': ...}
          y : (total_trials, 2)  — trial-level метки
        """
        eeg = np.concatenate([features_dict[i].eeg    for i in ids])
        ppg = np.concatenate([features_dict[i].ppg    for i in ids])
        gsr = np.concatenate([features_dict[i].gsr    for i in ids])
        y   = np.concatenate([features_dict[i].labels for i in ids])  # trial-level
        return {'eeg': eeg, 'ppg': ppg, 'gsr': gsr}, y

    @staticmethod
    def _fit_scale(Xtr, Xte):
        """StandardScaler: обучаем на train, применяем на train и test."""
        Xtr_out, Xte_out = {}, {}
        for k in ('eeg', 'ppg', 'gsr'):
            sc = StandardScaler().fit(Xtr[k])
            Xtr_out[k] = sc.transform(Xtr[k])
            Xte_out[k] = sc.transform(Xte[k])
        return Xtr_out, Xte_out

    @staticmethod
    def _per_subj_scale(features_dict):
        """
        Per-subject Z-score нормализация признаков.

        Стандартный приём для межсубъектного EEG:
        убирает индивидуальные различия в абсолютных амплитудах (смещение/масштаб),
        сохраняя относительные паттерны, связанные с эмоциональным состоянием.

        Возвращает новый словарь с нормализованными копиями;
        оригинальный features_dict и исходные кэши не изменяются.
        """
        import copy
        out = {}
        for sid, f in features_dict.items():
            f2 = copy.copy(f)   # поверхностное копирование: поля labels и n_wins используются совместно
            for k in ('eeg', 'ppg', 'gsr'):
                arr = getattr(f, k)
                if arr is not None:
                    sc = StandardScaler()
                    setattr(f2, k, sc.fit_transform(arr).astype(np.float32))
            out[sid] = f2
        return out

    def _train_fold(
        self,
        Xtr, ytr, Xte, yte,
        n_wins,
        max_epochs, lr, wd, batch_size, patience,
    ) -> tuple[float, float]:
        """
        Обучает self.net на одном fold.

        Xtr : {'eeg': (n_tr_wins, feat), 'ppg': ..., 'gsr': ...}
        ytr : (n_tr_trials, 2) — trial-level метки
        Xte : аналогично для теста
        yte : (n_te_trials, 2)

        Возвращает (val_accuracy_%, ar_accuracy_%).
        """
        model    = self.net
        n_tr     = ytr.shape[0]
        n_te     = yte.shape[0]

        def to_seq(X, n):
            return {k: torch.from_numpy(v.reshape(n, n_wins, -1)).float()
                    for k, v in X.items()}

        tr_seq = to_seq(Xtr, n_tr)
        te_seq = to_seq(Xte, n_te)

        yv_tr = torch.from_numpy(ytr[:, 0]).long()
        ya_tr = torch.from_numpy(ytr[:, 1]).long()

        dataset = TensorDataset(
            tr_seq['eeg'].to(DEVICE),
            tr_seq['ppg'].to(DEVICE),
            tr_seq['gsr'].to(DEVICE),
            yv_tr.to(DEVICE),
            ya_tr.to(DEVICE),
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        def weighted_ce(logits, labels):
            counts  = np.bincount(labels.cpu().numpy(), minlength=2)
            weights = torch.tensor(
                [1.0 / (c + 1) for c in counts], dtype=torch.float32
            ).to(DEVICE)
            return nn.CrossEntropyLoss(weight=weights)(logits, labels)

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=lr / 100)

        best_val, best_ar = 0.0, 0.0
        no_improve = 0
        best_state = None

        for _ in range(max_epochs):
            model.train()
            for eeg_b, ppg_b, gsr_b, yv_b, ya_b in loader:
                vl, al = model(eeg_b, ppg_b, gsr_b)
                loss = weighted_ce(vl, yv_b) + weighted_ce(al, ya_b)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()
            sch.step()

            model.eval()
            with torch.no_grad():
                vl, al = model(
                    te_seq['eeg'].to(DEVICE),
                    te_seq['ppg'].to(DEVICE),
                    te_seq['gsr'].to(DEVICE),
                )
            vp = vl.argmax(1).cpu().numpy()
            ap = al.argmax(1).cpu().numpy()
            v_acc = float((vp == yte[:, 0]).mean() * 100)
            a_acc = float((ap == yte[:, 1]).mean() * 100)

            if v_acc + a_acc > best_val + best_ar:
                best_val, best_ar = v_acc, a_acc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        return best_val, best_ar
