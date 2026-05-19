"""
Определение нейронных сетей.

TemporalNet — мультимодальный классификатор эмоций:
  EEG + PPG + GSR → три энкодера → Bi-GRU → валентность + возбуждение

Входные размерности (пример DEAP, 2-секундные окна):
  eeg : (batch, n_windows, 192)   — 32 канала x 6 признаков
  ppg : (batch, n_windows, 12)
  gsr : (batch, n_windows,  8)

Выход:
  val_logits : (batch, 2)   — Low / High валентность
  ar_logits  : (batch, 2)   — Low / High возбуждение
"""
import torch
import torch.nn as nn


class TemporalNet(nn.Module):
    """
    Классификатор эмоций по мультимодальным биосигналам.

    Архитектура:
      Три независимых энкодера (EEG / PPG / GSR)
      → слияние конкатенацией (192 -> 128)
      → двунаправленный GRU по окнам триала (hidden 64, bidirectional -> 128)
      → два независимых линейных классификатора
    """

    def __init__(self, in_eeg: int = 192, in_ppg: int = 12, in_gsr: int = 8):
        """
        in_eeg : размерность EEG признаков (n_каналов * 6)
        in_ppg : размерность PPG признаков (12)
        in_gsr : размерность GSR признаков (8)
        """
        super().__init__()

        self.eeg_enc = self._enc(in_eeg, 128)
        self.ppg_enc = self._enc(in_ppg, 32)
        self.gsr_enc = self._enc(in_gsr, 32)

        self.fusion = nn.Sequential(
            nn.Linear(192, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )

        self.gru = nn.GRU(
            input_size=128, hidden_size=64, num_layers=2,
            batch_first=True, bidirectional=True, dropout=0.2,
        )

        self.val_head = nn.Linear(128, 2)   # валентность
        self.ar_head  = nn.Linear(128, 2)   # возбуждение

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @staticmethod
    def _enc(in_dim: int, out_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(0.3),
        )

    def forward(
        self,
        eeg: torch.Tensor,
        ppg: torch.Tensor,
        gsr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        eeg : (B, T, in_eeg)  — B триалов, T окон
        ppg : (B, T, in_ppg)
        gsr : (B, T, in_gsr)

        Возвращает:
          val_logits : (B, 2)
          ar_logits  : (B, 2)
        """
        B, T, _ = eeg.shape

        # Кодирование каждого окна независимо (объединение batch- и time-измерений)
        e = self.eeg_enc(eeg.reshape(B * T, -1)).reshape(B, T, -1)
        p = self.ppg_enc(ppg.reshape(B * T, -1)).reshape(B, T, -1)
        g = self.gsr_enc(gsr.reshape(B * T, -1)).reshape(B, T, -1)

        # Конкатенация мультимодальных представлений: (B, T, 128)
        h = self.fusion(torch.cat([e, p, g], dim=-1))

        # GRU по последовательности окон
        _, hn = self.gru(h)
        # hn: (n_layers * 2, B, 64) — последний слой двунаправленного GRU
        emb = torch.cat([hn[-2], hn[-1]], dim=-1)   # (B, 128)

        return self.val_head(emb), self.ar_head(emb)
