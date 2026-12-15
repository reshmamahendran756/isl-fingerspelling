"""MLP-BiLSTM + CTC: our re-implementation of the ISL-FS-Dense keypoint baseline.

The ISL-FS-Dense paper (ICPR 2026) reports an "MLP-BiLSTM" keypoint model, but the paper
was not public when we wrote this (2026-12-15), so the exact layer sizes are unknown.
We use the usual design for this kind of model; every size below is OUR choice and can
be changed in configs/baseline_mlp.yaml:

  per frame:  features (F) -> MLP (Linear -> LayerNorm -> ReLU -> Dropout) x n_layers
  over time:  BiLSTM (n layers; one LSTM reads forwards, one backwards, so every frame
              "sees" the whole clip)
  per frame:  Linear -> scores for the 28 symbols (CTC blank, space, a-z)

An LSTM is like the GRU of the overfit test (a memory that is updated frame by frame),
with one extra gate. The original model was trained with frame labels + word labels;
ours uses word-level CTC only (we have no frame labels).
"""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class MLPBiLSTM(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, mlp_dim: int = 256, mlp_layers: int = 2,
                 lstm_hidden: int = 192, lstm_layers: int = 2, dropout: float = 0.3,
                 frame_head: bool = False):
        super().__init__()
        layers, d = [], in_dim
        for _ in range(mlp_layers):
            layers += [nn.Linear(d, mlp_dim), nn.LayerNorm(mlp_dim), nn.ReLU(), nn.Dropout(dropout)]
            d = mlp_dim
        self.mlp = nn.Sequential(*layers)
        self.lstm = nn.LSTM(d, lstm_hidden, num_layers=lstm_layers, batch_first=True,
                            bidirectional=True, dropout=dropout if lstm_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(2 * lstm_hidden, num_classes)
        # optional second head for the frame-level letter loss (see src/train.py); created
        # only when used, so the baseline's weights are initialised exactly as before
        self.frame_out = nn.Linear(2 * lstm_hidden, num_classes) if frame_head else None

    def forward(self, x: torch.Tensor, x_lens: torch.Tensor, return_frame: bool = False):
        """x (B, T, F), x_lens (B,) -> CTC log-probabilities (B, T, C).
        With return_frame=True: (log-probabilities, frame-letter logits (B, T, C))."""
        h = self.mlp(x)
        # "packing" makes the LSTM skip the zero padding at the end of short clips
        packed = pack_padded_sequence(h, x_lens.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = self.lstm(packed)
        h, _ = pad_packed_sequence(h, batch_first=True, total_length=x.shape[1])
        h = self.drop(h)
        lp = self.out(h).log_softmax(dim=-1)
        if return_frame:
            assert self.frame_out is not None, "model.frame_head is off"
            return lp, self.frame_out(h)
        return lp
