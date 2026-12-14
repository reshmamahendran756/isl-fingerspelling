"""A tiny BiGRU + CTC model, used for the overfit test (pipeline sanity check).

A GRU reads the frames one by one and keeps a memory; "Bi" = one GRU reads forwards and
one backwards, so every frame sees the whole clip. A linear layer then gives, for every
frame, a score for each of the 28 symbols (blank, space, a-z). CTC loss turns those
per-frame scores into a loss for the whole word, without knowing which frame is which
letter.
"""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class BiGRUCTC(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, hidden: int = 128, layers: int = 2,
                 dropout: float = 0.0):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden)
        self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True,
                          bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.out = nn.Linear(2 * hidden, num_classes)

    def forward(self, x: torch.Tensor, x_lens: torch.Tensor) -> torch.Tensor:
        """x (B, T, F), x_lens (B,) -> log-probabilities (B, T, C)."""
        h = torch.relu(self.proj(x))
        # "packing" makes the GRU skip the zero padding at the end of short clips
        packed = pack_padded_sequence(h, x_lens.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = self.gru(packed)
        h, _ = pad_packed_sequence(h, batch_first=True, total_length=x.shape[1])
        return self.out(h).log_softmax(dim=-1)
