"""Our model: a two-hand-aware Conformer + CTC for ISL fingerspelling (Phase 5).

What a Conformer is (simple words)
----------------------------------
A Conformer reads the whole sequence of frames and builds, for every frame, a vector that
also knows about the other frames. Each Conformer block has four parts:
  1. feed-forward (half): a small MLP applied to every frame on its own
  2. self-attention: every frame looks at ALL other frames and takes what it needs
     ("which earlier/later frames help to decide what this frame shows?"). Good for
     long-range context: e.g. the first letter of a word helps with the last one.
  3. convolution: every frame looks at its NEAR neighbours (a window of `conv_kernel`
     frames). Good for short movements: one letter lasts about 8 frames in ISL-FS.
  4. feed-forward (half) again, then a LayerNorm.
Every part is added to its input ("residual"), so a block can also learn to change little.
Conformers come from speech recognition, where the input is also a fast time series.

What makes it two-hand-aware (each switchable in the config, for ablations)
---------------------------------------------------------------------------
  part_embedding      embed left hand, right hand, body pose and the two-hand features
                      SEPARATELY, then fuse them (on), instead of one linear layer over the
                      whole feature vector (off).
  shared_hand_encoder the two hands use the same small network plus a learned "this is
                      the left / right hand" vector (on), or two separate networks (off).
                      Sharing lets each hand learn from the other's data.
  missing_hand_token  when MediaPipe did not find a hand in a frame, its embedding is
                      replaced by a learned "hand missing" vector (on), instead of the
                      embedding of all-zero numbers (off). The model then knows the hand is
                      unknown rather than "at the shoulder centre, not moving".
  frame_head          extra output for the frame-level letter loss (train.frame_loss_weight).
The other switches live in the data part of the config: normalisation, swap fix, gap
interpolation, two-hand features (preprocess:) and hand dropout (augment:).

Input: features from src/data/preprocess.frame_features; the column groups come from
src/data/feature_groups.py (passed in as `groups`). Output: CTC log-probabilities
(B, T, num_classes), one per input frame (no frames are dropped).
"""
import torch
from torch import nn


def mlp(d_in: int, d_out: int, dropout: float) -> nn.Sequential:
    """Two linear layers with a GELU in between (embeds one body part)."""
    return nn.Sequential(nn.Linear(d_in, d_out), nn.LayerNorm(d_out), nn.GELU(),
                         nn.Dropout(dropout), nn.Linear(d_out, d_out))


class FeedForward(nn.Module):
    def __init__(self, d: int, mult: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d * mult), nn.SiLU(),
                                 nn.Dropout(dropout), nn.Linear(d * mult, d), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class ConvModule(nn.Module):
    """Conformer convolution: pointwise conv + GLU gate, depthwise conv over time
    (each channel looks at `kernel` neighbouring frames), pointwise conv.
    Padding frames are set to 0 first, so they cannot leak into real frames."""

    def __init__(self, d: int, kernel: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.pw1 = nn.Conv1d(d, 2 * d, 1)
        self.dw = nn.Conv1d(d, d, kernel, padding=kernel // 2, groups=d)
        self.norm2 = nn.LayerNorm(d)          # LayerNorm, not BatchNorm: no padding statistics
        self.pw2 = nn.Conv1d(d, d, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad):                # x (B, T, d), pad (B, T) True = padding
        h = self.norm(x).masked_fill(pad[..., None], 0.0).transpose(1, 2)   # (B, d, T)
        h = nn.functional.glu(self.pw1(h), dim=1)
        h = self.dw(h.masked_fill(pad[:, None, :], 0.0))
        h = nn.functional.silu(self.norm2(h.transpose(1, 2))).transpose(1, 2)
        return self.drop(self.pw2(h).transpose(1, 2))


class ConformerBlock(nn.Module):
    def __init__(self, d: int, heads: int, ff_mult: int, kernel: int, dropout: float):
        super().__init__()
        self.ff1 = FeedForward(d, ff_mult, dropout)
        self.attn_norm = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.attn_drop = nn.Dropout(dropout)
        self.conv = ConvModule(d, kernel, dropout)
        self.ff2 = FeedForward(d, ff_mult, dropout)
        self.out_norm = nn.LayerNorm(d)

    def forward(self, x, pad):
        x = x + 0.5 * self.ff1(x)
        h = self.attn_norm(x)
        h, _ = self.attn(h, h, h, key_padding_mask=pad, need_weights=False)
        x = x + self.attn_drop(h)
        x = x + self.conv(x, pad)
        x = x + 0.5 * self.ff2(x)
        return self.out_norm(x)


def sinusoidal_positions(T: int, d: int, device) -> torch.Tensor:
    """(T, d) fixed position code (as in the Transformer paper), so attention knows the
    order of the frames."""
    pos = torch.arange(T, device=device, dtype=torch.float32)[:, None]
    i = torch.arange(0, d, 2, device=device, dtype=torch.float32)
    angle = pos / (10000 ** (i / d))
    pe = torch.zeros(T, d, device=device)
    pe[:, 0::2] = torch.sin(angle)
    pe[:, 1::2] = torch.cos(angle[:, : d // 2])
    return pe


class TwoHandConformer(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, groups: dict | None = None,
                 d_model: int = 192, n_layers: int = 4, n_heads: int = 4, ff_mult: int = 2,
                 conv_kernel: int = 15, dropout: float = 0.2, part_dim: int = 128,
                 part_embedding: bool = True, shared_hand_encoder: bool = True,
                 missing_hand_token: bool = True, frame_head: bool = False):
        super().__init__()
        self.part_embedding = part_embedding
        self.shared = shared_hand_encoder
        self.missing_token = missing_hand_token
        if part_embedding or missing_hand_token:
            assert groups is not None, "part_embedding / missing_hand_token need the feature groups"
        if groups is not None:
            assert sum(len(v) for v in groups.values()) == in_dim, "groups do not match in_dim"
            for name, idx in groups.items():                 # column indices, saved with the model
                self.register_buffer(f"idx_{name}", torch.tensor(idx, dtype=torch.long), persistent=False)

        if part_embedding:
            n_hand = len(groups["left"])
            if shared_hand_encoder:
                self.hand_enc = mlp(n_hand, part_dim, dropout)
                self.side = nn.Parameter(torch.zeros(2, part_dim))       # "left" / "right" vectors
            else:
                self.left_enc = mlp(n_hand, part_dim, dropout)
                self.right_enc = mlp(n_hand, part_dim, dropout)
            self.pose_enc = mlp(len(groups["pose"]), part_dim, dropout)
            n_two = len(groups["two_hand"])
            self.two_enc = mlp(n_two, part_dim, dropout) if n_two else None
            n_parts = 3 + (1 if n_two else 0)
            self.fuse = nn.Linear(n_parts * part_dim + 2, d_model)      # + the 2 presence flags
            hand_dim = part_dim
        else:
            self.inp = nn.Linear(in_dim, d_model)
            hand_dim = d_model
        if missing_hand_token:
            # one learned vector per hand, used where that hand was not found
            self.missing = nn.Parameter(torch.zeros(2, hand_dim))
        self.inp_norm = nn.LayerNorm(d_model)
        self.inp_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(ConformerBlock(d_model, n_heads, ff_mult, conv_kernel, dropout)
                                    for _ in range(n_layers))
        self.out = nn.Linear(d_model, num_classes)
        self.frame_out = nn.Linear(d_model, num_classes) if frame_head else None

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, F) features -> (B, T, d_model) frame vectors."""
        if not self.part_embedding:
            h = self.inp(x)
            if self.missing_token:
                # no separate hands here: add the "missing" vector of each lost hand
                flags = x[..., self.idx_flags]                          # (B, T, 2): 1 = present
                h = h + (1 - flags) @ self.missing
            return h
        flags = x[..., self.idx_flags]
        if self.shared:
            left = self.hand_enc(x[..., self.idx_left]) + self.side[0]
            right = self.hand_enc(x[..., self.idx_right]) + self.side[1]
        else:
            left, right = self.left_enc(x[..., self.idx_left]), self.right_enc(x[..., self.idx_right])
        if self.missing_token:
            left = torch.where(flags[..., :1] > 0.5, left, self.missing[0])
            right = torch.where(flags[..., 1:] > 0.5, right, self.missing[1])
        parts = [left, right, self.pose_enc(x[..., self.idx_pose])]
        if self.two_enc is not None:
            parts.append(self.two_enc(x[..., self.idx_two_hand]))
        return self.fuse(torch.cat(parts + [flags], dim=-1))

    def forward(self, x: torch.Tensor, x_lens: torch.Tensor, return_frame: bool = False):
        """x (B, T, F), x_lens (B,) -> CTC log-probabilities (B, T, C).
        With return_frame=True: (log-probabilities, frame-letter logits (B, T, C))."""
        B, T, _ = x.shape
        pad = torch.arange(T, device=x.device)[None, :] >= x_lens.to(x.device)[:, None]   # (B, T)
        h = self.embed(x)
        h = self.inp_drop(self.inp_norm(h) + sinusoidal_positions(T, h.shape[-1], x.device))
        for block in self.blocks:
            h = block(h, pad)
        lp = self.out(h).log_softmax(dim=-1)
        if return_frame:
            assert self.frame_out is not None, "model.frame_head is off"
            return lp, self.frame_out(h)
        return lp
