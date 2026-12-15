"""Which columns of the per-frame feature vector belong to which body part.

`preprocess.frame_features` builds one long vector per frame:
    [positions of 54 points] [velocities of 54 points] [two-hand features] [2 presence flags]
with the points ordered left hand (0-20), right hand (21-41), pose (42-53), and D numbers
per point (x, y, and z if use_z). The two-hand-aware model (src/models/twohand_conformer.py)
embeds each hand separately, so it needs to know which columns are which. This file works
that out from the preprocessing config. tests/test_phase5.py checks it against
frame_features itself.
"""
from src.data.preprocess import N_POINTS, PreprocessConfig, feature_dim

N_TWO_HAND = 1 + 1 + 25 + 10          # must match preprocess.feature_dim


def feature_groups(cfg: PreprocessConfig) -> dict[str, list[int]]:
    """Column indices per group: "left", "right", "pose" (positions + velocities of their
    points), "two_hand" (empty if two_hand_features is off), "flags" ([left present,
    right present])."""
    D = 3 if cfg.use_z else 2
    point_blocks = [0]                                   # start column of each point block
    if cfg.velocity:
        point_blocks.append(N_POINTS * D)

    def cols(first_point: int, last_point: int) -> list[int]:
        out = []
        for start in point_blocks:
            out += list(range(start + first_point * D, start + (last_point + 1) * D))
        return out

    end_points = N_POINTS * D * len(point_blocks)
    n_two = N_TWO_HAND if cfg.two_hand_features else 0
    groups = {
        "left": cols(0, 20),
        "right": cols(21, 41),
        "pose": cols(42, 53),
        "two_hand": list(range(end_points, end_points + n_two)),
        "flags": [end_points + n_two, end_points + n_two + 1],
    }
    assert sum(len(v) for v in groups.values()) == feature_dim(cfg)
    return groups
