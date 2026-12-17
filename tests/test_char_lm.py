"""Character LM, shallow fusion in beam search, and test-time augmentation (TTA)."""
import math

import numpy as np
import torch

from src.data.text import CHAR_TO_ID, NUM_CLASSES, decode
from src.utils.char_lm import VOCAB, CharNgramLM
from src.utils.metrics import beam_search_nbest


def test_lm_probabilities_sum_to_one_and_roundtrip(tmp_path):
    lm = CharNgramLM(5).fit(["priya", "pragyan", "rahul", "raj kumar"])
    for hist in ["", "pri", "raj k", "zzzz"]:
        assert abs(sum(math.exp(lm.logp(hist, c)) for c in VOCAB) - 1.0) < 1e-9
    assert lm.score("priya") > lm.score("pryia")             # seen spelling is more likely
    lm.save(tmp_path / "lm.json", meta={"x": 1})
    lm2 = CharNgramLM.load(tmp_path / "lm.json")
    assert abs(lm2.score("rahul") - lm.score("rahul")) < 1e-12 and lm2.meta == {"x": 1}


def _frames(text_probs):
    """Build (T, C) log-probs: each entry is {char: prob}, the rest goes to blank."""
    lp = np.full((len(text_probs), NUM_CLASSES), 1e-6)
    for t, d in enumerate(text_probs):
        for ch, p in d.items():
            lp[t, CHAR_TO_ID[ch]] = p
        lp[t, 0] = max(1e-6, 1 - sum(d.values()))
    lp /= lp.sum(1, keepdims=True)
    return np.log(lp)


def test_no_lm_is_the_plain_search_and_lm_can_fix_a_letter():
    # acoustically "rahyl" is slightly ahead of "rahul"
    lp = _frames([{"r": .9}, {}, {"a": .9}, {}, {"h": .9}, {}, {"y": .5, "u": .45}, {}, {"l": .9}])
    plain = beam_search_nbest(lp, 10, 5)
    lm = CharNgramLM(5).fit(["rahul", "rahul gandhi", "raul"])
    assert beam_search_nbest(lp, 10, 5, lm=lm, alpha=0.0, beta=0.0) == plain
    assert decode(plain[0][0]) == "rahyl"
    fused = beam_search_nbest(lp, 10, 5, lm=lm, alpha=0.5, beta=0.0)
    assert decode(fused[0][0]) == "rahul"
    assert fused[0][1] >= fused[1][1]                        # sorted best first


def test_tta_single_speed_is_exact_and_three_speeds_are_probabilities():
    from src.infer import model_log_probs, stretch_probs
    from src.data.preprocess import PreprocessConfig, feature_dim
    from src.models import build_model
    pcfg = PreprocessConfig.from_dict({"normalize": True, "velocity": True})
    torch.manual_seed(0)
    model = build_model({"name": "mlp_bilstm", "mlp_dim": 16, "mlp_layers": 1, "lstm_hidden": 8,
                         "lstm_layers": 1, "dropout": 0.0}, feature_dim(pcfg), NUM_CLASSES).eval()
    rng = np.random.default_rng(0)
    coords = rng.normal(size=(40, 54, 2)).astype(np.float32) * 0.1
    mask = np.ones((40, 54), dtype=np.uint8)
    from src.data.preprocess import frame_features
    feats = frame_features(coords, mask, pcfg)
    with torch.no_grad():
        plain = model(torch.from_numpy(feats)[None], torch.tensor([len(feats)]))[0].numpy()
    assert np.array_equal(model_log_probs(model, coords, mask, pcfg, (1.0,)), plain)
    for mode in ("logprob", "prob"):
        tta = model_log_probs(model, coords, mask, pcfg, (0.9, 1.0, 1.1), mode)
        assert tta.shape == plain.shape
        assert np.allclose(np.exp(tta).sum(1), 1.0, atol=1e-5)
    assert np.allclose(stretch_probs(np.eye(3), 3), np.eye(3))
