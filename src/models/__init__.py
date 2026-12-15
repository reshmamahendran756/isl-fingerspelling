"""Model registry: build a model from the `model:` section of a YAML config.

    model:
      name: mlp_bilstm        # one of MODELS below
      ...                     # the other keys are passed to the model class
"""
from src.models.bigru_ctc import BiGRUCTC
from src.models.mlp_bilstm import MLPBiLSTM
from src.models.twohand_conformer import TwoHandConformer

MODELS = {"bigru_ctc": BiGRUCTC, "mlp_bilstm": MLPBiLSTM, "twohand_conformer": TwoHandConformer}
NEEDS_GROUPS = {"twohand_conformer"}     # models that embed each hand separately


def build_model(model_cfg: dict, in_dim: int, num_classes: int, preprocess_cfg: dict | None = None):
    """Create the model named in model_cfg['name'] with the remaining keys as arguments.
    `preprocess_cfg` (the config's `preprocess:` part) is needed by models in NEEDS_GROUPS,
    which must know which feature columns belong to which hand."""
    kwargs = {k: v for k, v in model_cfg.items() if k != "name"}
    if model_cfg["name"] in NEEDS_GROUPS:
        from src.data.feature_groups import feature_groups
        from src.data.preprocess import PreprocessConfig
        assert preprocess_cfg is not None, f"{model_cfg['name']} needs the preprocess config"
        kwargs["groups"] = feature_groups(PreprocessConfig.from_dict(preprocess_cfg))
    name = model_cfg["name"]
    if name == "handreader_kp":          # needs baselines/HandReader, so only imported when used
        from src.baselines.handreader_kp import HandReaderKP
        return HandReaderKP(in_dim, num_classes, **kwargs)
    assert name in MODELS, f"unknown model '{name}', choose from {sorted(MODELS)}"
    return MODELS[name](in_dim, num_classes, **kwargs)
