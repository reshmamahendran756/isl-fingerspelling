"""Model registry: build a model from the `model:` section of a YAML config.

    model:
      name: mlp_bilstm        # one of MODELS below
      ...                     # the other keys are passed to the model class
"""
from src.models.bigru_ctc import BiGRUCTC
from src.models.mlp_bilstm import MLPBiLSTM

MODELS = {"bigru_ctc": BiGRUCTC, "mlp_bilstm": MLPBiLSTM}


def build_model(model_cfg: dict, in_dim: int, num_classes: int):
    """Create the model named in model_cfg['name'] with the remaining keys as arguments."""
    kwargs = {k: v for k, v in model_cfg.items() if k != "name"}
    name = model_cfg["name"]
    if name == "handreader_kp":          # needs baselines/HandReader, so only imported when used
        from src.baselines.handreader_kp import HandReaderKP
        return HandReaderKP(in_dim, num_classes, **kwargs)
    assert name in MODELS, f"unknown model '{name}', choose from {sorted(MODELS)}"
    return MODELS[name](in_dim, num_classes, **kwargs)
