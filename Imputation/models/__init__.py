from dataclasses import replace

from .dlinear import DLinearConfig, DLinearImputer
from .brits import BRITSConfig, BRITSImputer
from .grin import GRINConfig, GRINImputer
from .itransformer import ITransformerImputer, ModelConfig
from .patchtst import PatchTSTConfig, PatchTSTImputer
from .timesnet import TimesNetConfig, TimesNetImputer

MODEL_CONFIGS = {"iTransformer": ModelConfig, "DLinear": DLinearConfig,
                 "TimesNet": TimesNetConfig, "PatchTST": PatchTSTConfig,
                 "BRITS": BRITSConfig, "GRIN": GRINConfig}
MODELS = {"iTransformer": ITransformerImputer, "DLinear": DLinearImputer,
          "TimesNet": TimesNetImputer, "PatchTST": PatchTSTImputer,
          "BRITS": BRITSImputer, "GRIN": GRINImputer}


def model_name(config):
    for name, config_class in MODEL_CONFIGS.items():
        if type(config) is config_class:
            return name
    raise ValueError("Unsupported model configuration: " + type(config).__name__)


def build_model(config):
    name = model_name(config)
    return MODELS[name](config)


def bind_data_dimensions(config, channels, time_feature_dim):
    updates = {}
    for name, actual in [("channels", channels), ("time_feature_dim", time_feature_dim)]:
        if hasattr(config, name):
            expected = getattr(config, name)
            if expected is not None and expected != actual:
                raise ValueError("Model %s differs from the dataset (%s != %s)" % (name, expected, actual))
            updates[name] = actual
    return replace(config, **updates) if updates else config


def checkpoint_model_config(checkpoint):
    # Version-1 iTransformer checkpoints created before the model registry lack model_name.
    name = checkpoint.get("model_name", "iTransformer")
    if name not in MODEL_CONFIGS:
        raise ValueError("Unsupported checkpoint model: " + name)
    return MODEL_CONFIGS[name](**checkpoint["model_config"])


__all__ = ["ITransformerImputer", "ModelConfig", "DLinearConfig", "DLinearImputer",
           "TimesNetConfig", "TimesNetImputer", "PatchTSTConfig", "PatchTSTImputer",
           "BRITSConfig", "BRITSImputer", "GRINConfig", "GRINImputer",
           "MODEL_CONFIGS", "model_name", "build_model", "bind_data_dimensions", "checkpoint_model_config"]
