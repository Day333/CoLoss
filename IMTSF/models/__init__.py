from dataclasses import replace

from .cru import CRUConfig, CRUForecaster
from .grud import GRUDConfig, GRUDForecaster
from .patch_models import HiPatchConfig, HiPatchForecaster, PatchGNNConfig, PatchGNNForecaster

MODEL_CONFIGS = {"CRU": CRUConfig, "GRU-D": GRUDConfig, "Hi-Patch": HiPatchConfig, "PatchGNN": PatchGNNConfig}
MODELS = {"CRU": CRUForecaster, "GRU-D": GRUDForecaster, "Hi-Patch": HiPatchForecaster, "PatchGNN": PatchGNNForecaster}


def model_name(config):
    return next(name for name, cls in MODEL_CONFIGS.items() if type(config) is cls)


def bind_channels(config, channels):
    if config.channels is not None and config.channels != channels:
        raise ValueError("Model channel count differs from the data")
    return replace(config, channels=channels)


def build_model(config):
    return MODELS[model_name(config)](config)
