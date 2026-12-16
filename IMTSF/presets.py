"""Forecast windows and model/training defaults for each dataset."""

APN_TRAINING = {"epochs": 300, "patience": 5, "learning_rate": 0.001}

APN_WINDOWS = {
    "P12": {"observation": 24, "prediction": 24, "mode": "duration", "stride": 0},
    "HumanActivity": {"observation": 2000, "prediction": 2000, "mode": "duration", "stride": 4000},
    "USHCN": {"observation": 100, "prediction": 100, "mode": "duration-count", "stride": 0},
    "Seabirds": {"observation": 100, "prediction": 100, "mode": "duration", "stride": 0},
}

PROJECT_WINDOWS = {
    "P12": {"observation": 24, "prediction": 24, "mode": "duration", "stride": 0},
    "HumanActivity": {"observation": 2000, "prediction": 2000, "mode": "duration", "stride": 2000},
    "USHCN": {"observation": 100, "prediction": 100, "mode": "duration", "stride": 0},
    "Seabirds": {"observation": 100, "prediction": 100, "mode": "duration", "stride": 200},
}


def _cru(state_dim, num_basis, bandwidth, batch_size):
    return {"model_config": {"state_dim": state_dim, "hidden_dim": 50, "num_basis": num_basis, "bandwidth": bandwidth},
            "training": {"batch_size": batch_size}}


def _grud(batch_size):
    return {"model_config": {"hidden_dim": 100}, "training": {"batch_size": batch_size}}


def _hipatch(hidden_dim, n_heads, n_patches, **training):
    return {"model_config": {"hidden_dim": hidden_dim, "n_heads": n_heads, "n_layers": 2, "n_patches": n_patches},
            "training": training}


def _patchgnn(n_patches, batch_size):
    return {"model_config": {"hidden_dim": 64, "n_heads": 1, "n_layers": 1, "n_patches": n_patches,
                             "time_embedding_dim": 10, "node_dim": 10, "transformer_layers": 1, "hops": 1},
            "training": {"batch_size": batch_size}}


APN_MODELS = {
    "CRU": {
        "P12": _cru(20, 20, 10, 32),
        "HumanActivity": _cru(20, 15, 3, 32),
        "USHCN": _cru(10, 15, 3, 16),
        "Seabirds": _cru(10, 15, 3, 16),
    },
    "GRU-D": {
        "P12": _grud(32),
        "HumanActivity": _grud(32),
        "USHCN": _grud(16),
        "Seabirds": _grud(16),
    },
    "Hi-Patch": {
        "P12": _hipatch(128, 2, 4, batch_size=64, learning_rate=0.0005),
        "HumanActivity": _hipatch(64, 8, 4, batch_size=32),
        "USHCN": _hipatch(128, 4, 10, batch_size=32),
        "Seabirds": _hipatch(128, 4, 10, batch_size=32),
    },
    "PatchGNN": {
        "P12": _patchgnn(6, 32),
        "HumanActivity": _patchgnn(10, 32),
        "USHCN": _patchgnn(15, 16),
        "Seabirds": _patchgnn(15, 16),
    },
}
