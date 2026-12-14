"""Proxy for the continuous plasma deposition environment."""

import pickle
import sys
from pathlib import Path
from typing import List, Union

import hydra
import numpy as np
import pandas as pd
import torch
from hydra.utils import get_original_cwd

PHASE1_SRC = Path(__file__).resolve().parents[3] / "Phase1" / "src"
if str(PHASE1_SRC) not in sys.path:
    sys.path.insert(0, str(PHASE1_SRC))

from VEM import TARGET_NAMES, oracle_fn
from machinelearning import build_models, normalize_y, preprocess
from reward import reward_latent, reward_peak, reward_peak_new
from space import PLASMA_ENV, Space

from gflownet.proxy.base import Proxy
from gflownet.utils.common import tfloat

REWARD_FNS = {
    "reward_peak": reward_peak,
    "reward_latent": reward_latent,
    "reward_peak_new": reward_peak_new,
}

PARAM_NAMES = [p.name for p in PLASMA_ENV]


def _load_first_existing(path_candidates: List[Path]):
    """Return the first unpickled artifact found among ``path_candidates``."""
    for path in path_candidates:
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except FileNotFoundError:
            continue
    raise FileNotFoundError(f"None of these files exist: {path_candidates}")


def _bootstrap_model(models_path: Path, n, bootstrap_n: int, bootstrap_seed: int):
    """Train and save a surrogate proxy from random VEM samples if artifacts are missing."""
    print(
        f"[ContinuousPlasmaRewardProxy] No complete model found in {models_path}, "
        "training a new one..."
    )
    space = Space(PLASMA_ENV)
    df_x = space.sample_batch(bootstrap_n, strategy="random", seed=bootstrap_seed)

    numpy_state = np.random.get_state()
    try:
        np.random.seed(bootstrap_seed)
        df_y = pd.DataFrame(
            oracle_fn(df_x, space),
            columns=TARGET_NAMES,
            index=df_x.index,
        )
    finally:
        np.random.set_state(numpy_state)

    X, x_pipeline = preprocess(df_x)
    y, y_scaler = normalize_y(df_y)
    model = build_models()["XGBoost"]
    if hasattr(model, "n_jobs"):
        model.set_params(n_jobs=1)
    model.fit(X, y)

    models_path.mkdir(parents=True, exist_ok=True)
    artifacts = {
        models_path / f"x_pipeline_{n}.pkl": x_pipeline,
        models_path / f"XGBoost_{n}.pkl": model,
        models_path / f"y_scaler_{n}.pkl": y_scaler,
    }
    for path, artifact in artifacts.items():
        with open(path, "wb") as f:
            pickle.dump(artifact, f)

    return x_pipeline, model, y_scaler


class ContinuousPlasmaRewardProxy(Proxy):
    """Surrogate reward proxy for :class:`gflownet.envs.cplasma.ContinuousPlasma`."""

    def __init__(
        self,
        models_path: str,
        n: int = 5000,
        reward_fn: str = "reward_peak_new",
        bootstrap_if_missing: bool = True,
        bootstrap_n: int = 5000,
        bootstrap_seed: int = 33,
        **kwargs,
    ):
        if reward_fn not in REWARD_FNS:
            raise ValueError(
                f"Unknown reward_fn '{reward_fn}'. Available: {list(REWARD_FNS)}"
            )
        self.reward_fn = REWARD_FNS[reward_fn]
        self.param_names = PARAM_NAMES

        models_path = Path(models_path)
        if not models_path.is_absolute():
            base_dir = (
                Path(get_original_cwd())
                if hydra.core.hydra_config.HydraConfig.initialized()
                else Path.cwd()
            )
            candidate = base_dir / models_path
            if not candidate.exists():
                repo_candidate = Path(__file__).resolve().parents[2] / models_path
                if repo_candidate.exists():
                    candidate = repo_candidate
            models_path = candidate
        models_path = models_path.resolve()

        x_pipeline_paths = [
            models_path / f"x_pipeline_{n}.pkl",
            models_path / "x_pipeline.pkl",
            models_path / "x_pipeline_XGBoost.pkl",
        ]
        model_paths = [
            models_path / f"XGBoost_{n}.pkl",
            models_path / f"{n}.pkl",
            models_path / "XGBoost.pkl",
        ]
        y_scaler_paths = [
            models_path / f"y_scaler_{n}.pkl",
            models_path / "y_scaler.pkl",
            models_path / "y_scaler_XGBoost.pkl",
        ]
        try:
            self.x_pipeline = _load_first_existing(x_pipeline_paths)
            self.model = _load_first_existing(model_paths)
            self.y_scaler = _load_first_existing(y_scaler_paths)
        except FileNotFoundError:
            if not bootstrap_if_missing:
                raise
            self.x_pipeline, self.model, self.y_scaler = _bootstrap_model(
                models_path, n, bootstrap_n, bootstrap_seed
            )

        if hasattr(self.model, "n_jobs"):
            self.model.set_params(n_jobs=1)
        super().__init__(**kwargs)

    def setup(self, env=None):
        """Attach the environment reference if needed by the proxy caller."""
        self.env = env

    def __call__(self, states: Union[List, np.ndarray]) -> torch.Tensor:
        """Predict coating properties for decoded states and score them."""
        if len(states) == 0:
            return tfloat(np.empty(0), device=self.device, float_type=self.float)
        df_x = pd.DataFrame(states, columns=self.param_names)
        X, _ = preprocess(df_x, self.x_pipeline)
        y_pred = self.model.predict(X)
        y_pred = self.y_scaler.inverse_transform(y_pred)
        rewards = self.reward_fn(y_pred)
        return tfloat(np.atleast_1d(rewards), device=self.device, float_type=self.float)


PlasmaRewardProxy = ContinuousPlasmaRewardProxy
