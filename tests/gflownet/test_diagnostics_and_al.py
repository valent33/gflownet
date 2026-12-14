import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

GFN_ROOT = Path(__file__).resolve().parents[2]
PHASE1_SRC = GFN_ROOT.parent / "Phase1" / "src"
for _p in (GFN_ROOT, PHASE1_SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from VEM import oracle_fn
from al_loop import ALConfig, run_al_loop
from diagnostics import (
    compute_logz_diagnostics,
    compute_sample_diagnostics,
    log_diagnostics_to_wandb,
)
from hydra import compose, initialize
from gflownet.utils.common import gflownet_from_config
from reward import reward_peak_new
from run_beta_sweep import PRESETS, build_train_overrides

MODELS_CONT_DIR = GFN_ROOT.parent / "Phase1" / "models_continuous"


@pytest.mark.skipif(
    not (MODELS_CONT_DIR / "XGBoost_5000.pkl").exists(),
    reason="Continuous surrogate pickles not generated in Phase1/models_continuous",
)
def test__diagnostics_logz_and_samples_on_cplasma():
    with initialize(version_base="1.1", config_path="../../config"):
        cfg = compose(
            config_name="train",
            overrides=[
                "env=cplasma",
                "proxy=cplasma",
                "device=cpu",
                "gflownet.optimizer.n_train_steps=10",
                "logger.do.online=False",
            ],
        )
    gfn = gflownet_from_config(cfg)
    gfn.train()

    logz = compute_logz_diagnostics(gfn, n_trajs=32, n_mc=200, seed=42)
    for key in [
        "learned_logZ",
        "mc_true_logZ",
        "elbo_logZ",
        "is_logZ",
        "kl_estimate",
        "ess",
        "ess_frac",
        "tb_residual_mean",
        "tb_residual_mse",
    ]:
        assert key in logz and np.isfinite(logz[key])
    assert 0.0 < logz["ess_frac"] <= 1.0 + 1e-6
    assert logz["kl_estimate"] >= -1.0

    samples = compute_sample_diagnostics(
        gfn, n_samples=40, eval_oracle=True, reward_fn_name="reward_peak_new", seed=42
    )
    assert samples["n_samples"] == 40
    assert 0.0 < samples["unique_frac"] <= 1.0
    assert "oracle_gfn" in samples and "oracle_random" in samples
    assert set(samples["peaks_gfn"].keys()) == {
        "GLOBAL",
        "trap",
        "local_A",
        "local_B",
        "1D_ridge",
    }


def test__valentin_al_loop_with_cplasma(tmp_path, monkeypatch):
    monkeypatch.chdir(GFN_ROOT)
    cfg = ALConfig(
        n_init=12,
        init_method="latin_hypercube",
        sampling_strategy=[{"random": 1}, {"gflownet": 1}],
        n_candidates=10,
        n_candidates_per_iter=3,
        acquisition="top_k",
        reward_fn_name="reward_peak_new",
        gfn_n_train_steps=5,
        gfn_batch_size=4,
        output_dir=str(tmp_path),
        seed=42,
    )
    X_all, y_all = run_al_loop(cfg, reward_fn=reward_peak_new, oracle_fn=oracle_fn)
    run_dir = tmp_path / "run_0"
    assert (run_dir / "al_metrics.csv").exists()
    assert (run_dir / "dataset.csv").exists()
    assert (run_dir / "gflownet_p0" / "ckpts" / "final.ckpt").exists()
    assert len(X_all) == 12 + 2 * 3
    assert y_all.shape == (18, 4)

    metrics = pd.read_csv(run_dir / "al_metrics.csv")
    assert len(metrics) == 3


def test__wandb_offline_integration(tmp_path, monkeypatch):
    import torch
    from omegaconf import OmegaConf
    from gflownet.utils.logger import Logger

    monkeypatch.chdir(GFN_ROOT)

    # 1. Standalone Logger (wandb 0.27 compatibility + offline run dir)
    gfn_logdir = tmp_path / "gfn_wb"
    cfg_dict = OmegaConf.create(
        {
            "do": {"online": True, "times": True},
            "project_name": "plasma-gflownet",
            "logdir": {"path": str(gfn_logdir), "ckpts": "ckpts", "overwrite": True},
            "lightweight": False,
            "debug": False,
        }
    )
    logger = Logger(
        config=cfg_dict,
        do=cfg_dict.do,
        project_name="plasma-gflownet",
        logdir=cfg_dict.logdir,
        lightweight=False,
        debug=False,
        run_name="unit-test",
        run_name_date=False,
        run_name_job=False,
        tags=["test-tag"],
        mode="offline",
    )
    assert logger.run is not None
    assert "test-tag" in logger.run.tags
    logger.log_metrics({"Loss": torch.tensor(1.25), "empty": None}, step=1)
    logger.log_rewards_and_scores(
        torch.tensor([0.2, 0.8]),
        torch.tensor([-1.6, -0.2]),
        torch.tensor([0.3, 0.7]),
        step=1,
        prefix="Train",
    )
    logger.log_time({"iter": 0.05}, use_context=True, step=1)
    logger.log_summary({"best": 0.8})
    logger.end()
    logger.end()  # idempotent
    assert any((gfn_logdir / "wandb").glob("offline-run-*"))

    # 2. AL loop with opt-in offline W&B
    al_dir = tmp_path / "al"
    al_cfg = ALConfig(
        n_init=12,
        sampling_strategy={"random": 2},
        n_candidates=10,
        n_candidates_per_iter=3,
        use_wandb=True,
        wandb_mode="offline",
        output_dir=str(al_dir),
        seed=7,
    )
    run_al_loop(al_cfg, reward_fn=reward_peak_new, oracle_fn=oracle_fn)
    assert any((al_dir / "run_0" / "wandb").glob("offline-run-*"))

    # 3. Diagnostics summary table logging in offline mode
    diag_wb_dir = tmp_path / "diag_wb"
    dummy_report = [
        {
            "rundir": str(gfn_logdir),
            "env": "cplasma",
            "reward_function": "exponential",
            "training": {"n_steps": 100, "loss_last_100": 1.25},
            "logz": {
                "learned_logZ": 8.5,
                "mc_true_logZ": 9.5,
                "elbo_logZ": 8.4,
                "is_logZ": 9.1,
                "kl_estimate": 1.1,
                "ess_frac": 0.35,
                "tb_residual_mse": 1.05,
            },
            "samples": {
                "oracle_gfn": {"mean": 0.7, "max": 0.99, "gt_0.70": 500, "gt_0.85": 300},
                "proxy_calibration": {"pearson_r": 0.58, "spearman_rho": 0.51},
                "peaks_gfn": {
                    "GLOBAL": {"count": 800, "gt_0.65": 600},
                    "trap": {"count": 100, "gt_0.65": 0},
                    "local_A": {"count": 50, "gt_0.65": 2},
                    "local_B": {"count": 30, "gt_0.65": 0},
                    "1D_ridge": {"count": 20, "gt_0.65": 0},
                },
            },
        }
    ]
    log_diagnostics_to_wandb(
        dummy_report,
        mode="offline",
        wandb_dir=diag_wb_dir,
    )
    assert any((diag_wb_dir / "wandb").glob("offline-run-*"))


def test__run_beta_sweep_presets_and_dry_run(tmp_path):
    expected = {
        "identity_15k",
        "exp_b8",
        "exp_b9_5_noreplay",
        "exp_b10_5_noreplay",
        "exp_b12_noreplay",
        "exp_b12_lowreplay",
        "exp_b12_divreplay",
        "exp_b16_divreplay",
    }
    assert set(PRESETS.keys()) == expected
    overrides = build_train_overrides(
        "exp_b10_5_noreplay",
        run_dir=tmp_path / "exp_b10_5_noreplay",
        device="cpu",
        steps=50,
    )
    assert "env=cplasma" in overrides
    assert "proxy=cplasma" in overrides
    assert "+proxy.reward_function_kwargs.beta=10.5" in overrides
    assert "gflownet.optimizer.n_train_steps=50" in overrides
