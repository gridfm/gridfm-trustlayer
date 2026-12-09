"""Cross-validated choice of `k_nn` and the kernel shape (`k_nn: auto`)."""

from __future__ import annotations

import json
import textwrap

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest

from gridfm_trustlayer import (
    KernelIntervalCalibrator,
    NaiveIntervalCalibrator,
    TrustLayer,
    load_interval_artifact,
)
from gridfm_trustlayer.cli import main
from gridfm_trustlayer.conformal.tuning import (
    DEFAULT_TUNING_K_GRID,
    REASON_NO_CANDIDATE_KNN,
    REASON_SMALLEST_WIDTH,
    TuningOptions,
    tune_kernel_settings,
    tune_n_eff_target,
)
from tests.test_tuning import (
    _kernel_config,
    _synthetic,
    _validate,
    _write_kernel_dataset,
)

pytestmark = pytest.mark.filterwarnings(
    "ignore::gridfm_trustlayer.KernelFallbackWarning"
)


def _tune(options: TuningOptions, seed: int = 0, **kwargs):
    predictions, truth = _synthetic(seed=seed)
    kwargs.setdefault("bandwidth", "knn")
    return tune_kernel_settings(
        {"": (predictions, truth, ("Vm",))},
        alpha=0.2,
        strat="n_outages",
        options=options,
        **kwargs,
    )[""]


# ------------------------------------------------------------------ options


def test_k_options_are_read_and_checked() -> None:
    options = TuningOptions.from_config(
        {"k_grid": [400, 50, 400], "kernel_shapes": ["box", "Gaussian", "box"]}
    )
    assert options.k_grid == (50, 400)
    assert options.kernel_shapes == ("box", "gaussian")
    assert TuningOptions().parameter_grid("knn") == tuple(
        float(k) for k in DEFAULT_TUNING_K_GRID
    )
    assert TuningOptions(k_range=(30.0, 90.0), search="random").smallest_parameter(
        "knn"
    ) == pytest.approx(30.0)


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"k_grid": [50.5, 100]}, "whole numbers"),
        ({"k_grid": [0, 100]}, ">= 1"),
        ({"k_range": [90, 30]}, "low <= high"),
        ({"kernel_shapes": ["triangle"]}, "unsupported values"),
        ({"kernel_shapes": []}, "non-empty list"),
    ],
)
def test_invalid_k_options_are_rejected(raw: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        TuningOptions.from_config(raw)


@pytest.mark.parametrize(
    ("bandwidth", "options", "message"),
    [
        ("n_eff", TuningOptions(k_grid=(50, 100)), "tuning.k_grid sets k_nn"),
        ("n_eff", TuningOptions(k_range=(50.0, 100.0)), "tuning.k_range sets k_nn"),
        ("n_eff", TuningOptions(kernel_shapes=("box",)), "requires bandwidth: knn"),
        ("knn", TuningOptions(grid=(100.0, 200.0)), "tuning.grid sets n_eff_target"),
        (
            "knn",
            TuningOptions(n_eff_range=(50.0, 100.0)),
            "tuning.n_eff_range sets n_eff_target",
        ),
    ],
)
def test_options_of_the_other_bandwidth_rule_are_refused(
    bandwidth, options, message
) -> None:
    with pytest.raises(ValueError, match=message):
        options.check_bandwidth(bandwidth)
    with pytest.raises(ValueError, match=message):
        _tune(options, bandwidth=bandwidth)


# ------------------------------------------------------------------ cross-validation


def test_both_shapes_are_evaluated_and_the_rule_picks_the_narrowest() -> None:
    options = TuningOptions(
        folds=3, k_grid=(20, 60, 150), kernel_shapes=("gaussian", "box")
    )
    result = _tune(options)

    candidates = result.candidates
    assert len(candidates) == 6
    assert set(candidates["kernel_shape"]) == {"gaussian", "box"}
    assert candidates["n_eff_target"].isna().all()
    assert (candidates["bandwidth"] == "knn").all()
    assert set(result.details["kernel_shape"]) == {"gaussian", "box"}
    # Widths are relative to the largest k with the configured (Gaussian) shape.
    reference = candidates[
        (candidates["k_nn"] == 150) & (candidates["kernel_shape"] == "gaussian")
    ]
    assert reference["relative_width"].iloc[0] == 1.0

    eligible = candidates[candidates["eligible"]]
    best = eligible.sort_values(
        ["relative_width", "k_nn"], ascending=[True, False]
    ).iloc[0]
    assert result.reason == REASON_SMALLEST_WIDTH
    assert result.selected_k_nn == best["k_nn"]
    assert result.selected_kernel_shape == best["kernel_shape"]
    assert candidates["selected"].sum() == 1
    assert np.isnan(result.selected_n_eff_target)
    summary = result.summary()
    json.dumps(summary)  # stored in the artifact as JSON
    assert summary["selected_k_nn"] == result.selected_k_nn
    assert summary["selected_kernel_shape"] == result.selected_kernel_shape
    assert summary["k_grid"] == [20, 60, 150]
    assert summary["grid"] is None and summary["selected_n_eff_target"] is None


def test_k_nn_auto_equals_a_fit_with_the_chosen_setting() -> None:
    predictions, truth = _synthetic()
    test, _ = _synthetic(n=200, seed=5)
    options = TuningOptions(
        folds=3, k_grid=(20, 60, 150), kernel_shapes=("gaussian", "box")
    )

    layer = TrustLayer.fit(
        predictions,
        truth,
        alpha=0.2,
        method="kernel",
        strat="n_outages",
        bandwidth="knn",
        k_nn="auto",
        tuning_options=options,
    )

    result = layer.tuning["Vm"]
    calibrator = layer.calibrators["Vm"]
    assert isinstance(calibrator, KernelIntervalCalibrator)
    assert (calibrator.k_nn, calibrator.kernel_shape) == (
        result.selected_k_nn,
        result.selected_kernel_shape,
    )
    assert predictions.scenario_embeddings is not None
    assert result.selected_k_nn is not None
    by_hand = KernelIntervalCalibrator.fit(
        predictions,
        truth,
        alpha=0.2,
        channel_names=("Vm",),
        strat="n_outages",
        embeddings=predictions.scenario_embeddings,
        bandwidth="knn",
        k_nn=result.selected_k_nn,
        kernel_shape=result.selected_kernel_shape,
    )
    expected = by_hand.predict_intervals(test)["Vm"]
    actual = layer.predict_intervals(test)["Vm"]
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_array_equal(actual[1], expected[1])


def test_without_an_eligible_k_the_kernel_becomes_the_element_method() -> None:
    # On this data neither k reaches the target in every stratum with zero
    # tolerance: the weights become uniform, a box over the largest stratum,
    # even though only the Gaussian shape was tried.
    predictions, truth = _synthetic(seed=0)
    test, _ = _synthetic(n=200, seed=6)
    options = TuningOptions(folds=3, k_grid=(40, 150), coverage_tolerance=0.0)

    layer = TrustLayer.fit(
        predictions,
        truth,
        alpha=0.2,
        method="kernel",
        strat="n_outages",
        bandwidth="knn",
        k_nn="auto",
        tuning_options=options,
    )

    result = layer.tuning["Vm"]
    largest = int(np.bincount(predictions.scenario_columns["n_outages"]).max())
    assert result.reason == REASON_NO_CANDIDATE_KNN
    assert (result.selected_k_nn, result.selected_kernel_shape) == (largest, "box")
    # The table records the setting used, as its only selected row.
    selected = result.candidates[result.candidates["selected"]]
    assert len(selected) == 1
    assert (selected["k_nn"].iloc[0], selected["kernel_shape"].iloc[0]) == (
        largest,
        "box",
    )
    assert not result.candidates["eligible"].any()
    element = NaiveIntervalCalibrator.fit(
        predictions, truth, alpha=0.2, channel_names=("Vm",), strat="n_outages"
    )
    actual = layer.predict_intervals(test)["Vm"]
    expected = element.predict_intervals(test)["Vm"]
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_array_equal(actual[1], expected[1])


def test_random_search_draws_whole_k_within_the_range() -> None:
    options = TuningOptions(
        folds=3, search="random", budget=5, k_range=(25.0, 200.0), seed=3
    )
    result = _tune(options)

    k = result.candidates["k_nn"]
    assert len(result.candidates) == 5
    assert k.between(25, 200).all()
    assert (k == k.round()).all()
    assert result.summary()["k_range"] == [25.0, 200.0]


def test_k_nn_tuning_does_not_depend_on_the_threads() -> None:
    options = TuningOptions(folds=3, k_grid=(20, 60), kernel_shapes=("gaussian", "box"))
    serial, parallel = (_tune(options, n_jobs=n_jobs) for n_jobs in (1, 2))
    pd.testing.assert_frame_equal(parallel.candidates, serial.candidates)
    pd.testing.assert_frame_equal(parallel.details, serial.details)
    assert parallel.summary() == serial.summary()


def test_n_eff_tables_keep_their_columns_first() -> None:
    predictions, truth = _synthetic()
    result = tune_n_eff_target(
        predictions,
        truth,
        alpha=0.2,
        channel_names=("Vm",),
        options=TuningOptions(folds=3, grid=(50.0, 200.0)),
    )

    assert list(result.candidates.columns) == [
        "n_eff_target",
        "distance",
        "coverage",
        "worst_margin",
        "relative_width",
        "fallback_share",
        "eligible",
        "selected",
        "bandwidth",
        "k_nn",
        "kernel_shape",
    ]
    assert list(result.details.columns)[:10] == [
        "n_eff_target",
        "distance",
        "channel",
        "scope",
        "n_scenarios",
        "coverage",
        "threshold",
        "meets_target",
        "mean_width",
        "infinite_width_share",
    ]
    assert (result.candidates["kernel_shape"] == "gaussian").all()
    assert result.candidates["k_nn"].isna().all()
    assert result.selected_k_nn is None


# ------------------------------------------------------------------ config


def test_k_nn_auto_is_accepted_with_kernel_and_knn(tmp_path) -> None:
    _validate(
        _kernel_config(
            tmp_path,
            """\
            bandwidth: knn
            k_nn: auto
            kernel_shape: box
            tuning:
              folds: 4
              k_grid: [50, 200]
              kernel_shapes: [gaussian, box]
            """,
        )
    )


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (
            "bandwidth: n_eff\nk_nn: auto\n",
            "requires cp_type: kernel and bandwidth: knn",
        ),
        (
            "bandwidth: knn\nk_nn: auto\nn_eff_target: auto\n",
            "cannot both be set",
        ),
        (
            "bandwidth: n_eff\nn_eff_target: auto\ntuning:\n  k_grid: [50, 100]\n",
            "tuning.k_grid sets k_nn",
        ),
        (
            "bandwidth: n_eff\nn_eff_target: auto\ntuning:\n  kernel_shapes: [box]\n",
            "requires bandwidth: knn",
        ),
        (
            "bandwidth: knn\nk_nn: auto\ntuning:\n  grid: [100, 300]\n",
            "tuning.grid sets n_eff_target",
        ),
        (
            (
                "bandwidth: knn\nk_nn: auto\nkernel_shape: box\nn_eff_min: 60\n"
                "tuning:\n  k_grid: [50, 100]\n"
            ),
            "tuning.k_grid contains values below n_eff_min",
        ),
        ("bandwidth: n_eff\nkernel_shape: box\n", "kernel_shape: box requires"),
        ("bandwidth: knn\nkernel_shape: triangle\n", "Unsupported kernel_shape"),
        (
            "bandwidth: knn\nkernel_shape: box\nk_nn: 3\n",
            r"k_nn \(3\) is below n_eff_min",
        ),
        ("bandwidth: knn\nk_nn: many\n", "k_nn must be an integer or 'auto'"),
    ],
)
def test_invalid_k_nn_configs_are_rejected(tmp_path, extra: str, message: str) -> None:
    if "n_eff_min" not in extra and "k_nn: 3" in extra:
        extra += "n_eff_min: 5\n"
    with pytest.raises(ValueError, match=message):
        _validate(_kernel_config(tmp_path, extra))


def test_a_gaussian_k_grid_may_go_below_n_eff_min(tmp_path) -> None:
    # A Gaussian kernel set by k_nn weighs more scenarios than k_nn, so a small
    # k is not refused as it is for the box.
    _validate(
        _kernel_config(
            tmp_path,
            "bandwidth: knn\nk_nn: auto\nn_eff_min: 60\ntuning:\n  k_grid: [50, 100]\n",
        )
    )


# ------------------------------------------------------------------ CLI end to end


def _cli_config(tmp_path, kernel: str) -> tuple[str, dict[str, str]]:
    (tmp_path / "cal").mkdir()
    (tmp_path / "test").mkdir()
    cal = _write_kernel_dataset(tmp_path / "cal", n=300, seed=1)
    test = _write_kernel_dataset(tmp_path / "test", n=200, seed=2)
    artifact = tmp_path / "out" / "kernel.trustlayer"
    config_path = tmp_path / "trust_config.yaml"
    config_path.write_text(
        textwrap.dedent(
            """\
            version: 1
            task_name: PowerFlow
            cp_type: kernel
            alpha: 0.2
            variables: [Vm]
            n_eff_min: 5
            """
        )
        + textwrap.dedent(kernel)
        + textwrap.dedent(
            f"""\
            inputs:
              calibration:
                predictions: {cal["pred"]}
                embeddings: {cal["emb"]}
                pf_node: {cal["bus"]}
                pf_edge: {cal["branch"]}
              test:
                predictions: {test["pred"]}
                embeddings: {test["emb"]}
                pf_node: {test["bus"]}
                pf_edge: {test["branch"]}
            outputs:
              artifact: {artifact}
              calibrated_predictions: {tmp_path / "out" / "calibrated.parquet"}
            save_figures: false
            """
        ),
        encoding="utf-8",
    )
    return str(config_path), {"artifact": str(artifact), "out": str(tmp_path / "out")}


def test_compute_tunes_k_nn_and_the_shape_and_records_them(tmp_path, capsys) -> None:
    config, paths = _cli_config(
        tmp_path,
        """\
        bandwidth: knn
        k_nn: auto
        tuning:
          folds: 3
          k_grid: [20, 60, 150]
          kernel_shapes: [gaussian, box]
        """,
    )

    assert main(["compute", "--config", config]) == 0
    out = capsys.readouterr().out
    assert "kernel tuning (volt): k_nn = " in out
    assert ", kernel_shape = " in out

    calibrator = load_interval_artifact(paths["artifact"])
    assert isinstance(calibrator, KernelIntervalCalibrator)
    assert calibrator.tuning is not None
    assert calibrator.bandwidth == "knn"
    assert calibrator.k_nn == calibrator.tuning["selected_k_nn"]
    assert calibrator.kernel_shape == calibrator.tuning["selected_kernel_shape"]
    report = pd.read_csv(f"{paths['out']}/kernel_kernel_tuning.csv")
    assert len(report) == 6
    assert set(report["kernel_shape"]) == {"gaussian", "box"}
    assert report["n_eff_target"].isna().all()
    details = pd.read_csv(f"{paths['out']}/kernel_kernel_tuning_details.csv")
    assert {"bandwidth", "k_nn", "kernel_shape"} <= set(details.columns)

    assert main(["calibrate", "--config", config]) == 0


def test_compute_with_a_box_kernel_and_the_command_line_options(tmp_path) -> None:
    config, paths = _cli_config(tmp_path, "bandwidth: knn\nk_nn: 40\n")

    assert main(["compute", "--config", config, "--kernel-shape", "box"]) == 0
    calibrator = load_interval_artifact(paths["artifact"])
    assert isinstance(calibrator, KernelIntervalCalibrator)
    assert (calibrator.kernel_shape, calibrator.k_nn) == ("box", 40)

    assert main(["compute", "--config", config, "--k-nn", "auto"]) == 0
    calibrator = load_interval_artifact(paths["artifact"])
    assert isinstance(calibrator, KernelIntervalCalibrator)
    assert calibrator.tuning is not None
    assert calibrator.k_nn == calibrator.tuning["selected_k_nn"]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (
            ["--k-nn", "auto", "--bandwidth", "n_eff"],
            "k_nn auto requires cp_type kernel",
        ),
        (["--kernel-shape", "box", "--bandwidth", "n_eff"], "requires bandwidth knn"),
        (["--kernel-shape", "triangle"], "Unsupported kernel_shape"),
    ],
)
def test_compute_refuses_invalid_command_line_options(
    tmp_path, arguments, message
) -> None:
    config, _ = _cli_config(tmp_path, "bandwidth: knn\nk_nn: 40\n")
    with pytest.raises(ValueError, match=message):
        main(["compute", "--config", config, *arguments])
