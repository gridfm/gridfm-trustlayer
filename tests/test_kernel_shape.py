"""The box kernel (`kernel_shape: box`): equal weight to the k nearest scenarios.

The bounds themselves are compared with the full-scan definition in
`tests/test_kcp_quantile.py`; these tests check the limits and the options: a
box over the whole stratum is the element method, `n_eff` is the number of
neighbours, invalid settings are refused, and the shape survives an artifact.
"""

from __future__ import annotations

import numpy as np
import pytest

from gridfm_trustlayer.conformal import (
    ChannelSet,
    KernelIntervalCalibrator,
    NaiveIntervalCalibrator,
)
from gridfm_trustlayer.conformal.kernel import _prepare_embeddings, _squared_distances
from gridfm_trustlayer.io.artifact import (
    load_interval_artifacts,
    save_interval_artifacts,
)
from tests.conformal_reference import box_kernel_weights

pytestmark = pytest.mark.filterwarnings(
    "ignore::gridfm_trustlayer.KernelFallbackWarning"
)

N_ELEMENTS = 5


def _sets(
    n: int, seed: int, *, dim: int = 3, step: float | None = None
) -> tuple[ChannelSet, ChannelSet]:
    """Predictions and true values with invalid entries and three strata."""

    rng = np.random.default_rng(seed)
    embeddings = rng.normal(size=(n, dim)).astype(np.float32)
    if step is not None:
        embeddings = (np.round(embeddings / step) * step).astype(np.float32)
    strata = rng.integers(0, 3, size=n)
    predicted = rng.normal(size=(n, N_ELEMENTS)).astype(np.float32)
    scale = 0.05 * (1.0 + np.abs(embeddings[:, :1]))
    true = (predicted + scale * rng.normal(size=predicted.shape)).astype(np.float32)
    valid = rng.random((n, N_ELEMENTS)) > 0.05

    def channel_set(values: np.ndarray) -> ChannelSet:
        return ChannelSet(
            scenario_ids=np.arange(n),
            entity_ids=np.arange(N_ELEMENTS),
            entity_name="bus",
            channels={"Vm": values},
            valid_masks={"Vm": valid},
            scenario_columns={"n_outages": strata},
            scenario_embeddings=embeddings,
        )

    return channel_set(predicted), channel_set(true)


def _fit(predictions: ChannelSet, truth: ChannelSet, **options):
    assert predictions.scenario_embeddings is not None
    return KernelIntervalCalibrator.fit(
        predictions,
        truth,
        alpha=options.pop("alpha", 0.1),
        channel_names=("Vm",),
        embeddings=predictions.scenario_embeddings,
        **options,
    )


@pytest.mark.parametrize("strat", [None, "n_outages"])
@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.3])
def test_box_over_the_whole_stratum_gives_the_element_bounds(strat, alpha) -> None:
    calibration, calibration_truth = _sets(300, seed=1)
    test, _ = _sets(90, seed=2)

    kernel = _fit(
        calibration,
        calibration_truth,
        alpha=alpha,
        strat=strat,
        bandwidth="knn",
        kernel_shape="box",
        k_nn=300,
    )
    element = NaiveIntervalCalibrator.fit(
        calibration, calibration_truth, alpha=alpha, channel_names=("Vm",), strat=strat
    )

    lower, upper = kernel.predict_intervals(test)["Vm"]
    expected_lower, expected_upper = element.predict_intervals(test)["Vm"]
    np.testing.assert_array_equal(lower, expected_lower)
    np.testing.assert_array_equal(upper, expected_upper)


def test_box_n_eff_is_the_number_of_neighbours_ties_included() -> None:
    # Coarse embeddings: many calibration scenarios sit at the k-th distance.
    calibration, calibration_truth = _sets(400, seed=3, dim=2, step=0.5)
    test, _ = _sets(60, seed=4, dim=2, step=0.5)
    calibrator = _fit(
        calibration, calibration_truth, bandwidth="knn", kernel_shape="box", k_nn=30
    )

    calibrator.predict_intervals(test)

    assert test.scenario_embeddings is not None
    standardized = _prepare_embeddings(
        test.scenario_embeddings,
        calibrator.embedding_mean,
        calibrator.embedding_scale,
        calibrator.distance,
    )
    distances = _squared_distances(
        standardized,
        calibrator.calibration_embeddings,
        np.einsum(
            "ij,ij->i",
            calibrator.calibration_embeddings,
            calibrator.calibration_embeddings,
        ),
    )
    expected = box_kernel_weights(distances, 30).sum(axis=1)
    n_eff = calibrator.diagnostics["n_eff"]
    np.testing.assert_array_equal(n_eff, expected)
    assert np.all(n_eff >= 30)
    assert np.any(n_eff > 30)  # ties at the k-th distance count


def test_box_k_larger_than_a_stratum_uses_the_whole_stratum() -> None:
    calibration, calibration_truth = _sets(150, seed=5)
    test, _ = _sets(40, seed=6)
    strata = np.asarray(calibration.scenario_columns["n_outages"])
    calibrator = _fit(
        calibration,
        calibration_truth,
        strat="n_outages",
        bandwidth="knn",
        kernel_shape="box",
        k_nn=10_000,
    )

    calibrator.predict_intervals(test)

    sizes = {value: int((strata == value).sum()) for value in np.unique(strata)}
    test_strata = np.asarray(test.scenario_columns["n_outages"])
    np.testing.assert_array_equal(
        calibrator.diagnostics["n_eff"],
        np.array([sizes[value] for value in test_strata], dtype=np.float32),
    )


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"kernel_shape": "box"}, "requires bandwidth 'knn'"),
        ({"kernel_shape": "box", "bandwidth": "n_eff"}, "requires bandwidth 'knn'"),
        ({"kernel_shape": "triangle", "bandwidth": "knn"}, "Unsupported kernel_shape"),
        (
            {"kernel_shape": "box", "bandwidth": "knn", "k_nn": 3},
            r"k_nn \(3\) is below n_eff_min",
        ),
    ],
)
def test_invalid_kernel_shapes_are_refused(options, message) -> None:
    calibration, calibration_truth = _sets(60, seed=7)
    with pytest.raises(ValueError, match=message):
        _fit(calibration, calibration_truth, **options)


def test_gaussian_remains_the_default_shape() -> None:
    calibration, calibration_truth = _sets(60, seed=8)
    assert _fit(calibration, calibration_truth).kernel_shape == "gaussian"


def test_box_survives_the_artifact_roundtrip(tmp_path) -> None:
    calibration, calibration_truth = _sets(300, seed=9)
    test, _ = _sets(50, seed=10)
    calibrator = _fit(
        calibration,
        calibration_truth,
        strat="n_outages",
        bandwidth="knn",
        kernel_shape="box",
        k_nn=40,
    )
    expected = calibrator.predict_intervals(test)["Vm"]
    path = tmp_path / "box.trustlayer"

    save_interval_artifacts({"volt": calibrator}, str(path))
    loaded = load_interval_artifacts(str(path))["volt"]

    assert isinstance(loaded, KernelIntervalCalibrator)
    assert loaded.kernel_shape == "box"
    assert loaded.k_nn == 40
    actual = loaded.predict_intervals(test)["Vm"]
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_array_equal(actual[1], expected[1])


def test_artifacts_without_a_kernel_shape_load_as_gaussian() -> None:
    calibration, calibration_truth = _sets(200, seed=11)
    test, _ = _sets(30, seed=12)
    calibrator = _fit(calibration, calibration_truth, bandwidth="knn", k_nn=25)
    metadata = calibrator.to_dict()
    del metadata["kernel_shape"]

    loaded = KernelIntervalCalibrator.from_dict(metadata, calibrator.array_payload())

    assert loaded.kernel_shape == "gaussian"
    np.testing.assert_array_equal(
        loaded.predict_intervals(test)["Vm"][1],
        calibrator.predict_intervals(test)["Vm"][1],
    )


def test_artifacts_with_an_unknown_kernel_shape_are_refused() -> None:
    calibration, calibration_truth = _sets(60, seed=13)
    calibrator = _fit(calibration, calibration_truth)
    metadata = calibrator.to_dict()
    metadata["kernel_shape"] = "triangle"
    with pytest.raises(ValueError, match="Unsupported kernel_shape in the artifact"):
        KernelIntervalCalibrator.from_dict(metadata, calibrator.array_payload())
