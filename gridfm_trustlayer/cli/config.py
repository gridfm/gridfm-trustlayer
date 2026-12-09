"""Configuration helpers for the trustlayer CLI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

from gridfm_trustlayer.conformal.calibrator import validate_sparse_strata
from gridfm_trustlayer.conformal.kernel import (
    DEFAULT_BANDWIDTH,
    DEFAULT_KERNEL_SHAPE,
    KERNEL_SHAPE_BOX,
    SUPPORTED_BANDWIDTHS,
    SUPPORTED_DISTANCES,
    SUPPORTED_KERNEL_SHAPES,
)
from gridfm_trustlayer.conformal.tuning import TuningOptions
from gridfm_trustlayer.io.embeddings import validate_pooling

# `n_eff_target: auto` (with `bandwidth: n_eff`) and `k_nn: auto` (with
# `bandwidth: knn`) select the bandwidth parameter by cross-validation on the
# calibration data (see gridfm_trustlayer.conformal.tuning); options live under
# `tuning:`.
N_EFF_TARGET_AUTO = "auto"
K_NN_AUTO = "auto"

_ALLOWED_TOP_LEVEL_KEYS = {
    "version",
    "task_name",
    "alpha",
    "cp_type",
    "strat",
    "system_load_n_bins",
    "pred_n_bins",
    "sparse_strata",
    "k_nn",
    "n_eff_min",
    "bandwidth",
    "n_eff_target",
    "distance",
    "kernel_shape",
    "embedding_pooling",
    "variables",
    "tuning",
    "screen_bounds",
    "save_figures",
    "n_jobs",
    "inputs",
    "outputs",
    "commands",
}

_ALLOWED_COMMAND_NAMES = {"compute", "calibrate", "screen", "apply"}

_ALLOWED_COMMAND_OVERRIDE_KEYS = {
    "task_name",
    "alpha",
    "cp_type",
    "strat",
    "system_load_n_bins",
    "pred_n_bins",
    "sparse_strata",
    "k_nn",
    "n_eff_min",
    "bandwidth",
    "n_eff_target",
    "distance",
    "kernel_shape",
    "embedding_pooling",
    "variables",
    "output",
    "artifact",
    "screen_bounds",
    "save_figures",
    "n_jobs",
    "outputs",
}

# Keys of one dataset block, `inputs.calibration` or `inputs.test`.
_DATASET_KEYS = {
    "predictions",
    "generator_predictions",
    "pf_node",
    "pf_edge",
    "embeddings",
}

# `compute` fits the layer on the calibration data; `calibrate` and `screen`
# apply and evaluate it on the test data. The two are always distinct datasets.
# `apply` writes bounds for new scenarios, which need no known solution.
_COMMAND_DATASET = {
    "compute": "calibration",
    "calibrate": "test",
    "screen": "test",
    "apply": "apply",
}

_OUTPUT_KEYS = {
    "output",
    "artifact",
    "calibrated_predictions",
    "calibrated_predictions_volt",
    "calibrated_predictions_line",
    "applied_predictions",
    "applied_predictions_volt",
    "applied_predictions_line",
    "coverage_dir",
    "screen_dir",
    "status_dir",
}


def load_cli_config(config_path: str | None) -> dict[str, Any]:
    """Load the required trustlayer YAML config file."""

    if config_path is None:
        raise ValueError("Missing required option 'config'. Provide it via --config.")
    path = Path(config_path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError("trust_config.yaml must decode to a mapping at the top level.")
    validate_config_schema(data)
    return data


def validate_config_schema(config: dict[str, Any]) -> None:
    """Validate trustlayer YAML structure before command-level resolution."""

    unknown_top_level = sorted(set(config).difference(_ALLOWED_TOP_LEVEL_KEYS))
    if unknown_top_level:
        raise ValueError(
            f"Unsupported top-level trustlayer config keys: {unknown_top_level}."
        )

    _validate_inputs(config.get("inputs"))
    _validate_mapping_keys(config, key="outputs", allowed_keys=_OUTPUT_KEYS)

    commands = config.get("commands")
    if commands is None:
        return
    if not isinstance(commands, dict):
        raise ValueError("commands must be a mapping when provided.")

    unknown_commands = sorted(set(commands).difference(_ALLOWED_COMMAND_NAMES))
    if unknown_commands:
        raise ValueError(
            f"Unsupported commands.* sections in trustlayer config: {unknown_commands}."
        )

    for command_name, overrides in commands.items():
        if overrides is None:
            continue
        if not isinstance(overrides, dict):
            raise ValueError(
                f"commands.{command_name} must be a mapping when provided."
            )
        unknown_override_keys = sorted(
            set(overrides).difference(_ALLOWED_COMMAND_OVERRIDE_KEYS)
        )
        if unknown_override_keys:
            raise ValueError(
                f"Unsupported keys under commands.{command_name}: "
                f"{unknown_override_keys}."
            )
        _validate_mapping_keys(
            overrides,
            key="outputs",
            allowed_keys=_OUTPUT_KEYS,
            context=f"commands.{command_name}",
        )


def _validate_inputs(inputs: Any) -> None:
    """Check that `inputs` holds separate calibration and test datasets."""

    if inputs is None:
        return
    if not isinstance(inputs, dict):
        raise ValueError("inputs must be a mapping when provided.")
    flat_keys = sorted(set(inputs).intersection(_DATASET_KEYS))
    if flat_keys:
        raise ValueError(
            f"inputs.{flat_keys[0]} is no longer supported: the calibration and test "
            "data must be separate datasets. Put the data the layer is fitted on under "
            "inputs.calibration and the data it is applied to under inputs.test, each "
            "with its own predictions, pf_node, pf_edge (and embeddings for "
            "cp_type: kernel). See CHANGELOG.md for the 0.1.0 migration.",
        )
    unknown = sorted(
        set(inputs).difference({"calibration", "test", "apply", "artifact"})
    )
    if unknown:
        raise ValueError(
            f"Unsupported keys under inputs: {unknown}. Expected 'calibration', "
            "'test', and optionally 'apply' and 'artifact'.",
        )
    for block in ("calibration", "test", "apply"):
        _validate_mapping_keys(
            inputs, key=block, allowed_keys=_DATASET_KEYS, context="inputs"
        )
    calibration_predictions = (inputs.get("calibration") or {}).get("predictions")
    test_predictions = (inputs.get("test") or {}).get("predictions")
    if (
        calibration_predictions is not None
        and test_predictions is not None
        and _same_path(calibration_predictions, test_predictions)
    ):
        raise ValueError(
            "inputs.calibration.predictions and inputs.test.predictions point to the "
            "same file. Coverage must be evaluated on data the layer was not fitted "
            "on: use a separately generated test set.",
        )


def _same_path(first: Any, second: Any) -> bool:
    return (
        Path(str(first)).expanduser().resolve()
        == Path(str(second)).expanduser().resolve()
    )


# Internal keys of a resolved command config: the calibration predictions path,
# and the `inputs` block the command reads (for error messages).
CALIBRATION_PREDICTIONS_KEY = "_calibration_predictions"
DATASET_KEY = "_dataset"


def resolve_command_config(
    config: dict[str, Any],
    command_name: str,
) -> dict[str, Any]:
    """Resolve shared and command-specific config values for a CLI verb."""

    resolved: dict[str, Any] = {}
    for key in (
        "version",
        "task_name",
        "alpha",
        "cp_type",
        "strat",
        "system_load_n_bins",
        "pred_n_bins",
        "sparse_strata",
        "k_nn",
        "n_eff_min",
        "bandwidth",
        "n_eff_target",
        "distance",
        "kernel_shape",
        "embedding_pooling",
        "variables",
        "tuning",
        "screen_bounds",
        "save_figures",
        "n_jobs",
    ):
        if key in config:
            resolved[key] = config[key]

    inputs = config.get("inputs") or {}
    _merge_mapping(
        resolved,
        inputs.get(_COMMAND_DATASET[command_name]),
        allowed_keys=_DATASET_KEYS,
    )
    # Every command names the default artifact after the calibration predictions,
    # as `compute` does when it writes it (see `common._artifact_path`).
    calibration = inputs.get("calibration")
    if isinstance(calibration, dict) and calibration.get("predictions") is not None:
        resolved[CALIBRATION_PREDICTIONS_KEY] = calibration["predictions"]
    resolved[DATASET_KEY] = _COMMAND_DATASET[command_name]
    _merge_mapping(resolved, inputs, allowed_keys={"artifact"})
    _merge_mapping(resolved, config.get("outputs"), allowed_keys=_OUTPUT_KEYS)

    command_overrides = {}
    commands = config.get("commands")
    if isinstance(commands, dict):
        command_overrides = commands.get(command_name, {})
    if command_overrides is None:
        command_overrides = {}
    if not isinstance(command_overrides, dict):
        raise ValueError(f"commands.{command_name} must be a mapping when provided.")

    for key in (
        "task_name",
        "alpha",
        "cp_type",
        "strat",
        "system_load_n_bins",
        "pred_n_bins",
        "sparse_strata",
        "k_nn",
        "n_eff_min",
        "bandwidth",
        "n_eff_target",
        "distance",
        "kernel_shape",
        "embedding_pooling",
        "variables",
        "output",
        "artifact",
        "screen_bounds",
        "save_figures",
        "n_jobs",
    ):
        if key in command_overrides:
            resolved[key] = command_overrides[key]
    _merge_mapping(
        resolved, command_overrides.get("outputs"), allowed_keys=_OUTPUT_KEYS
    )
    return resolved


def validate_command_config(command_name: str, config: dict[str, Any]) -> None:
    """Validate resolved command-level config values with clear messages."""

    if config.get("version") not in (None, 1):
        raise ValueError(
            f"Unsupported config version {config['version']!r}; this release reads "
            "version 1."
        )
    validate_alpha(config.get("alpha"))

    cp_type = validate_cp_type(config.get("cp_type"))
    strat = validate_strat(config.get("strat"))
    if config.get("sparse_strata") is not None:
        validate_sparse_strata(str(config.get("sparse_strata")))
    k_nn = validate_k_nn(config.get("k_nn"))
    validate_n_eff_min(config.get("n_eff_min"))
    validate_distance(config.get("distance"))
    bandwidth = validate_bandwidth(config.get("bandwidth"))
    kernel_shape = validate_kernel_shape(config.get("kernel_shape"))
    n_eff_target = validate_n_eff_target(config.get("n_eff_target"))
    n_eff_min = config.get("n_eff_min")
    if kernel_shape == KERNEL_SHAPE_BOX and bandwidth != "knn":
        raise ValueError(
            "kernel_shape: box requires bandwidth: knn: the effective sample size of "
            "a box is its number of neighbours, so set k_nn instead of n_eff_target.",
        )
    if (
        kernel_shape == KERNEL_SHAPE_BOX
        and isinstance(k_nn, int)
        and n_eff_min is not None
        and k_nn < float(n_eff_min)
    ):
        raise ValueError(
            f"k_nn ({k_nn}) is below n_eff_min ({n_eff_min}): with kernel_shape: box "
            "the effective sample size is k_nn, so every scenario would fall back to "
            "the stratum quantile.",
        )
    if n_eff_target == N_EFF_TARGET_AUTO and k_nn == K_NN_AUTO:
        raise ValueError(
            "n_eff_target: auto and k_nn: auto cannot both be set: the first tunes "
            "bandwidth: n_eff, the second bandwidth: knn.",
        )
    if n_eff_target == N_EFF_TARGET_AUTO or k_nn == K_NN_AUTO:
        rule, key = ("n_eff", "n_eff_target") if k_nn != K_NN_AUTO else ("knn", "k_nn")
        if cp_type != "kernel" or bandwidth != rule:
            raise ValueError(
                f"{key}: auto tunes the kernel bandwidth, so it requires "
                f"cp_type: kernel and bandwidth: {rule}.",
            )
        options = TuningOptions.from_config(config.get("tuning"))
        options.check_bandwidth(bandwidth)
        smallest = options.smallest_parameter(bandwidth)
        # A Gaussian kernel set by k_nn weighs more than k_nn scenarios; a box
        # weighs exactly k_nn, and an n_eff target its value.
        too_small = rule == "n_eff" or KERNEL_SHAPE_BOX in (
            options.kernel_shapes or (kernel_shape,)
        )
        if too_small and n_eff_min is not None and smallest < float(n_eff_min):
            where = {
                ("n_eff", "grid"): "grid",
                ("n_eff", "random"): "n_eff_range",
                ("knn", "grid"): "k_grid",
                ("knn", "random"): "k_range",
            }[(rule, options.search)]
            raise ValueError(
                f"tuning.{where} contains values below n_eff_min ({n_eff_min}); those "
                "candidates would fall back to the stratum quantile everywhere.",
            )
    elif config.get("tuning") is not None and command_name == "compute":
        # Only compute tunes; the other commands ignore the block, so that
        # `commands.compute.n_eff_target: auto` works next to a top-level tuning.
        raise ValueError(
            "The tuning block only applies with n_eff_target: auto (cp_type: kernel, "
            "bandwidth: n_eff) or k_nn: auto (cp_type: kernel, bandwidth: knn). Set "
            "one of them to auto to tune, or remove tuning.",
        )
    elif (
        bandwidth == "n_eff"
        and isinstance(n_eff_target, float)
        and n_eff_min is not None
        and n_eff_target < float(n_eff_min)
    ):
        raise ValueError(
            f"n_eff_target ({n_eff_target}) is below n_eff_min ({n_eff_min}), "
            "so every scenario would immediately fall back to the stratum quantile.",
        )
    if "embedding_pooling" in config:
        validate_pooling(config.get("embedding_pooling"))

    if cp_type == "kernel":
        if strat == "pred_bins":
            raise ValueError(
                "cp_type 'kernel' does not support strat 'pred_bins': prediction bins are "
                "element-wise while kernel localization is scenario-wise.",
            )
        if command_name == "compute" and config.get("embeddings") is None:
            raise ValueError(
                "cp_type 'kernel' requires inputs.calibration.embeddings pointing at a "
                "scenario embeddings parquet.",
            )

    if "system_load_n_bins" in config:
        validate_system_load_n_bins(config.get("system_load_n_bins"))
    if "pred_n_bins" in config:
        validate_pred_n_bins(config.get("pred_n_bins"))
    if "variables" in config:
        normalize_variables(config.get("variables"))

    if strat == "system_load_bin" and config.get("system_load_n_bins") is None:
        raise ValueError(
            "system_load_n_bins is required when strat is 'system_load_bin'."
        )
    if strat == "pred_bins" and config.get("pred_n_bins") is None:
        raise ValueError("pred_n_bins is required when strat is 'pred_bins'.")

    if "screen_bounds" in config and config.get("screen_bounds") is not None:
        screen_bounds = config["screen_bounds"]
        if not isinstance(screen_bounds, dict):
            raise ValueError("screen_bounds must be a mapping when provided.")

    if "save_figures" in config and config.get("save_figures") is not None:
        _validate_boolean_option(config.get("save_figures"), option_name="save_figures")
    n_jobs = config.get("n_jobs")
    if n_jobs is not None and (isinstance(n_jobs, bool) or not isinstance(n_jobs, int)):
        raise ValueError(
            "n_jobs must be an integer: the number of processes (-1 for all CPUs, "
            "1 to run serially)."
        )


def coalesce_option(
    cli_value: Any,
    config: dict[str, Any],
    key: str,
    *,
    required: bool = False,
) -> Any:
    """Return the CLI value when present, otherwise fall back to config."""

    if cli_value is not None:
        return cli_value
    if key in config:
        return config[key]
    if required:
        flag = "--" + key.replace("_", "-")
        if key in _DATASET_KEYS:
            where = f"inputs.{config.get(DATASET_KEY, '<dataset>')}.{key}"
        elif key in _OUTPUT_KEYS:
            where = f"outputs.{key}"
        else:
            where = key
        raise ValueError(f"Missing {where} in the config (or {flag}).")
    return None


def normalize_variables(raw_value: Any) -> tuple[str, ...]:
    """Normalize a variable selection from CLI or YAML config."""

    if raw_value is None:
        raw_values = ["Vm", "Va"]
    elif isinstance(raw_value, str):
        raw_values = [part.strip() for part in raw_value.split(",") if part.strip()]
    elif isinstance(raw_value, (list, tuple)):
        # `--variables Vm line_loading` and `--variables Vm,line_loading` alike.
        raw_values = [
            piece.strip()
            for part in raw_value
            for piece in str(part).split(",")
            if piece.strip()
        ]
    else:
        raise ValueError("variables must be a string or a list of strings.")

    aliases = {
        "vm": "Vm",
        "va": "Va",
        "line_loading": "line_loading",
        "line-loading": "line_loading",
        "lineloading": "line_loading",
    }
    values: list[str] = []
    for value in raw_values:
        normalized = aliases.get(value.strip().lower())
        if normalized is None:
            raise ValueError(
                "Unsupported variable selection "
                f"{value!r}. Supported values are Vm, Va, and line_loading.",
            )
        values.append(normalized)

    deduplicated = tuple(dict.fromkeys(values))
    if not deduplicated:
        raise ValueError("variables must not be empty.")
    return deduplicated


SUPPORTED_CP_TYPES = ("element", "kernel")


def validate_cp_type(cp_type: str | None) -> str:
    """Validate the currently supported CP type selection."""

    normalized = "element" if cp_type is None else str(cp_type).strip().lower()
    if normalized not in SUPPORTED_CP_TYPES:
        supported = ", ".join(repr(name) for name in SUPPORTED_CP_TYPES)
        raise ValueError(
            f"Unsupported cp_type: {cp_type!r}. The current implementation supports {supported}.",
        )
    return normalized


def validate_alpha(value: Any) -> float | None:
    """`alpha`: the miscoverage level, a number strictly between 0 and 1."""

    if value is None:
        return None
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"alpha must be a number; got {value!r}.") from exc
    if not 0.0 < normalized < 1.0:
        raise ValueError(f"alpha must be between 0 and 1, e.g. 0.1; got {value!r}.")
    return normalized


def validate_k_nn(value: Any) -> int | str | None:
    """Validate `k_nn`: an integer >= 1, `"auto"` (tuned by cross-validation), or None."""

    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() == K_NN_AUTO:
        return K_NN_AUTO
    try:
        normalized = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("k_nn must be an integer or 'auto' when provided.") from exc
    if normalized < 1:
        raise ValueError(f"k_nn must be >= 1; got {value!r}.")
    return normalized


def validate_kernel_shape(value: str | None) -> str:
    """Validate the kernel shape; unset means the default, `gaussian`."""

    normalized = DEFAULT_KERNEL_SHAPE if value is None else str(value).strip().lower()
    if normalized not in SUPPORTED_KERNEL_SHAPES:
        supported = ", ".join(repr(name) for name in SUPPORTED_KERNEL_SHAPES)
        raise ValueError(
            f"Unsupported kernel_shape: {value!r}. Supported values: {supported}.",
        )
    return normalized


def validate_distance(value: str | None) -> str:
    """Validate the kernel distance metric used over scenario representations."""

    normalized = "euclidean" if value is None else str(value).strip().lower()
    if normalized not in SUPPORTED_DISTANCES:
        supported = ", ".join(repr(name) for name in SUPPORTED_DISTANCES)
        raise ValueError(
            f"Unsupported distance: {value!r}. Supported values: {supported}.",
        )
    return normalized


def validate_bandwidth(value: str | None) -> str:
    """Validate the kernel bandwidth-selection mode; unset means the default, `n_eff`."""

    normalized = DEFAULT_BANDWIDTH if value is None else str(value).strip().lower()
    if normalized not in SUPPORTED_BANDWIDTHS:
        supported = ", ".join(repr(name) for name in SUPPORTED_BANDWIDTHS)
        raise ValueError(
            f"Unsupported bandwidth: {value!r}. Supported values: {supported}.",
        )
    return normalized


def validate_n_eff_target(value: Any) -> float | str | None:
    """Validate `n_eff_target`: a number >= 1, `"auto"` (tuned by cross-validation), or None."""

    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() == N_EFF_TARGET_AUTO:
        return N_EFF_TARGET_AUTO
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "n_eff_target must be a number or 'auto' when provided."
        ) from exc
    if normalized < 1.0:
        raise ValueError(f"n_eff_target must be >= 1; got {value!r}.")
    return normalized


def validate_n_eff_min(value: Any) -> float | None:
    """Validate the minimum effective sample size before KCP falls back to SCP."""

    if value is None:
        return None
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("n_eff_min must be numeric when provided.") from exc
    if normalized < 1.0:
        raise ValueError(f"n_eff_min must be >= 1; got {value!r}.")
    return normalized


def validate_strat(strat: str | None) -> str | None:
    """Validate the supported residual stratification modes."""

    if strat is None:
        return None
    normalized = str(strat).strip().lower()
    if normalized not in {"n_outages", "outage_type", "system_load_bin", "pred_bins"}:
        raise ValueError(
            f"Unsupported strat: {strat!r}. The current implementation supports only 'n_outages', 'outage_type', 'system_load_bin', and 'pred_bins'."
        )
    return normalized


def validate_system_load_n_bins(value: Any) -> int | None:
    """Validate the requested percentile-bin count for system_load_bin."""

    return _validate_bin_count(value, option_name="system_load_n_bins")


def validate_pred_n_bins(value: Any) -> int | None:
    """Validate the requested percentile-bin count for pred_bins."""

    return _validate_bin_count(value, option_name="pred_n_bins")


def _validate_bin_count(value: Any, *, option_name: str) -> int | None:
    """Validate a requested percentile-bin count option."""

    if value is None:
        return None
    try:
        normalized = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{option_name} must be an integer when provided; got {value!r}."
        ) from exc
    if normalized < 2:
        raise ValueError(
            f"{option_name} must be at least 2 when provided; got {normalized!r}."
        )
    return normalized


def _merge_mapping(
    target: dict[str, Any],
    value: Any,
    *,
    allowed_keys: set[str],
) -> None:
    if value is None:
        return
    if not isinstance(value, dict):
        raise ValueError("Expected a mapping in trust_config.yaml.")
    for key, item in value.items():
        if key in allowed_keys:
            target[key] = item


def _validate_mapping_keys(
    container: dict[str, Any],
    *,
    key: str,
    allowed_keys: set[str],
    context: str = "top-level",
) -> None:
    mapping = container.get(key)
    if mapping is None:
        return
    if not isinstance(mapping, dict):
        raise ValueError(f"{context}.{key} must be a mapping when provided.")
    unknown_keys = sorted(set(mapping).difference(allowed_keys))
    if unknown_keys:
        raise ValueError(f"Unsupported keys under {context}.{key}: {unknown_keys}.")


def _validate_boolean_option(value: Any, *, option_name: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError(f"{option_name} must be a boolean when provided.")
