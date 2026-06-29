"""LLaMA-Factory training wrapper."""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


REQUIRED_CONFIG_FIELDS = {"model_name_or_path", "template", "cutoff_len", "output_dir", "dataset"}


class TrainValidationError(ValueError):
    """Raised when generated LLaMA-Factory inputs are invalid."""


def run_train(dataset_dir: Path, dry_run: bool = False) -> dict[str, object]:
    dataset_dir = dataset_dir.resolve()
    config_path = _find_config(dataset_dir)
    config = _read_simple_yaml(config_path)
    dataset_info = _load_json(dataset_dir / "dataset_info.json")
    dataset_name = _validate_config(config)
    _validate_dataset_info(dataset_dir, dataset_info, dataset_name)

    command = ["llamafactory-cli", "train", str(config_path)]
    executable = shutil.which(command[0])
    if executable is None and not dry_run:
        raise FileNotFoundError(
            "llamafactory-cli was not found on PATH. Install LLaMA-Factory and ensure "
            "`llamafactory-cli` is available before running `traceotter train`."
        )

    run_dir = _write_run_metadata(dataset_dir, config_path, config, command, dry_run, executable)
    if not dry_run:
        try:
            subprocess.run(command, check=True)
        except subprocess.CalledProcessError as exc:
            raise TrainValidationError(
                f"llamafactory-cli training failed (exit {exc.returncode}): {' '.join(command)}"
            ) from exc

    return {
        "ok": True,
        "dryRun": dry_run,
        "command": " ".join(command),
        "runDir": str(run_dir),
        "llamafactoryCli": executable,
    }


def _find_config(dataset_dir: Path) -> Path:
    configured = dataset_dir / "llamafactory_sft.yaml"
    if configured.exists():
        return configured
    matches = sorted(dataset_dir.glob("*.yaml"))
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise TrainValidationError(f"No YAML training config found in {dataset_dir}")
    raise TrainValidationError(f"Multiple YAML training configs found in {dataset_dir}; expected llamafactory_sft.yaml")


def _load_json(path: Path) -> object:
    if not path.exists():
        raise TrainValidationError(f"Missing required file: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise TrainValidationError(f"Invalid JSON in {path}: {exc.msg}") from exc


def _read_simple_yaml(path: Path) -> dict[str, object]:
    if not path.exists():
        raise TrainValidationError(f"Missing required file: {path}")
    config: dict[str, object] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if ":" not in stripped:
            raise TrainValidationError(f"Invalid YAML line {line_number} in {path}: expected `key: value`")
        key, value = stripped.split(":", 1)
        config[key.strip()] = _parse_scalar(value.strip())
    return config


def _parse_scalar(value: str) -> object:
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    try:
        return int(value)
    except ValueError:
        return value


def _validate_config(config: dict[str, object]) -> str:
    missing = sorted(field for field in REQUIRED_CONFIG_FIELDS if field not in config or config[field] == "")
    if missing:
        raise TrainValidationError(f"Training config is missing required fields: {', '.join(missing)}")
    dataset_name = config["dataset"]
    if not isinstance(dataset_name, str):
        raise TrainValidationError("Training config field `dataset` must be a string")
    if not isinstance(config["cutoff_len"], int) or config["cutoff_len"] <= 0:
        raise TrainValidationError("Training config field `cutoff_len` must be a positive integer")
    return dataset_name


def _validate_dataset_info(dataset_dir: Path, dataset_info: object, dataset_name: str) -> None:
    if not isinstance(dataset_info, dict):
        raise TrainValidationError("dataset_info.json must contain a JSON object")
    if dataset_name not in dataset_info:
        raise TrainValidationError(f"dataset_info.json does not define dataset `{dataset_name}`")
    dataset_entry = dataset_info[dataset_name]
    if not isinstance(dataset_entry, dict):
        raise TrainValidationError(f"dataset_info.json entry `{dataset_name}` must be an object")
    file_name = dataset_entry.get("file_name")
    if not isinstance(file_name, str) or not file_name:
        raise TrainValidationError(f"dataset_info.json entry `{dataset_name}` must include `file_name`")
    data_path = dataset_dir / file_name
    data = _load_json(data_path)
    if not isinstance(data, list) or not data:
        raise TrainValidationError(f"Dataset file {data_path} must contain a non-empty JSON array")
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise TrainValidationError(f"Dataset file {data_path} item {index} must be an object")
        for field in ("instruction", "input", "output"):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise TrainValidationError(f"Dataset file {data_path} item {index} is missing non-empty `{field}`")


def _write_run_metadata(
    dataset_dir: Path,
    config_path: Path,
    config: dict[str, object],
    command: list[str],
    dry_run: bool,
    executable: str | None,
) -> Path:
    base = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    suffix = 0
    while True:
        name = f"{base}Z" if suffix == 0 else f"{base}-{suffix}Z"
        run_dir = Path(".traceotter") / "runs" / name
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            suffix += 1
    (run_dir / "train_command.txt").write_text(" ".join(command) + "\n", encoding="utf-8")
    (run_dir / "train_config.yaml").write_text(config_path.read_text(encoding="utf-8"), encoding="utf-8")
    metadata = {
        "datasetDir": str(dataset_dir),
        "configPath": str(config_path),
        "modelName": config["model_name_or_path"],
        "template": config["template"],
        "cutoffLen": config["cutoff_len"],
        "loraOutputPath": config["output_dir"],
        "gitCommit": _git_commit(),
        "dryRun": dry_run,
        "llamafactoryCli": executable,
        "command": command,
    }
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return run_dir


def _git_commit() -> str | None:
    completed = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()
