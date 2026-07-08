"""IBM Cloud Object Storage upload helpers for native CL1 HDF5 recordings."""

from __future__ import annotations

import argparse
import bisect
import csv
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Iterable
from urllib.parse import urlencode

from .hdf5_schema import (
    SCHEMA_VERSION,
    SYNTHETIC_PROVENANCE,
    cos_metadata,
    is_hdf5_path,
    recording_summary,
    sha256_file,
    validate_recording,
)

DEFAULT_ENDPOINT_URL = "https://s3.us-south.cloud-object-storage.appdomain.cloud"
DEFAULT_REGION = "us-south"
DEFAULT_BUCKET = "cl1-real-recordings"
DEFAULT_RECORDINGS_DIR = "/data/recordings"
DEFAULT_STATE_PATH = "/var/lib/cl-export/uploaded.json"

WATSONX_RECORDING_COLUMNS = [
    "recording_s3_uri",
    "manifest_s3_uri",
    "filename",
    "device_id",
    "machine_id",
    "cl_system_id",
    "cl_chip_id",
    "cl_cell_batch_id",
    "cl_project_id",
    "real_device_binding",
    "experiment_id",
    "provenance",
    "recording_mode",
    "protocol",
    "schema",
    "capture_timestamp",
    "size_bytes",
    "sha256",
    "spike_event_count",
    "stim_event_count",
    "stim_channel_count",
    "sample_frame_count",
    "has_raw_samples",
    "duration_seconds",
    "mean_sfr_hz_per_channel",
    "active_channel_count",
    "active_channel_threshold_hz",
    "data_quality_tier",
    "guideline_version",
    "health_gate",
    "wgp_baseline_s",
    "wgp_recovery_s",
    "wgp_recovery_sfr_ratio",
    "wgp_recovery_status",
    "wgp_expected_stim_events",
    "wgp_hdf5_stim_events",
    "wgp_live_observed_stim_events",
    "wgp_scan_stride",
    "wgp_mid_cycle_rest_s",
    "wgp_probes_per_rest",
    "wgp_cycle_recovery_s",
    "ultimate_assay_compatible",
    "ultimate_assay_source",
    "wgp_adaptive_channel_selection",
    "wgp_adaptive_selected_channels",
    "wgp_adaptive_candidate_count",
    "wgp_adaptive_max_channels",
    "wgp_adaptive_exploration_fraction",
    "wgp_adaptive_density_scale",
    "wgp_effective_cadence_json",
    "generator",
    "synthetic_template_source",
    "synthetic_template_source_schema",
    "synthetic_template_count",
    "synthetic_event_count",
    "template_provenance",
    "exported_at_utc",
]
WATSONX_STIM_EVENT_COLUMNS = [
    "recording_s3_uri",
    "filename",
    "device_id",
    "experiment_id",
    "provenance",
    "recording_mode",
    "protocol",
    "event_index",
    "stim_timestamp",
    "stim_channel",
    "amplitude_uA",
    "frequency_hz",
    "phase_us",
    "burst_n",
    "exported_at_utc",
]
WATSONX_SPIKE_CHANNEL_COLUMNS = [
    "recording_s3_uri",
    "filename",
    "device_id",
    "experiment_id",
    "provenance",
    "recording_mode",
    "protocol",
    "channel",
    "spike_count",
    "duration_s",
    "spike_rate_hz",
    "active_threshold_hz",
    "is_active",
    "exported_at_utc",
]
WATSONX_WGP_RESPONSE_COLUMNS = [
    "recording_s3_uri",
    "filename",
    "device_id",
    "experiment_id",
    "provenance",
    "recording_mode",
    "protocol",
    "stim_burst_index",
    "stim_timestamp",
    "stim_channel",
    "stim_pulse_count",
    "burst_duration_s",
    "readout_channel",
    "baseline_window_s",
    "response_window_s",
    "baseline_count",
    "response_count",
    "baseline_rate_hz",
    "response_rate_hz",
    "delta_rate_hz",
    "log2_fold_change",
    "effect_direction",
    "null_model",
    "p_value",
    "q_value",
    "significant_fdr_0_05",
    "high_quality_signal",
    "analysis_method",
    "exported_at_utc",
]
WATSONX_SIGNAL_INDEX_COLUMNS = [
    "recording_s3_uri",
    "filename",
    "device_id",
    "experiment_id",
    "provenance",
    "recording_mode",
    "protocol",
    "stim_channel",
    "readout_channel",
    "effect_direction",
    "observation_count",
    "significant_count",
    "high_quality_count",
    "reliability",
    "best_q_value",
    "best_p_value",
    "mean_delta_rate_hz",
    "median_delta_rate_hz",
    "max_abs_delta_rate_hz",
    "mean_log2_fold_change",
    "training_priority",
    "synthetic_template_eligible",
    "detector_role",
    "source_analysis_method",
    "exported_at_utc",
]
WATSONX_CANDIDATE_SIGNAL_COLUMNS = [
    "recording_s3_uri",
    "filename",
    "device_id",
    "experiment_id",
    "provenance",
    "recording_mode",
    "protocol",
    "stim_channel",
    "readout_channel",
    "effect_direction",
    "observation_count",
    "significant_count",
    "high_quality_count",
    "candidate_count",
    "candidate_reliability",
    "best_q_value",
    "best_p_value",
    "mean_delta_rate_hz",
    "median_delta_rate_hz",
    "max_abs_delta_rate_hz",
    "mean_abs_delta_rate_hz",
    "mean_log2_fold_change",
    "evidence_tier",
    "candidate_reason",
    "synthetic_template_eligible",
    "detector_role",
    "source_analysis_method",
    "exported_at_utc",
]
WATSONX_ASSAY_QUALITY_COLUMNS = [
    "recording_s3_uri",
    "filename",
    "device_id",
    "experiment_id",
    "provenance",
    "recording_mode",
    "protocol",
    "response_row_count",
    "stim_burst_count",
    "stim_channel_count",
    "readout_channel_count",
    "increase_response_count",
    "suppression_response_count",
    "significant_response_count",
    "high_quality_response_count",
    "strict_signal_count",
    "candidate_signal_count",
    "synthetic_template_signal_count",
    "best_q_value",
    "best_p_value",
    "max_abs_delta_rate_hz",
    "mean_abs_delta_rate_hz",
    "assay_training_value",
    "assay_quality_note",
    "source_analysis_method",
    "exported_at_utc",
]
WATSONX_ASSET_PREFIX = "watsonx/catalog_assets"


def _require_boto3():
    try:
        import boto3  # type: ignore
        from botocore.client import Config  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("IBM COS export requires boto3 and botocore") from exc
    return boto3, Config


def build_s3_client():
    """Build the IBM COS S3 client from environment variables only."""
    boto3, Config = _require_boto3()
    return boto3.client(
        "s3",
        endpoint_url=os.environ.get("COS_ENDPOINT_URL", DEFAULT_ENDPOINT_URL),
        aws_access_key_id=os.environ["COS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["COS_SECRET_ACCESS_KEY"],
        config=Config(signature_version="s3v4"),
        region_name=os.environ.get("COS_REGION", DEFAULT_REGION),
    )


def load_state(path: str | Path = DEFAULT_STATE_PATH) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {"uploaded": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def save_state(state: dict[str, Any], path: str | Path = DEFAULT_STATE_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def completed_hdf5_files(
    recordings_dir: str | Path,
    *,
    min_age_s: float = 60.0,
    not_before_epoch: float | None = None,
) -> list[Path]:
    now = time.time()
    out: list[Path] = []
    root = Path(recordings_dir)
    if not root.exists():
        return []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or not is_hdf5_path(path):
            continue
        if not_before_epoch is not None and path.stat().st_mtime < float(not_before_epoch):
            continue
        done = path.with_suffix(path.suffix + ".done")
        old_enough = (now - path.stat().st_mtime) >= float(min_age_s)
        if done.exists() or old_enough:
            out.append(path)
    return out


def object_key(path: str | Path, metadata: dict[str, str], *, template: str | None = None) -> str:
    """Return COS object key.

    Real recordings keep the device handoff contract under `real/`. Synthetic
    recordings default to `synthetic/` so provenance is visible in both metadata
    and the bucket browser.
    """
    path = Path(path)
    template = template or os.environ.get("COS_OBJECT_KEY_TEMPLATE")
    if not template:
        synthetic = metadata.get("provenance") == SYNTHETIC_PROVENANCE or metadata.get("synthetic") == "True"
        # Real recordings are partitioned by device so multiple CL1 devices sharing
        # the bucket never collide and each device's data is browseable on its own.
        template = "synthetic/{experiment_id}/{filename}" if synthetic else "real/{device_id}/{experiment_id}/{filename}"
    safe = {
        "filename": path.name,
        "device_id": metadata.get("device_id", "unknown"),
        "experiment_id": metadata.get("experiment_id", "unknown") or "unknown",
        "machine_id": metadata.get("machine_id", "unknown") or "unknown",
        "provenance": metadata.get("provenance", "unknown"),
    }
    return template.format(**safe).replace("//", "/")


def manifest_object_key(recording_key: str) -> str:
    return f"manifests/{recording_key}.metadata.json".replace("//", "/")


def watsonx_recording_object_key(recording_key: str) -> str:
    return f"watsonx/recording_manifests/{recording_key}.csv".replace("//", "/")


def watsonx_stim_events_object_key(recording_key: str) -> str:
    return f"watsonx/stim_events/{recording_key}.csv".replace("//", "/")


def watsonx_spike_channel_object_key(recording_key: str) -> str:
    return f"watsonx/spike_channel_summary/{recording_key}.csv".replace("//", "/")


def watsonx_wgp_response_object_key(recording_key: str) -> str:
    return f"watsonx/wgp_response_features/{recording_key}.csv".replace("//", "/")


def watsonx_signal_index_object_key(recording_key: str) -> str:
    return f"watsonx/high_quality_signal_index/{recording_key}.csv".replace("//", "/")


def watsonx_candidate_signal_object_key(recording_key: str) -> str:
    return f"watsonx/candidate_signal_index/{recording_key}.csv".replace("//", "/")


def watsonx_assay_quality_object_key(recording_key: str) -> str:
    return f"watsonx/assay_quality_summary/{recording_key}.csv".replace("//", "/")


def _flat_recording_name(recording_key: str) -> str:
    return recording_key.strip("/").replace("/", "__") + ".csv"


def watsonx_table_recording_object_key(recording_key: str) -> str:
    return f"watsonx/tables/recording_manifests/{_flat_recording_name(recording_key)}"


def watsonx_table_stim_events_object_key(recording_key: str) -> str:
    return f"watsonx/tables/stim_events/{_flat_recording_name(recording_key)}"


def watsonx_table_spike_channel_object_key(recording_key: str) -> str:
    return f"watsonx/tables/spike_channel_summary/{_flat_recording_name(recording_key)}"


def watsonx_table_wgp_response_object_key(recording_key: str) -> str:
    return f"watsonx/tables/wgp_response_features/{_flat_recording_name(recording_key)}"


def watsonx_table_signal_index_object_key(recording_key: str) -> str:
    return f"watsonx/tables/high_quality_signal_index/{_flat_recording_name(recording_key)}"


def watsonx_table_candidate_signal_object_key(recording_key: str) -> str:
    return f"watsonx/tables/candidate_signal_index/{_flat_recording_name(recording_key)}"


def watsonx_table_assay_quality_object_key(recording_key: str) -> str:
    return f"watsonx/tables/assay_quality_summary/{_flat_recording_name(recording_key)}"


def manifest_record(path: str | Path, *, bucket: str, key: str, metadata: dict[str, str]) -> dict[str, Any]:
    path = Path(path)
    summary = recording_summary(path)
    return {
        "manifest_schema": "cl1_cos_manifest_v1",
        "source_schema": metadata.get("schema", SCHEMA_VERSION),
        "bucket": bucket,
        "key": key,
        "s3_uri": f"s3://{bucket}/{key}",
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "filename": path.name,
        **summary,
        **metadata,
    }


def _tag_value(value: Any, *, max_len: int = 256) -> str:
    text = str(value or "").strip()
    return text[:max_len]


def object_tags(metadata: dict[str, str], *, object_kind: str = "recording") -> dict[str, str]:
    """Small S3 object tag set for IBM UI browsing.

    The full provenance record stays in S3 user metadata and the sidecar
    manifest. Tags are intentionally capped to a compact, non-secret summary
    because S3-compatible object tags are limited to 10 key/value pairs.
    """
    tags = {
        "object_kind": object_kind,
        "provenance": metadata.get("provenance", ""),
        "experiment_id": metadata.get("experiment_id", ""),
        "recording_mode": metadata.get("recording_mode", ""),
        "protocol": metadata.get("protocol", ""),
        "schema": metadata.get("schema", ""),
        "device_id": metadata.get("device_id", ""),
        "stim_events": metadata.get("stim_event_count", ""),
        "stim_channels": metadata.get("stim_channel_count", ""),
    }
    return {k: _tag_value(v) for k, v in tags.items() if _tag_value(v)}


def _tagging_payload(tags: dict[str, str]) -> dict[str, list[dict[str, str]]]:
    return {"TagSet": [{"Key": key, "Value": value} for key, value in tags.items()]}


def put_object_tags(client: Any, *, bucket: str, key: str, tags: dict[str, str]) -> bool:
    if not tags or not hasattr(client, "put_object_tagging"):
        return False
    try:
        client.put_object_tagging(Bucket=bucket, Key=key, Tagging=_tagging_payload(tags))
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"warning: uploaded {key} but could not attach COS object tags: {type(exc).__name__}: {exc}")
        return False


def _csv_bytes(rows: list[dict[str, Any]], columns: list[str]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column, "") for column in columns})
    return buffer.getvalue().encode("utf-8")


def _to_float(value: Any) -> float | None:
    if value in (None, "", "None"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_int(value: Any) -> int | None:
    number = _to_float(value)
    if number is None:
        return None
    return int(number)


def _safe_float_text(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return ""
    return f"{float(value):.9g}"


def _clamp_probability(value: float) -> float:
    if not math.isfinite(value):
        return 1.0
    return max(0.0, min(1.0, value))


def _normal_cdf(k: int, mean: float, var: float) -> float:
    if var <= 0:
        return 1.0 if float(k) >= float(mean) else 0.0
    z = (float(k) + 0.5 - float(mean)) / math.sqrt(float(var))
    return _clamp_probability(0.5 * (1.0 + math.erf(z / math.sqrt(2.0))))


def _normal_sf(k: int, mean: float, var: float) -> float:
    if var <= 0:
        return 1.0 if float(k) <= float(mean) else 0.0
    z = (float(k) - 0.5 - float(mean)) / math.sqrt(float(var))
    return _clamp_probability(0.5 * math.erfc(z / math.sqrt(2.0)))


def _poisson_cdf(k: int, lam: float) -> float:
    if k < 0:
        return 0.0
    if lam <= 0:
        return 1.0
    if lam > 100 or k > 1_000:
        return _normal_cdf(k, lam, lam)
    term = math.exp(-lam)
    total = term
    for i in range(1, k + 1):
        term *= lam / i
        total += term
    return _clamp_probability(total)


def _poisson_sf(k: int, lam: float) -> float:
    if k <= 0:
        return 1.0
    if lam <= 0:
        return 0.0
    if lam > 100 or k > 1_000:
        return _normal_sf(k, lam, lam)
    return _clamp_probability(1.0 - _poisson_cdf(k - 1, lam))


def _nb_pmf(k: int, r: float, p: float) -> float:
    if k < 0:
        return 0.0
    return math.exp(
        math.lgamma(k + r)
        - math.lgamma(r)
        - math.lgamma(k + 1)
        + r * math.log(p)
        + k * math.log1p(-p)
    )


def _nb_cdf(k: int, r: float, p: float) -> float:
    if k < 0:
        return 0.0
    mean = r * (1.0 - p) / p
    var = r * (1.0 - p) / (p * p)
    if mean > 100 or k > 1_000:
        return _normal_cdf(k, mean, var)
    total = 0.0
    for i in range(k + 1):
        total += _nb_pmf(i, r, p)
        if total >= 1.0:
            return 1.0
    return _clamp_probability(total)


def _nb_sf(k: int, r: float, p: float) -> float:
    if k <= 0:
        return 1.0
    mean = r * (1.0 - p) / p
    var = r * (1.0 - p) / (p * p)
    if mean > 100 or k > 1_000:
        return _normal_sf(k, mean, var)
    return _clamp_probability(1.0 - _nb_cdf(k - 1, r, p))


def _bh_q_values(p_values: list[float | None]) -> list[float | None]:
    indexed = [(idx, p) for idx, p in enumerate(p_values) if p is not None and math.isfinite(p)]
    if not indexed:
        return [None for _ in p_values]
    ranked = sorted(indexed, key=lambda item: item[1])
    q_by_idx: dict[int, float] = {}
    running = 1.0
    m = len(ranked)
    for rank, (idx, p_value) in reversed(list(enumerate(ranked, start=1))):
        running = min(running, float(p_value) * m / rank)
        q_by_idx[idx] = max(0.0, min(1.0, running))
    return [q_by_idx.get(idx) for idx in range(len(p_values))]


def _count_in_window(timestamps: list[int], start: int, stop: int) -> int:
    if stop <= start or not timestamps:
        return 0
    left = bisect.bisect_left(timestamps, int(start))
    right = bisect.bisect_left(timestamps, int(stop), lo=left)
    return max(0, right - left)


def _window_counts(timestamps: list[int], start: int, stop: int, window_frames: int) -> list[int]:
    if window_frames <= 0 or stop <= start:
        return []
    counts: list[int] = []
    cursor = int(start)
    while cursor + window_frames <= stop:
        counts.append(_count_in_window(timestamps, cursor, cursor + window_frames))
        cursor += window_frames
    return counts


def _fit_count_null(counts: list[int], fallback_mean: float) -> tuple[str, float, float | None]:
    usable = [float(x) for x in counts]
    if len(usable) >= 3:
        mean = sum(usable) / len(usable)
        var = sum((x - mean) ** 2 for x in usable) / (len(usable) - 1)
        if mean > 0 and var > mean:
            p = mean / var
            r = (mean * mean) / (var - mean)
            if 0.0 < p < 1.0 and r > 0:
                return "negative_binomial_moments", r, p
        return "poisson_moments", max(mean, 0.0), None
    return "poisson_pre_window", max(float(fallback_mean), 0.0), None


def _tail_p_value(observed: int, expected: float, null_model: str, a: float, b: float | None) -> tuple[float, str]:
    direction = "increase" if float(observed) >= float(expected) else "suppression"
    if null_model == "negative_binomial_moments" and b is not None:
        p_value = _nb_sf(observed, a, b) if direction == "increase" else _nb_cdf(observed, a, b)
    else:
        p_value = _poisson_sf(observed, a) if direction == "increase" else _poisson_cdf(observed, a)
    return max(0.0, min(1.0, p_value)), direction


def recording_csv_row(
    path: str | Path,
    *,
    bucket: str,
    key: str,
    manifest_key: str,
    metadata: dict[str, str],
    exported_at_utc: str,
) -> dict[str, Any]:
    path = Path(path)
    digest = sha256_file(path)
    return {
        "recording_s3_uri": f"s3://{bucket}/{key}",
        "manifest_s3_uri": f"s3://{bucket}/{manifest_key}" if manifest_key else "",
        "filename": path.name,
        "device_id": metadata.get("device_id", ""),
        "machine_id": metadata.get("machine_id", ""),
        "cl_system_id": metadata.get("cl_system_id", ""),
        "cl_chip_id": metadata.get("cl_chip_id", ""),
        "cl_cell_batch_id": metadata.get("cl_cell_batch_id", ""),
        "cl_project_id": metadata.get("cl_project_id", ""),
        "real_device_binding": metadata.get("real_device_binding", ""),
        "experiment_id": metadata.get("experiment_id", ""),
        "provenance": metadata.get("provenance", ""),
        "recording_mode": metadata.get("recording_mode", ""),
        "protocol": metadata.get("protocol", ""),
        "schema": metadata.get("schema", ""),
        "capture_timestamp": metadata.get("capture_timestamp", ""),
        "size_bytes": str(path.stat().st_size),
        "sha256": digest,
        "spike_event_count": metadata.get("spike_event_count", ""),
        "stim_event_count": metadata.get("stim_event_count", ""),
        "stim_channel_count": metadata.get("stim_channel_count", ""),
        "sample_frame_count": metadata.get("sample_frame_count", ""),
        "has_raw_samples": metadata.get("has_raw_samples", ""),
        "duration_seconds": metadata.get("duration_seconds", ""),
        "mean_sfr_hz_per_channel": metadata.get("mean_sfr_hz_per_channel", ""),
        "active_channel_count": metadata.get("active_channel_count", ""),
        "active_channel_threshold_hz": metadata.get("active_channel_threshold_hz", ""),
        "data_quality_tier": metadata.get("data_quality_tier", ""),
        "guideline_version": metadata.get("guideline_version", ""),
        "health_gate": metadata.get("health_gate", ""),
        "wgp_baseline_s": metadata.get("wgp_baseline_s", ""),
        "wgp_recovery_s": metadata.get("wgp_recovery_s", ""),
        "wgp_recovery_sfr_ratio": metadata.get("wgp_recovery_sfr_ratio", ""),
        "wgp_recovery_status": metadata.get("wgp_recovery_status", ""),
        "wgp_expected_stim_events": metadata.get("wgp_expected_stim_events", ""),
        "wgp_hdf5_stim_events": metadata.get("wgp_hdf5_stim_events", ""),
        "wgp_live_observed_stim_events": metadata.get("wgp_live_observed_stim_events", ""),
        "wgp_scan_stride": metadata.get("wgp_scan_stride", ""),
        "wgp_mid_cycle_rest_s": metadata.get("wgp_mid_cycle_rest_s", ""),
        "wgp_probes_per_rest": metadata.get("wgp_probes_per_rest", ""),
        "wgp_cycle_recovery_s": metadata.get("wgp_cycle_recovery_s", ""),
        "ultimate_assay_compatible": metadata.get("ultimate_assay_compatible", ""),
        "ultimate_assay_source": metadata.get("ultimate_assay_source", ""),
        "wgp_adaptive_channel_selection": metadata.get("wgp_adaptive_channel_selection", ""),
        "wgp_adaptive_selected_channels": metadata.get("wgp_adaptive_selected_channels", ""),
        "wgp_adaptive_candidate_count": metadata.get("wgp_adaptive_candidate_count", ""),
        "wgp_adaptive_max_channels": metadata.get("wgp_adaptive_max_channels", ""),
        "wgp_adaptive_exploration_fraction": metadata.get("wgp_adaptive_exploration_fraction", ""),
        "wgp_adaptive_density_scale": metadata.get("wgp_adaptive_density_scale", ""),
        "wgp_effective_cadence_json": metadata.get("wgp_effective_cadence_json", ""),
        "generator": metadata.get("generator", ""),
        "synthetic_template_source": metadata.get("synthetic_template_source", ""),
        "synthetic_template_source_schema": metadata.get("synthetic_template_source_schema", ""),
        "synthetic_template_count": metadata.get("synthetic_template_count", ""),
        "synthetic_event_count": metadata.get("synthetic_event_count", ""),
        "template_provenance": metadata.get("template_provenance", ""),
        "exported_at_utc": exported_at_utc,
    }


def stim_event_csv_rows(
    path: str | Path,
    *,
    bucket: str,
    key: str,
    metadata: dict[str, str],
    exported_at_utc: str,
) -> list[dict[str, Any]]:
    import h5py  # type: ignore

    rows: list[dict[str, Any]] = []
    path = Path(path)
    uri = f"s3://{bucket}/{key}"
    common = {
        "recording_s3_uri": uri,
        "filename": path.name,
        "device_id": metadata.get("device_id", ""),
        "experiment_id": metadata.get("experiment_id", ""),
        "provenance": metadata.get("provenance", ""),
        "recording_mode": metadata.get("recording_mode", ""),
        "protocol": metadata.get("protocol", ""),
        "amplitude_uA": metadata.get("wgp_amplitude_uA", ""),
        "frequency_hz": metadata.get("wgp_frequency_hz", ""),
        "phase_us": metadata.get("wgp_phase_us", ""),
        "burst_n": metadata.get("wgp_burst_n", ""),
        "exported_at_utc": exported_at_utc,
    }
    with h5py.File(path, "r") as h5:
        attrs = {str(k): str(v) for k, v in h5.attrs.items()}
        common["amplitude_uA"] = attrs.get("wgp_amplitude_uA", common["amplitude_uA"])
        common["frequency_hz"] = attrs.get("wgp_frequency_hz", common["frequency_hz"])
        common["phase_us"] = attrs.get("wgp_phase_us", common["phase_us"])
        common["burst_n"] = attrs.get("wgp_burst_n", common["burst_n"])
        if "stim/timestamps" in h5:
            timestamps = h5["stim/timestamps"][:]
            channels = h5["stim/channels"][:] if "stim/channels" in h5 else []
            for index, timestamp in enumerate(timestamps):
                rows.append({
                    **common,
                    "event_index": index,
                    "stim_timestamp": int(timestamp),
                    "stim_channel": int(channels[index]) if index < len(channels) else "",
                })
        elif "stims" in h5:
            stims = h5["stims"][:]
            names = stims.dtype.names or ()
            for index, event in enumerate(stims):
                rows.append({
                    **common,
                    "event_index": index,
                    "stim_timestamp": int(event["timestamp"]) if "timestamp" in names else "",
                    "stim_channel": int(event["channel"]) if "channel" in names else "",
                })
    return rows


def spike_channel_csv_rows(
    path: str | Path,
    *,
    bucket: str,
    key: str,
    metadata: dict[str, str],
    exported_at_utc: str,
) -> list[dict[str, Any]]:
    import h5py  # type: ignore

    path = Path(path)
    uri = f"s3://{bucket}/{key}"
    duration_s = _to_float(metadata.get("duration_seconds"))
    fps = _to_float(metadata.get("frames_per_second"))
    active_threshold_hz = _to_float(metadata.get("active_channel_threshold_hz")) or 0.05
    channel_count = _to_int(metadata.get("channel_count"))
    spike_channels: list[int] = []
    spike_timestamps: list[int] = []

    with h5py.File(path, "r") as h5:
        if "spikes/timestamps" in h5:
            spike_timestamps = [int(x) for x in h5["spikes/timestamps"][:]]
            if "spikes/channels" in h5:
                spike_channels = [int(x) for x in h5["spikes/channels"][:]]
        elif "spikes" in h5:
            spikes = h5["spikes"]
            names = getattr(spikes.dtype, "names", None) or ()
            if hasattr(spikes, "shape") and spikes.shape[0]:
                if "timestamp" in names:
                    spike_timestamps = [int(x) for x in spikes["timestamp"][:]]
                if "channel" in names:
                    spike_channels = [int(x) for x in spikes["channel"][:]]

    if duration_s is None and spike_timestamps and fps and fps > 0:
        duration_s = float(max(1, max(spike_timestamps) - min(spike_timestamps) + 1)) / fps
    if channel_count is None:
        channel_count = max(spike_channels) + 1 if spike_channels else 0

    counts: dict[int, int] = {}
    for channel in spike_channels:
        counts[channel] = counts.get(channel, 0) + 1

    common = {
        "recording_s3_uri": uri,
        "filename": path.name,
        "device_id": metadata.get("device_id", ""),
        "experiment_id": metadata.get("experiment_id", ""),
        "provenance": metadata.get("provenance", ""),
        "recording_mode": metadata.get("recording_mode", ""),
        "protocol": metadata.get("protocol", ""),
        "duration_s": f"{duration_s:.9g}" if duration_s is not None else "",
        "active_threshold_hz": f"{active_threshold_hz:.9g}",
        "exported_at_utc": exported_at_utc,
    }
    rows: list[dict[str, Any]] = []
    for channel in range(max(0, int(channel_count))):
        spike_count = counts.get(channel, 0)
        if duration_s and duration_s > 0:
            spike_rate_hz = spike_count / duration_s
            is_active = "true" if spike_rate_hz >= active_threshold_hz else "false"
            spike_rate_value: str | float = f"{spike_rate_hz:.9g}"
        else:
            is_active = ""
            spike_rate_value = ""
        rows.append({
            **common,
            "channel": int(channel),
            "spike_count": int(spike_count),
            "spike_rate_hz": spike_rate_value,
            "is_active": is_active,
        })
    return rows


def _stim_bursts(
    stim_events: list[dict[str, int]],
    *,
    fps: float,
    burst_gap_s: float = 0.25,
) -> list[dict[str, Any]]:
    if not stim_events:
        return []
    gap_frames = max(1, int(round(float(fps) * float(burst_gap_s)))) if fps > 0 else 1
    ordered = sorted(stim_events, key=lambda item: (int(item["timestamp"]), int(item["channel"])))
    bursts: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for event in ordered:
        ts = int(event["timestamp"])
        channel = int(event["channel"])
        if (
            current is None
            or int(current["stim_channel"]) != channel
            or ts - int(current["last_timestamp"]) > gap_frames
        ):
            current = {
                "stim_timestamp": ts,
                "last_timestamp": ts,
                "stim_channel": channel,
                "stim_pulse_count": 1,
            }
            bursts.append(current)
        else:
            current["last_timestamp"] = ts
            current["stim_pulse_count"] = int(current["stim_pulse_count"]) + 1
    for index, burst in enumerate(bursts):
        burst["stim_burst_index"] = index
        if fps > 0:
            burst["burst_duration_s"] = (int(burst["last_timestamp"]) - int(burst["stim_timestamp"])) / float(fps)
        else:
            burst["burst_duration_s"] = 0.0
    return bursts


def wgp_response_csv_rows(
    path: str | Path,
    *,
    bucket: str,
    key: str,
    metadata: dict[str, str],
    exported_at_utc: str,
) -> list[dict[str, Any]]:
    """Baseline-subtracted stim-response features for WGP-style assays.

    The wetware guideline requires baseline-subtracted response metrics and
    FDR-controlled detector discovery. This emits table-friendly rows and uses
    a negative-binomial moment fit when enough passive baseline windows exist;
    otherwise it records the Poisson fallback explicitly in `null_model`.
    """
    import h5py  # type: ignore

    path = Path(path)
    uri = f"s3://{bucket}/{key}"
    fps = _to_float(metadata.get("frames_per_second")) or 0.0
    channel_count = _to_int(metadata.get("channel_count")) or 0
    spike_by_channel: dict[int, list[int]] = {ch: [] for ch in range(max(0, channel_count))}
    stim_events: list[dict[str, int]] = []
    pre_s = 0.5
    post_s = 1.0
    baseline_s: float | None = None

    with h5py.File(path, "r") as h5:
        attrs = {str(k): str(v) for k, v in h5.attrs.items()}
        fps = _to_float(attrs.get("frames_per_second")) or _to_float(attrs.get("sampling_frequency")) or fps
        channel_count = _to_int(attrs.get("channel_count")) or channel_count
        spike_by_channel = {ch: [] for ch in range(max(0, channel_count))}
        pre_s = _to_float(attrs.get("wgp_pre_stim_s")) or pre_s
        post_s = _to_float(attrs.get("wgp_post_stim_s")) or post_s
        baseline_s = _to_float(attrs.get("wgp_baseline_s"))

        if "spikes/timestamps" in h5 and "spikes/channels" in h5:
            for ts, ch in zip(h5["spikes/timestamps"][:], h5["spikes/channels"][:]):
                channel = int(ch)
                spike_by_channel.setdefault(channel, []).append(int(ts))
        elif "spikes" in h5:
            spikes = h5["spikes"]
            names = spikes.dtype.names or ()
            if "timestamp" in names and "channel" in names:
                for ts, ch in zip(spikes["timestamp"][:], spikes["channel"][:]):
                    channel = int(ch)
                    spike_by_channel.setdefault(channel, []).append(int(ts))

        if "stim/timestamps" in h5:
            timestamps = h5["stim/timestamps"][:]
            channels = h5["stim/channels"][:] if "stim/channels" in h5 else []
            for index, timestamp in enumerate(timestamps):
                stim_events.append({
                    "timestamp": int(timestamp),
                    "channel": int(channels[index]) if index < len(channels) else -1,
                })
        elif "stims" in h5:
            stims = h5["stims"][:]
            names = stims.dtype.names or ()
            for event in stims:
                stim_events.append({
                    "timestamp": int(event["timestamp"]) if "timestamp" in names else -1,
                    "channel": int(event["channel"]) if "channel" in names else -1,
                })

    if fps <= 0 or channel_count <= 0 or not stim_events:
        return []

    for timestamps in spike_by_channel.values():
        timestamps.sort()
    bursts = _stim_bursts(stim_events, fps=fps)
    if not bursts:
        return []

    pre_frames = max(1, int(round(pre_s * fps)))
    post_frames = max(1, int(round(post_s * fps)))
    first_stim = min(int(burst["stim_timestamp"]) for burst in bursts)
    if baseline_s is not None and baseline_s > 0:
        baseline_start = max(0, first_stim - int(round(baseline_s * fps)))
    else:
        earliest_spike = min((min(ts) for ts in spike_by_channel.values() if ts), default=0)
        baseline_start = max(0, earliest_spike)
    baseline_stop = max(baseline_start, first_stim)
    null_by_channel: dict[int, tuple[str, float, float | None] | None] = {}
    for readout_channel in range(channel_count):
        timestamps = spike_by_channel.get(readout_channel, [])
        baseline_counts = _window_counts(timestamps, baseline_start, baseline_stop, post_frames)
        null_by_channel[readout_channel] = (
            _fit_count_null(baseline_counts, 0.0)
            if len(baseline_counts) >= 3
            else None
        )

    common = {
        "recording_s3_uri": uri,
        "filename": path.name,
        "device_id": metadata.get("device_id", ""),
        "experiment_id": metadata.get("experiment_id", ""),
        "provenance": metadata.get("provenance", ""),
        "recording_mode": metadata.get("recording_mode", ""),
        "protocol": metadata.get("protocol", ""),
        "baseline_window_s": _safe_float_text(pre_s),
        "response_window_s": _safe_float_text(post_s),
        "analysis_method": "baseline_subtracted_nb_or_poisson_bh_fdr_v1",
        "exported_at_utc": exported_at_utc,
    }
    rows: list[dict[str, Any]] = []
    p_values: list[float | None] = []
    for burst in bursts:
        stim_ts = int(burst["stim_timestamp"])
        for readout_channel in range(channel_count):
            timestamps = spike_by_channel.get(readout_channel, [])
            baseline_count = _count_in_window(timestamps, stim_ts - pre_frames, stim_ts)
            response_count = _count_in_window(timestamps, stim_ts, stim_ts + post_frames)
            baseline_rate = baseline_count / float(pre_s) if pre_s > 0 else 0.0
            response_rate = response_count / float(post_s) if post_s > 0 else 0.0
            expected = baseline_rate * float(post_s)
            cached_null = null_by_channel.get(readout_channel)
            if cached_null is None:
                null_model, null_a, null_b = _fit_count_null([], expected)
            else:
                null_model, null_a, null_b = cached_null
            p_value, direction = _tail_p_value(response_count, expected, null_model, null_a, null_b)
            log2_fc = math.log2((response_rate + 1e-9) / (baseline_rate + 1e-9))
            rows.append({
                **common,
                "stim_burst_index": int(burst["stim_burst_index"]),
                "stim_timestamp": stim_ts,
                "stim_channel": int(burst["stim_channel"]),
                "stim_pulse_count": int(burst["stim_pulse_count"]),
                "burst_duration_s": _safe_float_text(float(burst.get("burst_duration_s", 0.0))),
                "readout_channel": int(readout_channel),
                "baseline_count": int(baseline_count),
                "response_count": int(response_count),
                "baseline_rate_hz": _safe_float_text(baseline_rate),
                "response_rate_hz": _safe_float_text(response_rate),
                "delta_rate_hz": _safe_float_text(response_rate - baseline_rate),
                "log2_fold_change": _safe_float_text(log2_fc),
                "effect_direction": direction,
                "null_model": null_model,
                "p_value": _safe_float_text(p_value),
                "q_value": "",
                "significant_fdr_0_05": "false",
                "high_quality_signal": "false",
            })
            p_values.append(p_value)

    q_values = _bh_q_values(p_values)
    for row, q_value in zip(rows, q_values):
        row["q_value"] = _safe_float_text(q_value)
        significant = q_value is not None and q_value <= 0.05
        row["significant_fdr_0_05"] = "true" if significant else "false"
        baseline_rate = _to_float(row["baseline_rate_hz"]) or 0.0
        delta = abs(_to_float(row["delta_rate_hz"]) or 0.0)
        min_effect = max(0.05, baseline_rate * 0.2)
        row["high_quality_signal"] = "true" if significant and delta >= min_effect else "false"
    return rows


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _response_group_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(row.get("stim_channel", "")),
        str(row.get("readout_channel", "")),
        str(row.get("effect_direction", "")),
    )


def _row_min_effect(row: dict[str, Any]) -> float:
    baseline_rate = abs(_to_float(row.get("baseline_rate_hz")) or 0.0)
    return max(0.05, baseline_rate * 0.2)


def _candidate_response_reason(row: dict[str, Any]) -> str:
    """Return an exploratory reason without weakening strict FDR labels."""
    if row.get("high_quality_signal") == "true":
        return "strict_high_quality"
    if row.get("significant_fdr_0_05") == "true":
        return "fdr_significant"
    p_value = _to_float(row.get("p_value"))
    delta = abs(_to_float(row.get("delta_rate_hz")) or 0.0)
    min_effect = _row_min_effect(row)
    if p_value is not None and p_value <= 0.001 and delta >= min_effect:
        return "exploratory_p001_effect"
    if p_value is not None and p_value <= 0.01 and delta >= min_effect:
        return "exploratory_p01_effect"
    if p_value is not None and p_value <= 0.1 and delta >= max(5.0, min_effect):
        return "effect_size_watchlist"
    return ""


def _group_rows(response_rows: list[dict[str, Any]], *, strict_only: bool) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in response_rows:
        if strict_only:
            if row.get("significant_fdr_0_05") != "true" and row.get("high_quality_signal") != "true":
                continue
        groups.setdefault(_response_group_key(row), []).append(row)
    if strict_only:
        return groups
    return {
        key: rows
        for key, rows in groups.items()
        if any(_candidate_response_reason(row) for row in rows)
    }


def _candidate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if _candidate_response_reason(row)]


def high_quality_signal_index_csv_rows(response_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups = _group_rows(response_rows, strict_only=True)
    out: list[dict[str, Any]] = []
    for (stim_channel, readout_channel, effect_direction), rows in sorted(groups.items()):
        observation_count = len(rows)
        significant_count = sum(1 for row in rows if row.get("significant_fdr_0_05") == "true")
        high_quality_count = sum(1 for row in rows if row.get("high_quality_signal") == "true")
        q_values = [_to_float(row.get("q_value")) for row in rows if _to_float(row.get("q_value")) is not None]
        p_values = [_to_float(row.get("p_value")) for row in rows if _to_float(row.get("p_value")) is not None]
        deltas = [_to_float(row.get("delta_rate_hz")) for row in rows if _to_float(row.get("delta_rate_hz")) is not None]
        log2_values = [_to_float(row.get("log2_fold_change")) for row in rows if _to_float(row.get("log2_fold_change")) is not None]
        best_q = min(q_values) if q_values else None
        reliability = high_quality_count / observation_count if observation_count else 0.0
        mean_delta = sum(deltas) / len(deltas) if deltas else 0.0
        max_abs_delta = max((abs(delta) for delta in deltas), default=0.0)
        mean_log2 = sum(log2_values) / len(log2_values) if log2_values else 0.0
        if high_quality_count >= 2 and reliability >= 0.5 and best_q is not None and best_q <= 0.01:
            training_priority = "high"
        elif high_quality_count >= 1 and best_q is not None and best_q <= 0.05:
            training_priority = "medium"
        else:
            training_priority = "candidate"
        synthetic_template_eligible = high_quality_count >= 1 and max_abs_delta >= 0.05
        first = rows[0]
        out.append({
            "recording_s3_uri": first.get("recording_s3_uri", ""),
            "filename": first.get("filename", ""),
            "device_id": first.get("device_id", ""),
            "experiment_id": first.get("experiment_id", ""),
            "provenance": first.get("provenance", ""),
            "recording_mode": first.get("recording_mode", ""),
            "protocol": first.get("protocol", ""),
            "stim_channel": stim_channel,
            "readout_channel": readout_channel,
            "effect_direction": effect_direction,
            "observation_count": int(observation_count),
            "significant_count": int(significant_count),
            "high_quality_count": int(high_quality_count),
            "reliability": _safe_float_text(reliability),
            "best_q_value": _safe_float_text(best_q),
            "best_p_value": _safe_float_text(min(p_values) if p_values else None),
            "mean_delta_rate_hz": _safe_float_text(mean_delta),
            "median_delta_rate_hz": _safe_float_text(_median(deltas)),
            "max_abs_delta_rate_hz": _safe_float_text(max_abs_delta),
            "mean_log2_fold_change": _safe_float_text(mean_log2),
            "training_priority": training_priority,
            "synthetic_template_eligible": "true" if synthetic_template_eligible else "false",
            "detector_role": "driver_readout_candidate",
            "source_analysis_method": first.get("analysis_method", ""),
            "exported_at_utc": first.get("exported_at_utc", ""),
        })
    return out


def candidate_signal_index_csv_rows(response_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups = _group_rows(response_rows, strict_only=False)
    out: list[dict[str, Any]] = []
    for (stim_channel, readout_channel, effect_direction), rows in sorted(groups.items()):
        candidate_rows = _candidate_rows(rows)
        if not candidate_rows:
            continue
        observation_count = len(rows)
        significant_count = sum(1 for row in rows if row.get("significant_fdr_0_05") == "true")
        high_quality_count = sum(1 for row in rows if row.get("high_quality_signal") == "true")
        candidate_count = len(candidate_rows)
        q_values = [_to_float(row.get("q_value")) for row in candidate_rows if _to_float(row.get("q_value")) is not None]
        p_values = [_to_float(row.get("p_value")) for row in candidate_rows if _to_float(row.get("p_value")) is not None]
        deltas = [_to_float(row.get("delta_rate_hz")) for row in candidate_rows if _to_float(row.get("delta_rate_hz")) is not None]
        log2_values = [_to_float(row.get("log2_fold_change")) for row in candidate_rows if _to_float(row.get("log2_fold_change")) is not None]
        reasons = sorted({_candidate_response_reason(row) for row in candidate_rows if _candidate_response_reason(row)})
        best_q = min(q_values) if q_values else None
        best_p = min(p_values) if p_values else None
        mean_delta = sum(deltas) / len(deltas) if deltas else 0.0
        abs_deltas = [abs(delta) for delta in deltas]
        mean_abs_delta = sum(abs_deltas) / len(abs_deltas) if abs_deltas else 0.0
        max_abs_delta = max(abs_deltas, default=0.0)
        mean_log2 = sum(log2_values) / len(log2_values) if log2_values else 0.0
        if high_quality_count:
            evidence_tier = "strict_high_quality"
            detector_role = "driver_readout_candidate"
        elif significant_count:
            evidence_tier = "fdr_significant_nonhq"
            detector_role = "driver_readout_candidate"
        elif "exploratory_p001_effect" in reasons:
            evidence_tier = "exploratory_p001_effect"
            detector_role = "exploratory_driver_readout_candidate"
        elif "exploratory_p01_effect" in reasons:
            evidence_tier = "exploratory_p01_effect"
            detector_role = "exploratory_driver_readout_candidate"
        else:
            evidence_tier = "effect_size_watchlist"
            detector_role = "effect_size_monitoring_candidate"
        synthetic_template_eligible = high_quality_count >= 1 and max_abs_delta >= 0.05
        first = rows[0]
        out.append({
            "recording_s3_uri": first.get("recording_s3_uri", ""),
            "filename": first.get("filename", ""),
            "device_id": first.get("device_id", ""),
            "experiment_id": first.get("experiment_id", ""),
            "provenance": first.get("provenance", ""),
            "recording_mode": first.get("recording_mode", ""),
            "protocol": first.get("protocol", ""),
            "stim_channel": stim_channel,
            "readout_channel": readout_channel,
            "effect_direction": effect_direction,
            "observation_count": int(observation_count),
            "significant_count": int(significant_count),
            "high_quality_count": int(high_quality_count),
            "candidate_count": int(candidate_count),
            "candidate_reliability": _safe_float_text(candidate_count / observation_count if observation_count else 0.0),
            "best_q_value": _safe_float_text(best_q),
            "best_p_value": _safe_float_text(best_p),
            "mean_delta_rate_hz": _safe_float_text(mean_delta),
            "median_delta_rate_hz": _safe_float_text(_median(deltas)),
            "max_abs_delta_rate_hz": _safe_float_text(max_abs_delta),
            "mean_abs_delta_rate_hz": _safe_float_text(mean_abs_delta),
            "mean_log2_fold_change": _safe_float_text(mean_log2),
            "evidence_tier": evidence_tier,
            "candidate_reason": "|".join(reasons),
            "synthetic_template_eligible": "true" if synthetic_template_eligible else "false",
            "detector_role": detector_role,
            "source_analysis_method": first.get("analysis_method", ""),
            "exported_at_utc": first.get("exported_at_utc", ""),
        })
    return out


def assay_quality_summary_csv_rows(
    response_rows: list[dict[str, Any]],
    *,
    bucket: str,
    key: str,
    path: str | Path,
    metadata: dict[str, str],
    exported_at_utc: str,
) -> list[dict[str, Any]]:
    uri = f"s3://{bucket}/{key}"
    strict_rows = high_quality_signal_index_csv_rows(response_rows)
    candidate_rows = candidate_signal_index_csv_rows(response_rows)
    p_values = [_to_float(row.get("p_value")) for row in response_rows if _to_float(row.get("p_value")) is not None]
    q_values = [_to_float(row.get("q_value")) for row in response_rows if _to_float(row.get("q_value")) is not None]
    deltas = [_to_float(row.get("delta_rate_hz")) for row in response_rows if _to_float(row.get("delta_rate_hz")) is not None]
    abs_deltas = [abs(delta) for delta in deltas]
    synthetic_template_signal_count = sum(1 for row in candidate_rows if row.get("synthetic_template_eligible") == "true")
    if strict_rows:
        training_value = "strict_detector_training"
        quality_note = "strict_fdr_high_quality_signals_available"
    elif candidate_rows:
        training_value = "exploratory_response_mapping"
        quality_note = "candidate_signals_not_fdr_certified"
    elif response_rows:
        training_value = "stimulated_context_only"
        quality_note = "stimulus_delivery_and_response_context_available_no_candidate_signal"
    else:
        training_value = "resting_or_unscored"
        quality_note = "no_wgp_response_rows_available"
    return [{
        "recording_s3_uri": uri,
        "filename": Path(path).name,
        "device_id": metadata.get("device_id", ""),
        "experiment_id": metadata.get("experiment_id", ""),
        "provenance": metadata.get("provenance", ""),
        "recording_mode": metadata.get("recording_mode", ""),
        "protocol": metadata.get("protocol", ""),
        "response_row_count": int(len(response_rows)),
        "stim_burst_count": int(len({str(row.get("stim_burst_index", "")) for row in response_rows if str(row.get("stim_burst_index", "")) != ""})),
        "stim_channel_count": int(len({str(row.get("stim_channel", "")) for row in response_rows if str(row.get("stim_channel", "")) != ""})),
        "readout_channel_count": int(len({str(row.get("readout_channel", "")) for row in response_rows if str(row.get("readout_channel", "")) != ""})),
        "increase_response_count": int(sum(1 for row in response_rows if row.get("effect_direction") == "increase")),
        "suppression_response_count": int(sum(1 for row in response_rows if row.get("effect_direction") == "suppression")),
        "significant_response_count": int(sum(1 for row in response_rows if row.get("significant_fdr_0_05") == "true")),
        "high_quality_response_count": int(sum(1 for row in response_rows if row.get("high_quality_signal") == "true")),
        "strict_signal_count": int(len(strict_rows)),
        "candidate_signal_count": int(len(candidate_rows)),
        "synthetic_template_signal_count": int(synthetic_template_signal_count),
        "best_q_value": _safe_float_text(min(q_values) if q_values else None),
        "best_p_value": _safe_float_text(min(p_values) if p_values else None),
        "max_abs_delta_rate_hz": _safe_float_text(max(abs_deltas) if abs_deltas else None),
        "mean_abs_delta_rate_hz": _safe_float_text(sum(abs_deltas) / len(abs_deltas) if abs_deltas else None),
        "assay_training_value": training_value,
        "assay_quality_note": quality_note,
        "source_analysis_method": response_rows[0].get("analysis_method", "") if response_rows else "",
        "exported_at_utc": exported_at_utc,
    }]


def upload_watsonx_sidecars(
    path: str | Path,
    *,
    client: Any,
    bucket: str,
    key: str,
    manifest_key: str,
    metadata: dict[str, str],
) -> dict[str, str]:
    exported_at_utc = datetime.now(timezone.utc).isoformat()
    recording_key = watsonx_recording_object_key(key)
    stim_key = watsonx_stim_events_object_key(key)
    spike_key = watsonx_spike_channel_object_key(key)
    table_recording_key = watsonx_table_recording_object_key(key)
    table_stim_key = watsonx_table_stim_events_object_key(key)
    table_spike_key = watsonx_table_spike_channel_object_key(key)
    response_key = watsonx_wgp_response_object_key(key)
    table_response_key = watsonx_table_wgp_response_object_key(key)
    signal_key = watsonx_signal_index_object_key(key)
    table_signal_key = watsonx_table_signal_index_object_key(key)
    candidate_key = watsonx_candidate_signal_object_key(key)
    table_candidate_key = watsonx_table_candidate_signal_object_key(key)
    assay_quality_key = watsonx_assay_quality_object_key(key)
    table_assay_quality_key = watsonx_table_assay_quality_object_key(key)
    recording_row = recording_csv_row(
        path,
        bucket=bucket,
        key=key,
        manifest_key=manifest_key,
        metadata=metadata,
        exported_at_utc=exported_at_utc,
    )
    tags = object_tags(metadata, object_kind="watsonx_csv")
    recording_body = _csv_bytes([recording_row], WATSONX_RECORDING_COLUMNS)
    client.put_object(
        Bucket=bucket,
        Key=recording_key,
        Body=recording_body,
        ContentType="text/csv",
        Metadata={"schema": "cl1_watsonx_recording_manifest_csv_v1", "provenance": metadata.get("provenance", "")},
        Tagging=urlencode(tags),
    )
    client.put_object(
        Bucket=bucket,
        Key=table_recording_key,
        Body=recording_body,
        ContentType="text/csv",
        Metadata={"schema": "cl1_watsonx_recording_manifest_csv_v1", "provenance": metadata.get("provenance", "")},
        Tagging=urlencode(tags),
    )
    stim_rows = stim_event_csv_rows(path, bucket=bucket, key=key, metadata=metadata, exported_at_utc=exported_at_utc)
    stim_body = _csv_bytes(stim_rows, WATSONX_STIM_EVENT_COLUMNS)
    client.put_object(
        Bucket=bucket,
        Key=stim_key,
        Body=stim_body,
        ContentType="text/csv",
        Metadata={"schema": "cl1_watsonx_stim_events_csv_v1", "provenance": metadata.get("provenance", "")},
        Tagging=urlencode(tags),
    )
    client.put_object(
        Bucket=bucket,
        Key=table_stim_key,
        Body=stim_body,
        ContentType="text/csv",
        Metadata={"schema": "cl1_watsonx_stim_events_csv_v1", "provenance": metadata.get("provenance", "")},
        Tagging=urlencode(tags),
    )
    spike_rows = spike_channel_csv_rows(path, bucket=bucket, key=key, metadata=metadata, exported_at_utc=exported_at_utc)
    spike_body = _csv_bytes(spike_rows, WATSONX_SPIKE_CHANNEL_COLUMNS)
    client.put_object(
        Bucket=bucket,
        Key=spike_key,
        Body=spike_body,
        ContentType="text/csv",
        Metadata={"schema": "cl1_watsonx_spike_channel_summary_csv_v1", "provenance": metadata.get("provenance", "")},
        Tagging=urlencode(tags),
    )
    client.put_object(
        Bucket=bucket,
        Key=table_spike_key,
        Body=spike_body,
        ContentType="text/csv",
        Metadata={"schema": "cl1_watsonx_spike_channel_summary_csv_v1", "provenance": metadata.get("provenance", "")},
        Tagging=urlencode(tags),
    )
    response_rows = wgp_response_csv_rows(path, bucket=bucket, key=key, metadata=metadata, exported_at_utc=exported_at_utc)
    response_body = _csv_bytes(response_rows, WATSONX_WGP_RESPONSE_COLUMNS)
    client.put_object(
        Bucket=bucket,
        Key=response_key,
        Body=response_body,
        ContentType="text/csv",
        Metadata={"schema": "cl1_watsonx_wgp_response_features_csv_v1", "provenance": metadata.get("provenance", "")},
        Tagging=urlencode(tags),
    )
    client.put_object(
        Bucket=bucket,
        Key=table_response_key,
        Body=response_body,
        ContentType="text/csv",
        Metadata={"schema": "cl1_watsonx_wgp_response_features_csv_v1", "provenance": metadata.get("provenance", "")},
        Tagging=urlencode(tags),
    )
    signal_rows = high_quality_signal_index_csv_rows(response_rows)
    signal_body = _csv_bytes(signal_rows, WATSONX_SIGNAL_INDEX_COLUMNS)
    client.put_object(
        Bucket=bucket,
        Key=signal_key,
        Body=signal_body,
        ContentType="text/csv",
        Metadata={"schema": "cl1_watsonx_high_quality_signal_index_csv_v1", "provenance": metadata.get("provenance", "")},
        Tagging=urlencode(tags),
    )
    client.put_object(
        Bucket=bucket,
        Key=table_signal_key,
        Body=signal_body,
        ContentType="text/csv",
        Metadata={"schema": "cl1_watsonx_high_quality_signal_index_csv_v1", "provenance": metadata.get("provenance", "")},
        Tagging=urlencode(tags),
    )
    candidate_rows = candidate_signal_index_csv_rows(response_rows)
    candidate_body = _csv_bytes(candidate_rows, WATSONX_CANDIDATE_SIGNAL_COLUMNS)
    client.put_object(
        Bucket=bucket,
        Key=candidate_key,
        Body=candidate_body,
        ContentType="text/csv",
        Metadata={"schema": "cl1_watsonx_candidate_signal_index_csv_v1", "provenance": metadata.get("provenance", "")},
        Tagging=urlencode(tags),
    )
    client.put_object(
        Bucket=bucket,
        Key=table_candidate_key,
        Body=candidate_body,
        ContentType="text/csv",
        Metadata={"schema": "cl1_watsonx_candidate_signal_index_csv_v1", "provenance": metadata.get("provenance", "")},
        Tagging=urlencode(tags),
    )
    assay_quality_rows = assay_quality_summary_csv_rows(
        response_rows,
        bucket=bucket,
        key=key,
        path=path,
        metadata=metadata,
        exported_at_utc=exported_at_utc,
    )
    assay_quality_body = _csv_bytes(assay_quality_rows, WATSONX_ASSAY_QUALITY_COLUMNS)
    client.put_object(
        Bucket=bucket,
        Key=assay_quality_key,
        Body=assay_quality_body,
        ContentType="text/csv",
        Metadata={"schema": "cl1_watsonx_assay_quality_summary_csv_v1", "provenance": metadata.get("provenance", "")},
        Tagging=urlencode(tags),
    )
    client.put_object(
        Bucket=bucket,
        Key=table_assay_quality_key,
        Body=assay_quality_body,
        ContentType="text/csv",
        Metadata={"schema": "cl1_watsonx_assay_quality_summary_csv_v1", "provenance": metadata.get("provenance", "")},
        Tagging=urlencode(tags),
    )
    return {
        "watsonx_recording_key": recording_key,
        "watsonx_stim_events_key": stim_key,
        "watsonx_spike_channel_key": spike_key,
        "watsonx_wgp_response_key": response_key,
        "watsonx_signal_index_key": signal_key,
        "watsonx_candidate_signal_key": candidate_key,
        "watsonx_assay_quality_key": assay_quality_key,
        "watsonx_table_recording_key": table_recording_key,
        "watsonx_table_stim_events_key": table_stim_key,
        "watsonx_table_spike_channel_key": table_spike_key,
        "watsonx_table_wgp_response_key": table_response_key,
        "watsonx_table_signal_index_key": table_signal_key,
        "watsonx_table_candidate_signal_key": table_candidate_key,
        "watsonx_table_assay_quality_key": table_assay_quality_key,
    }


def watsonx_table_schema_document(*, bucket: str = DEFAULT_BUCKET) -> dict[str, Any]:
    return {
        "schema": "cl1_watsonx_table_assets_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "bucket": bucket,
        "source_of_truth": {
            "raw_hdf5_prefix": f"s3://{bucket}/real/",
            "synthetic_hdf5_prefix": f"s3://{bucket}/synthetic/",
            "manifest_prefix": f"s3://{bucket}/manifests/",
            "contract": "Raw native HDF5 remains durable source data; watsonx tables index sidecar CSV files.",
        },
        "ingest_prefixes": {
            "recording_manifests": f"s3://{bucket}/watsonx/tables/recording_manifests/",
            "stim_events": f"s3://{bucket}/watsonx/tables/stim_events/",
            "spike_channel_summary": f"s3://{bucket}/watsonx/tables/spike_channel_summary/",
            "wgp_response_features": f"s3://{bucket}/watsonx/tables/wgp_response_features/",
            "high_quality_signal_index": f"s3://{bucket}/watsonx/tables/high_quality_signal_index/",
            "candidate_signal_index": f"s3://{bucket}/watsonx/tables/candidate_signal_index/",
            "assay_quality_summary": f"s3://{bucket}/watsonx/tables/assay_quality_summary/",
        },
        "tables": {
            "recording_manifests": {
                "format": "csv",
                "header": True,
                "columns": WATSONX_RECORDING_COLUMNS,
                "grain": "one row per raw HDF5 recording object",
            },
            "stim_events": {
                "format": "csv",
                "header": True,
                "columns": WATSONX_STIM_EVENT_COLUMNS,
                "grain": "one row per stimulation event; resting files contain header-only CSVs",
            },
            "spike_channel_summary": {
                "format": "csv",
                "header": True,
                "columns": WATSONX_SPIKE_CHANNEL_COLUMNS,
                "grain": "one row per channel per recording with spike count, rate, and active-channel flag",
            },
            "wgp_response_features": {
                "format": "csv",
                "header": True,
                "columns": WATSONX_WGP_RESPONSE_COLUMNS,
                "grain": "one row per stimulation burst/readout channel with baseline-subtracted response and FDR fields",
            },
            "high_quality_signal_index": {
                "format": "csv",
                "header": True,
                "columns": WATSONX_SIGNAL_INDEX_COLUMNS,
                "grain": "one row per significant stim-channel/readout-channel/effect-direction candidate",
            },
            "candidate_signal_index": {
                "format": "csv",
                "header": True,
                "columns": WATSONX_CANDIDATE_SIGNAL_COLUMNS,
                "grain": "one row per strict or exploratory stim-channel/readout-channel/effect-direction candidate",
            },
            "assay_quality_summary": {
                "format": "csv",
                "header": True,
                "columns": WATSONX_ASSAY_QUALITY_COLUMNS,
                "grain": "one row per recording summarizing response-table quality and training value",
            },
        },
        "watsonx_data_notes": [
            "Use the flat watsonx/tables/* prefixes for folder ingestion; they contain same-schema CSV files without experiment subdirectories.",
            "Keep provenance values intact: real_recording and synthetic_generated must never be merged or relabeled.",
            "Create managed Iceberg tables from these CSV landing tables for query performance and table snapshots.",
        ],
    }


def _varchar_columns(columns: list[str]) -> str:
    return ",\n    ".join(f"{name} varchar" for name in columns)


def watsonx_external_table_sql(
    *,
    bucket: str = DEFAULT_BUCKET,
    hive_catalog: str = "hive",
    schema: str = "cl1_landing",
) -> str:
    return f"""-- CL1 watsonx.data CSV landing tables.
-- Run in watsonx.data Query workspace after the COS bucket is attached to a Hive-compatible catalog.
-- If your catalog name differs, replace `{hive_catalog}` before running.

CREATE SCHEMA IF NOT EXISTS {hive_catalog}.{schema}
WITH (location = 's3a://{bucket}/watsonx/tables/');

CREATE TABLE IF NOT EXISTS {hive_catalog}.{schema}.recording_manifests (
    {_varchar_columns(WATSONX_RECORDING_COLUMNS)}
)
WITH (
    format = 'CSV',
    external_location = 's3a://{bucket}/watsonx/tables/recording_manifests/',
    skip_header_line_count = 1
);

CREATE TABLE IF NOT EXISTS {hive_catalog}.{schema}.stim_events (
    {_varchar_columns(WATSONX_STIM_EVENT_COLUMNS)}
)
WITH (
    format = 'CSV',
    external_location = 's3a://{bucket}/watsonx/tables/stim_events/',
    skip_header_line_count = 1
);

CREATE TABLE IF NOT EXISTS {hive_catalog}.{schema}.spike_channel_summary (
    {_varchar_columns(WATSONX_SPIKE_CHANNEL_COLUMNS)}
)
WITH (
    format = 'CSV',
    external_location = 's3a://{bucket}/watsonx/tables/spike_channel_summary/',
    skip_header_line_count = 1
);

CREATE TABLE IF NOT EXISTS {hive_catalog}.{schema}.wgp_response_features (
    {_varchar_columns(WATSONX_WGP_RESPONSE_COLUMNS)}
)
WITH (
    format = 'CSV',
    external_location = 's3a://{bucket}/watsonx/tables/wgp_response_features/',
    skip_header_line_count = 1
);

CREATE TABLE IF NOT EXISTS {hive_catalog}.{schema}.high_quality_signal_index (
    {_varchar_columns(WATSONX_SIGNAL_INDEX_COLUMNS)}
)
WITH (
    format = 'CSV',
    external_location = 's3a://{bucket}/watsonx/tables/high_quality_signal_index/',
    skip_header_line_count = 1
);

CREATE TABLE IF NOT EXISTS {hive_catalog}.{schema}.candidate_signal_index (
    {_varchar_columns(WATSONX_CANDIDATE_SIGNAL_COLUMNS)}
)
WITH (
    format = 'CSV',
    external_location = 's3a://{bucket}/watsonx/tables/candidate_signal_index/',
    skip_header_line_count = 1
);

CREATE TABLE IF NOT EXISTS {hive_catalog}.{schema}.assay_quality_summary (
    {_varchar_columns(WATSONX_ASSAY_QUALITY_COLUMNS)}
)
WITH (
    format = 'CSV',
    external_location = 's3a://{bucket}/watsonx/tables/assay_quality_summary/',
    skip_header_line_count = 1
);

ANALYZE {hive_catalog}.{schema}.recording_manifests;
ANALYZE {hive_catalog}.{schema}.stim_events;
ANALYZE {hive_catalog}.{schema}.spike_channel_summary;
ANALYZE {hive_catalog}.{schema}.wgp_response_features;
ANALYZE {hive_catalog}.{schema}.high_quality_signal_index;
ANALYZE {hive_catalog}.{schema}.candidate_signal_index;
ANALYZE {hive_catalog}.{schema}.assay_quality_summary;
"""


def watsonx_iceberg_ctas_sql(
    *,
    bucket: str = DEFAULT_BUCKET,
    hive_catalog: str = "hive",
    iceberg_catalog: str = "iceberg",
    landing_schema: str = "cl1_landing",
    iceberg_schema: str = "cl1_core",
) -> str:
    return f"""-- CL1 managed Iceberg tables derived from flat CSV landing tables.
-- Run after `cl1_external_tables.sql` succeeds. Replace catalog names if your watsonx.data instance uses different names.

CREATE SCHEMA IF NOT EXISTS {iceberg_catalog}.{iceberg_schema}
WITH (location = 's3a://{bucket}/watsonx/iceberg/{iceberg_schema}/');

CREATE TABLE IF NOT EXISTS {iceberg_catalog}.{iceberg_schema}.recording_manifests
WITH (format = 'PARQUET')
AS
SELECT
    recording_s3_uri,
    manifest_s3_uri,
    filename,
    device_id,
    experiment_id,
    provenance,
    recording_mode,
    protocol,
    schema,
    capture_timestamp,
    try_cast(size_bytes AS bigint) AS size_bytes,
    sha256,
    try_cast(spike_event_count AS bigint) AS spike_event_count,
    try_cast(stim_event_count AS bigint) AS stim_event_count,
    try_cast(stim_channel_count AS bigint) AS stim_channel_count,
    try_cast(sample_frame_count AS bigint) AS sample_frame_count,
    try_cast(has_raw_samples AS boolean) AS has_raw_samples,
    try_cast(duration_seconds AS double) AS duration_seconds,
    try_cast(mean_sfr_hz_per_channel AS double) AS mean_sfr_hz_per_channel,
    try_cast(active_channel_count AS integer) AS active_channel_count,
    try_cast(active_channel_threshold_hz AS double) AS active_channel_threshold_hz,
    data_quality_tier,
    guideline_version,
    health_gate,
    try_cast(wgp_baseline_s AS double) AS wgp_baseline_s,
    try_cast(wgp_recovery_s AS double) AS wgp_recovery_s,
    try_cast(wgp_recovery_sfr_ratio AS double) AS wgp_recovery_sfr_ratio,
    wgp_recovery_status,
    try_cast(wgp_expected_stim_events AS bigint) AS wgp_expected_stim_events,
    try_cast(wgp_hdf5_stim_events AS bigint) AS wgp_hdf5_stim_events,
    try_cast(wgp_live_observed_stim_events AS bigint) AS wgp_live_observed_stim_events,
    try_cast(wgp_scan_stride AS integer) AS wgp_scan_stride,
    try_cast(wgp_mid_cycle_rest_s AS double) AS wgp_mid_cycle_rest_s,
    try_cast(wgp_probes_per_rest AS integer) AS wgp_probes_per_rest,
    try_cast(wgp_cycle_recovery_s AS double) AS wgp_cycle_recovery_s,
    try_cast(ultimate_assay_compatible AS boolean) AS ultimate_assay_compatible,
    ultimate_assay_source,
    try_cast(wgp_adaptive_channel_selection AS boolean) AS wgp_adaptive_channel_selection,
    wgp_adaptive_selected_channels,
    try_cast(wgp_adaptive_candidate_count AS integer) AS wgp_adaptive_candidate_count,
    try_cast(wgp_adaptive_max_channels AS integer) AS wgp_adaptive_max_channels,
    try_cast(wgp_adaptive_exploration_fraction AS double) AS wgp_adaptive_exploration_fraction,
    try_cast(wgp_adaptive_density_scale AS double) AS wgp_adaptive_density_scale,
    wgp_effective_cadence_json,
    generator,
    synthetic_template_source,
    synthetic_template_source_schema,
    try_cast(synthetic_template_count AS bigint) AS synthetic_template_count,
    try_cast(synthetic_event_count AS bigint) AS synthetic_event_count,
    template_provenance,
    exported_at_utc
FROM {hive_catalog}.{landing_schema}.recording_manifests;

CREATE TABLE IF NOT EXISTS {iceberg_catalog}.{iceberg_schema}.stim_events
WITH (format = 'PARQUET')
AS
SELECT
    recording_s3_uri,
    filename,
    device_id,
    experiment_id,
    provenance,
    recording_mode,
    protocol,
    try_cast(event_index AS bigint) AS event_index,
    try_cast(stim_timestamp AS bigint) AS stim_timestamp,
    try_cast(stim_channel AS integer) AS stim_channel,
    try_cast(amplitude_uA AS double) AS amplitude_uA,
    try_cast(frequency_hz AS double) AS frequency_hz,
    try_cast(phase_us AS integer) AS phase_us,
    try_cast(burst_n AS integer) AS burst_n,
    exported_at_utc
FROM {hive_catalog}.{landing_schema}.stim_events
WHERE event_index <> '';

CREATE TABLE IF NOT EXISTS {iceberg_catalog}.{iceberg_schema}.spike_channel_summary
WITH (format = 'PARQUET')
AS
SELECT
    recording_s3_uri,
    filename,
    device_id,
    experiment_id,
    provenance,
    recording_mode,
    protocol,
    try_cast(channel AS integer) AS channel,
    try_cast(spike_count AS bigint) AS spike_count,
    try_cast(duration_s AS double) AS duration_s,
    try_cast(spike_rate_hz AS double) AS spike_rate_hz,
    try_cast(active_threshold_hz AS double) AS active_threshold_hz,
    try_cast(is_active AS boolean) AS is_active,
    exported_at_utc
FROM {hive_catalog}.{landing_schema}.spike_channel_summary;

CREATE TABLE IF NOT EXISTS {iceberg_catalog}.{iceberg_schema}.wgp_response_features
WITH (format = 'PARQUET')
AS
SELECT
    recording_s3_uri,
    filename,
    device_id,
    experiment_id,
    provenance,
    recording_mode,
    protocol,
    try_cast(stim_burst_index AS bigint) AS stim_burst_index,
    try_cast(stim_timestamp AS bigint) AS stim_timestamp,
    try_cast(stim_channel AS integer) AS stim_channel,
    try_cast(stim_pulse_count AS integer) AS stim_pulse_count,
    try_cast(burst_duration_s AS double) AS burst_duration_s,
    try_cast(readout_channel AS integer) AS readout_channel,
    try_cast(baseline_window_s AS double) AS baseline_window_s,
    try_cast(response_window_s AS double) AS response_window_s,
    try_cast(baseline_count AS bigint) AS baseline_count,
    try_cast(response_count AS bigint) AS response_count,
    try_cast(baseline_rate_hz AS double) AS baseline_rate_hz,
    try_cast(response_rate_hz AS double) AS response_rate_hz,
    try_cast(delta_rate_hz AS double) AS delta_rate_hz,
    try_cast(log2_fold_change AS double) AS log2_fold_change,
    effect_direction,
    null_model,
    try_cast(p_value AS double) AS p_value,
    try_cast(q_value AS double) AS q_value,
    try_cast(significant_fdr_0_05 AS boolean) AS significant_fdr_0_05,
    try_cast(high_quality_signal AS boolean) AS high_quality_signal,
    analysis_method,
    exported_at_utc
FROM {hive_catalog}.{landing_schema}.wgp_response_features;

CREATE TABLE IF NOT EXISTS {iceberg_catalog}.{iceberg_schema}.high_quality_signal_index
WITH (format = 'PARQUET')
AS
SELECT
    recording_s3_uri,
    filename,
    device_id,
    experiment_id,
    provenance,
    recording_mode,
    protocol,
    try_cast(stim_channel AS integer) AS stim_channel,
    try_cast(readout_channel AS integer) AS readout_channel,
    effect_direction,
    try_cast(observation_count AS bigint) AS observation_count,
    try_cast(significant_count AS bigint) AS significant_count,
    try_cast(high_quality_count AS bigint) AS high_quality_count,
    try_cast(reliability AS double) AS reliability,
    try_cast(best_q_value AS double) AS best_q_value,
    try_cast(best_p_value AS double) AS best_p_value,
    try_cast(mean_delta_rate_hz AS double) AS mean_delta_rate_hz,
    try_cast(median_delta_rate_hz AS double) AS median_delta_rate_hz,
    try_cast(max_abs_delta_rate_hz AS double) AS max_abs_delta_rate_hz,
    try_cast(mean_log2_fold_change AS double) AS mean_log2_fold_change,
    training_priority,
    try_cast(synthetic_template_eligible AS boolean) AS synthetic_template_eligible,
    detector_role,
    source_analysis_method,
    exported_at_utc
FROM {hive_catalog}.{landing_schema}.high_quality_signal_index;

CREATE TABLE IF NOT EXISTS {iceberg_catalog}.{iceberg_schema}.candidate_signal_index
WITH (format = 'PARQUET')
AS
SELECT
    recording_s3_uri,
    filename,
    device_id,
    experiment_id,
    provenance,
    recording_mode,
    protocol,
    try_cast(stim_channel AS integer) AS stim_channel,
    try_cast(readout_channel AS integer) AS readout_channel,
    effect_direction,
    try_cast(observation_count AS bigint) AS observation_count,
    try_cast(significant_count AS bigint) AS significant_count,
    try_cast(high_quality_count AS bigint) AS high_quality_count,
    try_cast(candidate_count AS bigint) AS candidate_count,
    try_cast(candidate_reliability AS double) AS candidate_reliability,
    try_cast(best_q_value AS double) AS best_q_value,
    try_cast(best_p_value AS double) AS best_p_value,
    try_cast(mean_delta_rate_hz AS double) AS mean_delta_rate_hz,
    try_cast(median_delta_rate_hz AS double) AS median_delta_rate_hz,
    try_cast(max_abs_delta_rate_hz AS double) AS max_abs_delta_rate_hz,
    try_cast(mean_abs_delta_rate_hz AS double) AS mean_abs_delta_rate_hz,
    try_cast(mean_log2_fold_change AS double) AS mean_log2_fold_change,
    evidence_tier,
    candidate_reason,
    try_cast(synthetic_template_eligible AS boolean) AS synthetic_template_eligible,
    detector_role,
    source_analysis_method,
    exported_at_utc
FROM {hive_catalog}.{landing_schema}.candidate_signal_index;

CREATE TABLE IF NOT EXISTS {iceberg_catalog}.{iceberg_schema}.assay_quality_summary
WITH (format = 'PARQUET')
AS
SELECT
    recording_s3_uri,
    filename,
    device_id,
    experiment_id,
    provenance,
    recording_mode,
    protocol,
    try_cast(response_row_count AS bigint) AS response_row_count,
    try_cast(stim_burst_count AS bigint) AS stim_burst_count,
    try_cast(stim_channel_count AS bigint) AS stim_channel_count,
    try_cast(readout_channel_count AS bigint) AS readout_channel_count,
    try_cast(increase_response_count AS bigint) AS increase_response_count,
    try_cast(suppression_response_count AS bigint) AS suppression_response_count,
    try_cast(significant_response_count AS bigint) AS significant_response_count,
    try_cast(high_quality_response_count AS bigint) AS high_quality_response_count,
    try_cast(strict_signal_count AS bigint) AS strict_signal_count,
    try_cast(candidate_signal_count AS bigint) AS candidate_signal_count,
    try_cast(synthetic_template_signal_count AS bigint) AS synthetic_template_signal_count,
    try_cast(best_q_value AS double) AS best_q_value,
    try_cast(best_p_value AS double) AS best_p_value,
    try_cast(max_abs_delta_rate_hz AS double) AS max_abs_delta_rate_hz,
    try_cast(mean_abs_delta_rate_hz AS double) AS mean_abs_delta_rate_hz,
    assay_training_value,
    assay_quality_note,
    source_analysis_method,
    exported_at_utc
FROM {hive_catalog}.{landing_schema}.assay_quality_summary;

ANALYZE {iceberg_catalog}.{iceberg_schema}.recording_manifests;
ANALYZE {iceberg_catalog}.{iceberg_schema}.stim_events;
ANALYZE {iceberg_catalog}.{iceberg_schema}.spike_channel_summary;
ANALYZE {iceberg_catalog}.{iceberg_schema}.wgp_response_features;
ANALYZE {iceberg_catalog}.{iceberg_schema}.high_quality_signal_index;
ANALYZE {iceberg_catalog}.{iceberg_schema}.candidate_signal_index;
ANALYZE {iceberg_catalog}.{iceberg_schema}.assay_quality_summary;
"""


def watsonx_ingest_readme(*, bucket: str = DEFAULT_BUCKET) -> str:
    return f"""# CL1 watsonx.data ingestion assets

Raw native HDF5 recordings remain under `s3://{bucket}/real/` and are the source of truth.
Generated native HDF5 files land under `s3://{bucket}/synthetic/` when uploaded
with the default object-key policy.
watsonx.data should ingest the flat CSV table folders below, because folder ingestion expects
same-schema CSV/Parquet files in a single selected folder:

- `s3://{bucket}/watsonx/tables/recording_manifests/`
- `s3://{bucket}/watsonx/tables/stim_events/`
- `s3://{bucket}/watsonx/tables/spike_channel_summary/`
- `s3://{bucket}/watsonx/tables/wgp_response_features/`
- `s3://{bucket}/watsonx/tables/high_quality_signal_index/`
- `s3://{bucket}/watsonx/tables/candidate_signal_index/`
- `s3://{bucket}/watsonx/tables/assay_quality_summary/`

Recommended flow:

1. Attach the `cl1-real-recordings` COS bucket to watsonx.data.
2. Ingest each flat CSV folder above with header enabled.
3. Create managed Iceberg tables from the landing tables using `cl1_iceberg_ctas.sql`.
4. Keep `provenance`, `recording_s3_uri`, `sha256`, `guideline_version`, and `health_gate`
   in every downstream table so real and synthetic origins remain auditable.

The older nested sidecars under `watsonx/recording_manifests/`, `watsonx/stim_events/`,
`watsonx/spike_channel_summary/`, `watsonx/wgp_response_features/`, and
`watsonx/high_quality_signal_index/`, `watsonx/candidate_signal_index/`, and
`watsonx/assay_quality_summary/` are still written for browsing by
experiment and object path. Use `watsonx/tables/` for ingestion. The
response-feature table is baseline-subtracted and includes p/q values plus
high-quality-signal flags. The signal-index table is the compact trainer-facing
driver/readout map for strict FDR-qualified signals. The candidate-signal table
keeps exploratory non-certified structure separate, and the assay-quality table
labels each recording's training value.
"""


def publish_watsonx_assets(
    *,
    client: Any,
    bucket: str = DEFAULT_BUCKET,
    hive_catalog: str = "hive",
    iceberg_catalog: str = "iceberg",
    landing_schema: str = "cl1_landing",
    iceberg_schema: str = "cl1_core",
) -> dict[str, str]:
    tags = {"object_kind": "watsonx_assets", "schema": "cl1_watsonx_table_assets_v1"}
    assets = {
        f"{WATSONX_ASSET_PREFIX}/table_schemas.json": (
            json.dumps(watsonx_table_schema_document(bucket=bucket), indent=2, sort_keys=True).encode("utf-8"),
            "application/json",
        ),
        f"{WATSONX_ASSET_PREFIX}/cl1_external_tables.sql": (
            watsonx_external_table_sql(bucket=bucket, hive_catalog=hive_catalog, schema=landing_schema).encode("utf-8"),
            "text/plain",
        ),
        f"{WATSONX_ASSET_PREFIX}/cl1_iceberg_ctas.sql": (
            watsonx_iceberg_ctas_sql(
                bucket=bucket,
                hive_catalog=hive_catalog,
                iceberg_catalog=iceberg_catalog,
                landing_schema=landing_schema,
                iceberg_schema=iceberg_schema,
            ).encode("utf-8"),
            "text/plain",
        ),
        f"{WATSONX_ASSET_PREFIX}/README.md": (
            watsonx_ingest_readme(bucket=bucket).encode("utf-8"),
            "text/markdown",
        ),
    }
    for key, (body, content_type) in assets.items():
        client.put_object(
            Bucket=bucket,
            Key=key,
            Body=body,
            ContentType=content_type,
            Metadata={"schema": "cl1_watsonx_table_assets_v1"},
            Tagging=urlencode(tags),
        )
    return {
        "watsonx_table_schema_key": f"{WATSONX_ASSET_PREFIX}/table_schemas.json",
        "watsonx_external_tables_sql_key": f"{WATSONX_ASSET_PREFIX}/cl1_external_tables.sql",
        "watsonx_iceberg_ctas_sql_key": f"{WATSONX_ASSET_PREFIX}/cl1_iceberg_ctas.sql",
        "watsonx_ingest_readme_key": f"{WATSONX_ASSET_PREFIX}/README.md",
    }


def upload_recording(
    path: str | Path,
    *,
    client: Any,
    bucket: str = DEFAULT_BUCKET,
    key_template: str | None = None,
    upload_manifest_sidecar: bool = True,
    upload_watsonx_csv_sidecars: bool = True,
) -> dict[str, str]:
    path = Path(path)
    ok, detail = validate_recording(path)
    if not ok:
        raise ValueError(f"{path}: {detail}")
    meta = cos_metadata(path)
    meta.update(recording_summary(path))
    key = object_key(path, meta, template=key_template)
    tags = object_tags(meta, object_kind="recording")
    client.upload_file(
        str(path),
        bucket,
        key,
        ExtraArgs={"Metadata": meta},
    )
    put_object_tags(client, bucket=bucket, key=key, tags=tags)
    manifest_key = ""
    if upload_manifest_sidecar:
        manifest = manifest_record(path, bucket=bucket, key=key, metadata=meta)
        manifest_key = manifest_object_key(key)
        manifest_tags = object_tags(meta, object_kind="manifest")
        client.put_object(
            Bucket=bucket,
            Key=manifest_key,
            Body=json.dumps(manifest, sort_keys=True).encode("utf-8"),
            ContentType="application/json",
            Metadata={"schema": "cl1_cos_manifest_v1", "provenance": meta.get("provenance", "")},
            Tagging=urlencode(manifest_tags),
        )
    watsonx_keys = {}
    if upload_watsonx_csv_sidecars:
        watsonx_keys = upload_watsonx_sidecars(
            path,
            client=client,
            bucket=bucket,
            key=key,
            manifest_key=manifest_key,
            metadata=meta,
        )
    return {"bucket": bucket, "key": key, "manifest_key": manifest_key, "sha256": sha256_file(path), **watsonx_keys, **meta}


def export_once(
    *,
    recordings_dir: str | Path = DEFAULT_RECORDINGS_DIR,
    state_path: str | Path = DEFAULT_STATE_PATH,
    bucket: str = DEFAULT_BUCKET,
    min_age_s: float = 60.0,
    client: Any | None = None,
    key_template: str | None = None,
    upload_manifest_sidecar: bool = True,
    upload_watsonx_csv_sidecars: bool = True,
    not_before_epoch: float | None = None,
) -> list[dict[str, str]]:
    state = load_state(state_path)
    uploaded = state.setdefault("uploaded", {})
    client = client or build_s3_client()
    results: list[dict[str, str]] = []
    for path in completed_hdf5_files(recordings_dir, min_age_s=min_age_s, not_before_epoch=not_before_epoch):
        digest = sha256_file(path)
        state_key = str(path)
        if uploaded.get(state_key, {}).get("sha256") == digest:
            continue
        result = upload_recording(
            path,
            client=client,
            bucket=bucket,
            key_template=key_template,
            upload_manifest_sidecar=upload_manifest_sidecar,
            upload_watsonx_csv_sidecars=upload_watsonx_csv_sidecars,
        )
        uploaded[state_key] = {
            "sha256": digest,
            "bucket": result["bucket"],
            "key": result["key"],
            "manifest_key": result.get("manifest_key", ""),
            "watsonx_recording_key": result.get("watsonx_recording_key", ""),
            "watsonx_stim_events_key": result.get("watsonx_stim_events_key", ""),
            "watsonx_spike_channel_key": result.get("watsonx_spike_channel_key", ""),
            "watsonx_wgp_response_key": result.get("watsonx_wgp_response_key", ""),
            "watsonx_signal_index_key": result.get("watsonx_signal_index_key", ""),
            "watsonx_candidate_signal_key": result.get("watsonx_candidate_signal_key", ""),
            "watsonx_assay_quality_key": result.get("watsonx_assay_quality_key", ""),
            "watsonx_table_recording_key": result.get("watsonx_table_recording_key", ""),
            "watsonx_table_stim_events_key": result.get("watsonx_table_stim_events_key", ""),
            "watsonx_table_spike_channel_key": result.get("watsonx_table_spike_channel_key", ""),
            "watsonx_table_wgp_response_key": result.get("watsonx_table_wgp_response_key", ""),
            "watsonx_table_signal_index_key": result.get("watsonx_table_signal_index_key", ""),
            "watsonx_table_candidate_signal_key": result.get("watsonx_table_candidate_signal_key", ""),
            "watsonx_table_assay_quality_key": result.get("watsonx_table_assay_quality_key", ""),
            "uploaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        print(f"uploaded {path} -> s3://{result['bucket']}/{result['key']}")
        results.append(result)
    save_state(state, state_path)
    if not results:
        print("no completed new HDF5 recordings to upload")
    return results


def backfill_watsonx_sidecars(
    *,
    recordings_dir: str | Path = DEFAULT_RECORDINGS_DIR,
    recording_paths: Iterable[str | Path] | None = None,
    state_path: str | Path | None = DEFAULT_STATE_PATH,
    bucket: str = DEFAULT_BUCKET,
    min_age_s: float = 0.0,
    client: Any | None = None,
    key_template: str | None = None,
    upload_manifest_sidecar: bool = True,
    upload_watsonx_csv_sidecars: bool = True,
    not_before_epoch: float | None = None,
    only_with_stims: bool = False,
    limit: int | None = None,
) -> list[dict[str, str]]:
    """Backfill manifests and watsonx CSV sidecars without reuploading raw HDF5."""
    client = client or build_s3_client()
    if recording_paths is not None:
        candidates = [Path(path) for path in recording_paths]
    else:
        candidates = completed_hdf5_files(recordings_dir, min_age_s=min_age_s, not_before_epoch=not_before_epoch)

    state = load_state(state_path) if state_path is not None else {"uploaded": {}}
    uploaded = state.setdefault("uploaded", {})
    results: list[dict[str, str]] = []
    for path in candidates:
        path = Path(path)
        if not path.exists() or not path.is_file() or not is_hdf5_path(path):
            continue
        ok, detail = validate_recording(path)
        if not ok:
            raise ValueError(f"{path}: {detail}")
        meta = cos_metadata(path)
        meta.update(recording_summary(path))
        if only_with_stims and int(meta.get("stim_event_count") or 0) <= 0:
            continue
        existing_entry = uploaded.get(str(path), {}) if isinstance(uploaded.get(str(path), {}), dict) else {}
        if key_template is None and existing_entry.get("key"):
            key = str(existing_entry["key"])
        else:
            key = object_key(path, meta, template=key_template)
        manifest_key = manifest_object_key(key)
        if upload_manifest_sidecar:
            manifest = manifest_record(path, bucket=bucket, key=key, metadata=meta)
            manifest_tags = object_tags(meta, object_kind="manifest")
            client.put_object(
                Bucket=bucket,
                Key=manifest_key,
                Body=json.dumps(manifest, sort_keys=True).encode("utf-8"),
                ContentType="application/json",
                Metadata={"schema": "cl1_cos_manifest_v1", "provenance": meta.get("provenance", "")},
                Tagging=urlencode(manifest_tags),
            )
        watsonx_keys = {}
        if upload_watsonx_csv_sidecars:
            watsonx_keys = upload_watsonx_sidecars(
                path,
                client=client,
                bucket=bucket,
                key=key,
                manifest_key=manifest_key,
                metadata=meta,
            )
        digest = sha256_file(path)
        result = {"bucket": bucket, "key": key, "manifest_key": manifest_key, "sha256": digest, **watsonx_keys, **meta}
        uploaded[str(path)] = {
            **uploaded.get(str(path), {}),
            "sha256": digest,
            "bucket": bucket,
            "key": key,
            "manifest_key": manifest_key,
            "watsonx_recording_key": result.get("watsonx_recording_key", ""),
            "watsonx_stim_events_key": result.get("watsonx_stim_events_key", ""),
            "watsonx_spike_channel_key": result.get("watsonx_spike_channel_key", ""),
            "watsonx_wgp_response_key": result.get("watsonx_wgp_response_key", ""),
            "watsonx_signal_index_key": result.get("watsonx_signal_index_key", ""),
            "watsonx_candidate_signal_key": result.get("watsonx_candidate_signal_key", ""),
            "watsonx_assay_quality_key": result.get("watsonx_assay_quality_key", ""),
            "watsonx_table_recording_key": result.get("watsonx_table_recording_key", ""),
            "watsonx_table_stim_events_key": result.get("watsonx_table_stim_events_key", ""),
            "watsonx_table_spike_channel_key": result.get("watsonx_table_spike_channel_key", ""),
            "watsonx_table_wgp_response_key": result.get("watsonx_table_wgp_response_key", ""),
            "watsonx_table_signal_index_key": result.get("watsonx_table_signal_index_key", ""),
            "watsonx_table_candidate_signal_key": result.get("watsonx_table_candidate_signal_key", ""),
            "watsonx_table_assay_quality_key": result.get("watsonx_table_assay_quality_key", ""),
            "sidecars_backfilled_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        print(f"backfilled sidecars for {path} -> s3://{bucket}/{key}")
        results.append(result)
        if limit is not None and len(results) >= int(limit):
            break
    if state_path is not None:
        save_state(state, state_path)
    if not results:
        print("no HDF5 recordings matched sidecar backfill")
    return results


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export native CL1 HDF5 recordings to IBM COS")
    sub = parser.add_subparsers(dest="cmd", required=True)
    exp = sub.add_parser("export-once")
    exp.add_argument("--recordings-dir", default=os.environ.get("CL_RECORDINGS_DIR", DEFAULT_RECORDINGS_DIR))
    exp.add_argument("--state", default=os.environ.get("CL_EXPORT_STATE", DEFAULT_STATE_PATH))
    exp.add_argument("--bucket", default=os.environ.get("COS_BUCKET", DEFAULT_BUCKET))
    exp.add_argument("--min-age-s", type=float, default=float(os.environ.get("CL_EXPORT_MIN_AGE_S", "60")))
    exp.add_argument("--key-template", default=os.environ.get("COS_OBJECT_KEY_TEMPLATE"))
    exp.add_argument("--no-manifest-sidecar", action="store_true")
    exp.add_argument("--no-watsonx-csv-sidecars", action="store_true")
    exp.add_argument("--not-before-epoch", type=float, default=(
        float(os.environ["CL_EXPORT_NOT_BEFORE_EPOCH"])
        if os.environ.get("CL_EXPORT_NOT_BEFORE_EPOCH")
        else None
    ))
    backfill = sub.add_parser("backfill-watsonx-sidecars")
    backfill.add_argument("--recordings-dir", default=os.environ.get("CL_RECORDINGS_DIR", DEFAULT_RECORDINGS_DIR))
    backfill.add_argument("--recording", action="append", default=[], help="Specific HDF5 path to backfill; may be repeated.")
    backfill.add_argument("--state", default=os.environ.get("CL_EXPORT_STATE", DEFAULT_STATE_PATH))
    backfill.add_argument("--bucket", default=os.environ.get("COS_BUCKET", DEFAULT_BUCKET))
    backfill.add_argument("--min-age-s", type=float, default=0.0)
    backfill.add_argument("--key-template", default=os.environ.get("COS_OBJECT_KEY_TEMPLATE"))
    backfill.add_argument("--no-manifest-sidecar", action="store_true")
    backfill.add_argument("--no-watsonx-csv-sidecars", action="store_true")
    backfill.add_argument("--only-with-stims", action="store_true")
    backfill.add_argument("--limit", type=int, default=None)
    backfill.add_argument("--not-before-epoch", type=float, default=(
        float(os.environ["CL_EXPORT_NOT_BEFORE_EPOCH"])
        if os.environ.get("CL_EXPORT_NOT_BEFORE_EPOCH")
        else None
    ))
    assets = sub.add_parser("publish-watsonx-assets")
    assets.add_argument("--bucket", default=os.environ.get("COS_BUCKET", DEFAULT_BUCKET))
    assets.add_argument("--hive-catalog", default=os.environ.get("WATSONX_HIVE_CATALOG", "hive"))
    assets.add_argument("--iceberg-catalog", default=os.environ.get("WATSONX_ICEBERG_CATALOG", "iceberg"))
    assets.add_argument("--landing-schema", default=os.environ.get("WATSONX_LANDING_SCHEMA", "cl1_landing"))
    assets.add_argument("--iceberg-schema", default=os.environ.get("WATSONX_ICEBERG_SCHEMA", "cl1_core"))
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.cmd == "export-once":
        export_once(
            recordings_dir=args.recordings_dir,
            state_path=args.state,
            bucket=args.bucket,
            min_age_s=args.min_age_s,
            key_template=args.key_template,
            upload_manifest_sidecar=not args.no_manifest_sidecar,
            upload_watsonx_csv_sidecars=not args.no_watsonx_csv_sidecars,
            not_before_epoch=args.not_before_epoch,
        )
    elif args.cmd == "backfill-watsonx-sidecars":
        backfill_watsonx_sidecars(
            recordings_dir=args.recordings_dir,
            recording_paths=args.recording or None,
            state_path=args.state,
            bucket=args.bucket,
            min_age_s=args.min_age_s,
            key_template=args.key_template,
            upload_manifest_sidecar=not args.no_manifest_sidecar,
            upload_watsonx_csv_sidecars=not args.no_watsonx_csv_sidecars,
            not_before_epoch=args.not_before_epoch,
            only_with_stims=args.only_with_stims,
            limit=args.limit,
        )
    elif args.cmd == "publish-watsonx-assets":
        keys = publish_watsonx_assets(
            client=build_s3_client(),
            bucket=args.bucket,
            hive_catalog=args.hive_catalog,
            iceberg_catalog=args.iceberg_catalog,
            landing_schema=args.landing_schema,
            iceberg_schema=args.iceberg_schema,
        )
        print(json.dumps(keys, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
