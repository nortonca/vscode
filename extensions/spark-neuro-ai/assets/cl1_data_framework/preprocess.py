"""Preprocess native CL1 HDF5 recordings for downstream ML use."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .hdf5_schema import SCHEMA_VERSION, cos_metadata, is_hdf5_path, recording_summary, validate_recording

PREPROCESSED_SCHEMA = "cl1_preprocessed_windows_hdf5_v1"
QUALITY_SCHEMA = "cl1_preprocessed_quality_v1"


def _require_h5py():
    try:
        import h5py  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("preprocessing requires h5py") from exc
    return h5py


def load_events(path: str | Path) -> dict[str, Any]:
    h5py = _require_h5py()
    ok, detail = validate_recording(path)
    if not ok:
        raise ValueError(detail)
    with h5py.File(path, "r") as h5:
        attrs = {str(k): h5.attrs[k] for k in h5.attrs}
        if "spikes/timestamps" in h5 and "spikes/channels" in h5:
            spikes = {
                "timestamps": h5["spikes/timestamps"][:].astype(np.int64),
                "channels": h5["spikes/channels"][:].astype(np.int16),
            }
        else:
            native_spikes = h5["spikes"][:]
            names = native_spikes.dtype.names or ()
            spikes = {
                "timestamps": native_spikes["timestamp"].astype(np.int64) if "timestamp" in names else np.array([], dtype=np.int64),
                "channels": native_spikes["channel"].astype(np.int16) if "channel" in names else np.array([], dtype=np.int16),
            }

        if "stim/timestamps" in h5:
            stim = {
                "timestamps": h5["stim/timestamps"][:].astype(np.int64),
                "channels": h5["stim/channels"][:].astype(np.int16) if "stim/channels" in h5 else np.array([], dtype=np.int16),
            }
        elif "stims" in h5:
            native_stims = h5["stims"][:]
            names = native_stims.dtype.names or ()
            stim = {
                "timestamps": native_stims["timestamp"].astype(np.int64) if "timestamp" in names else np.array([], dtype=np.int64),
                "channels": native_stims["channel"].astype(np.int16) if "channel" in names else np.array([], dtype=np.int16),
            }
        else:
            stim = {"timestamps": np.array([], dtype=np.int64), "channels": np.array([], dtype=np.int16)}
    return {"attrs": attrs, "spikes": spikes, "stim": stim}


def _window_counts(
    timestamps: np.ndarray,
    channels: np.ndarray,
    *,
    start: int,
    end: int,
    bin_frames: int,
    channel_count: int,
) -> np.ndarray:
    n_bins = max(1, int(np.ceil((int(end) - int(start)) / max(1, int(bin_frames)))))
    counts = np.zeros((n_bins, int(channel_count)), dtype=np.float32)
    mask = (timestamps >= int(start)) & (timestamps < int(end))
    rel = timestamps[mask] - int(start)
    bins = np.minimum((rel // int(bin_frames)).astype(np.int64), n_bins - 1)
    chs = channels[mask].astype(np.int64)
    valid = (chs >= 0) & (chs < int(channel_count))
    np.add.at(counts, (bins[valid], chs[valid]), 1.0)
    return counts


def build_windows(
    path: str | Path,
    *,
    bin_ms: float = 20.0,
    window_s: float = 1.0,
    pre_stim_s: float = 0.5,
    post_stim_s: float = 0.5,
) -> dict[str, Any]:
    """Return binned count windows from a native CL1 HDF5 file.

    Stimulus recordings produce one window per stim around the event. Resting
    recordings produce non-overlapping sequential windows.
    """
    events = load_events(path)
    attrs = events["attrs"]
    fps = float(attrs.get("frames_per_second", attrs.get("sampling_frequency")))
    channel_count = int(attrs["channel_count"])
    bin_frames = max(1, int(round(float(bin_ms) / 1000.0 * fps)))
    timestamps = events["spikes"]["timestamps"]
    channels = events["spikes"]["channels"]
    stim_ts = events["stim"]["timestamps"]
    stim_ch = events["stim"]["channels"]
    windows: list[np.ndarray] = []
    labels: list[dict[str, Any]] = []

    if len(stim_ts):
        pre = int(float(pre_stim_s) * fps)
        post = int(float(post_stim_s) * fps)
        for i, ts in enumerate(stim_ts):
            start = int(ts) - pre
            end = int(ts) + post
            windows.append(_window_counts(
                timestamps,
                channels,
                start=start,
                end=end,
                bin_frames=bin_frames,
                channel_count=channel_count,
            ))
            labels.append({
                "mode": "stim_locked",
                "stim_channel": int(stim_ch[i]) if i < len(stim_ch) else -1,
                "stim_timestamp": int(ts),
            })
    else:
        if len(timestamps):
            end_frame = int(timestamps.max()) + 1
        else:
            end_frame = int(float(window_s) * fps)
        win = max(1, int(float(window_s) * fps))
        for start in range(0, end_frame, win):
            windows.append(_window_counts(
                timestamps,
                channels,
                start=start,
                end=start + win,
                bin_frames=bin_frames,
                channel_count=channel_count,
            ))
            labels.append({"mode": "resting", "start_frame": int(start), "end_frame": int(start + win)})

    max_bins = max(w.shape[0] for w in windows) if windows else 1
    tensor = np.zeros((len(windows), max_bins, channel_count), dtype=np.float32)
    for i, window in enumerate(windows):
        tensor[i, : window.shape[0], :] = window
    return {
        "counts": tensor,
        "labels": labels,
        "attrs": {k: str(v) for k, v in attrs.items()},
        "bin_ms": float(bin_ms),
    }


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        return _text(value.item())
    return str(value)


def _bool_text(value: Any) -> bool:
    return _text(value).strip().lower() in {"1", "true", "yes", "on"}


def _float_or_nan(value: Any) -> float:
    text = _text(value).strip()
    if text in {"", "None", "nan"}:
        return float("nan")
    try:
        parsed = float(text)
    except ValueError:
        return float("nan")
    return parsed if np.isfinite(parsed) else float("nan")


def _training_lane(metadata: dict[str, Any]) -> str:
    provenance = _text(metadata.get("provenance"))
    mode = _text(metadata.get("recording_mode"))
    quality = _text(metadata.get("data_quality_tier"))
    template_source = _text(metadata.get("synthetic_template_source"))
    if provenance == "synthetic_generated":
        if template_source == "high_quality_signal_index":
            return "synthetic_template_conditioned"
        return "synthetic_generic"
    if quality == "real_cl_native_stim_assay" or mode == "wgp_lite":
        return "real_wgp_assay"
    if quality == "real_cl_native_resting" or mode == "resting":
        return "real_resting_context"
    return "needs_review"


def _training_quality(metadata: dict[str, Any]) -> tuple[float, bool, str]:
    lane = _training_lane(metadata)
    score_by_lane = {
        "real_wgp_assay": 1.0,
        "real_resting_context": 0.82,
        "synthetic_template_conditioned": 0.68,
        "synthetic_generic": 0.50,
        "needs_review": 0.0,
    }
    score = float(score_by_lane.get(lane, 0.0))
    status = _text(metadata.get("wgp_recovery_status"))
    if status == "recovered_clean_window":
        score = min(1.0, score + 0.03)
    elif status == "fatigued_extend_rest":
        score = min(score, 0.45)
    elif status == "hyperexcitable_halt_future_stim":
        score = 0.0

    provenance = _text(metadata.get("provenance"))
    eligible = score >= 0.5 and provenance in {"real_recording", "synthetic_generated"}
    if lane == "needs_review":
        eligible = False
    return score, eligible, lane


def source_training_record(source: str | Path, attrs: dict[str, Any]) -> dict[str, Any]:
    """Return normalized trainer-facing metadata for one source HDF5."""
    metadata: dict[str, Any] = {}
    metadata.update(cos_metadata(source))
    metadata.update(recording_summary(source))
    metadata.update({str(key): _text(value) for key, value in attrs.items()})
    score, eligible, lane = _training_quality(metadata)
    recovery_ratio = _float_or_nan(metadata.get("wgp_recovery_sfr_ratio"))
    return {
        "source": str(source),
        "provenance": _text(metadata.get("provenance")),
        "synthetic": _bool_text(metadata.get("synthetic")),
        "device_id": _text(metadata.get("device_id")),
        "experiment_id": _text(metadata.get("experiment_id")),
        "recording_mode": _text(metadata.get("recording_mode")),
        "protocol": _text(metadata.get("protocol")),
        "schema": _text(metadata.get("schema")),
        "data_quality_tier": _text(metadata.get("data_quality_tier")),
        "guideline_version": _text(metadata.get("guideline_version")),
        "health_gate": _text(metadata.get("health_gate")),
        "wgp_recovery_sfr_ratio": recovery_ratio if np.isfinite(recovery_ratio) else None,
        "wgp_recovery_status": _text(metadata.get("wgp_recovery_status")),
        "training_lane": lane,
        "training_quality_score": score,
        "training_eligible": eligible,
    }


def _write_string_dataset(h5: Any, name: str, values: list[str], dtype: Any) -> None:
    h5.create_dataset(name, data=np.asarray(values, dtype=object), dtype=dtype)


def preprocess_to_hdf5(
    sources: Iterable[str | Path],
    out_path: str | Path,
    *,
    bin_ms: float = 20.0,
    window_s: float = 1.0,
) -> Path:
    """Write a generalized ML-ready HDF5 file from native real/synthetic sources."""
    h5py = _require_h5py()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_counts: list[np.ndarray] = []
    all_labels: list[dict[str, Any]] = []
    source_attrs: list[dict[str, Any]] = []
    source_records: list[dict[str, Any]] = []
    window_source_indices: list[int] = []
    for source_index, source in enumerate(sources):
        built = build_windows(source, bin_ms=bin_ms, window_s=window_s)
        all_counts.append(built["counts"])
        training_record = source_training_record(source, built["attrs"])
        for label in built["labels"]:
            all_labels.append({"source": str(source), "source_index": source_index, **label})
            window_source_indices.append(source_index)
        source_attrs.append({"source": str(source), **built["attrs"]})
        source_records.append(training_record)
    if not all_counts:
        raise ValueError("no source recordings provided")
    channel_count = max(c.shape[2] for c in all_counts)
    max_bins = max(c.shape[1] for c in all_counts)
    n = sum(c.shape[0] for c in all_counts)
    counts = np.zeros((n, max_bins, channel_count), dtype=np.float32)
    source_index_arr = np.asarray(window_source_indices, dtype=np.int32)
    window_mode = [_text(label.get("mode")) for label in all_labels]
    stim_channels = np.asarray([int(label.get("stim_channel", -1)) for label in all_labels], dtype=np.int32)
    stim_timestamps = np.asarray([int(label.get("stim_timestamp", -1)) for label in all_labels], dtype=np.int64)
    source_quality = np.asarray([float(record["training_quality_score"]) for record in source_records], dtype=np.float32)
    window_quality = source_quality[source_index_arr] if len(source_index_arr) else np.asarray([], dtype=np.float32)
    source_eligible = np.asarray([bool(record["training_eligible"]) for record in source_records], dtype=np.bool_)
    window_eligible = source_eligible[source_index_arr] if len(source_index_arr) else np.asarray([], dtype=np.bool_)
    quality_summary = {
        "quality_schema": QUALITY_SCHEMA,
        "source_count": int(len(source_records)),
        "window_count": int(n),
        "eligible_source_count": int(source_eligible.sum()),
        "eligible_window_count": int(window_eligible.sum()),
        "lane_counts": dict(sorted(Counter(record["training_lane"] for record in source_records).items())),
        "provenance_counts": dict(sorted(Counter(record["provenance"] for record in source_records).items())),
        "min_window_training_quality_score": float(window_quality.min()) if window_quality.size else None,
        "max_window_training_quality_score": float(window_quality.max()) if window_quality.size else None,
    }
    idx = 0
    for arr in all_counts:
        counts[idx: idx + arr.shape[0], : arr.shape[1], : arr.shape[2]] = arr
        idx += arr.shape[0]
    with h5py.File(out_path, "w") as h5:
        json_dtype = h5py.string_dtype(encoding="utf-8")
        h5.attrs["schema"] = PREPROCESSED_SCHEMA
        h5.attrs["source_schema"] = SCHEMA_VERSION
        h5.attrs["quality_schema"] = QUALITY_SCHEMA
        h5.attrs["bin_ms"] = float(bin_ms)
        h5.attrs["window_count"] = int(n)
        h5.attrs["source_count"] = int(len(source_records))
        h5.attrs["eligible_window_count"] = int(window_eligible.sum())
        h5.create_dataset("counts", data=counts, compression="gzip")
        h5.create_dataset("window_source_index", data=source_index_arr, compression="gzip")
        _write_string_dataset(h5, "window_mode", window_mode, json_dtype)
        h5.create_dataset("window_stim_channel", data=stim_channels, compression="gzip")
        h5.create_dataset("window_stim_timestamp", data=stim_timestamps, compression="gzip")
        h5.create_dataset("window_training_quality_score", data=window_quality, compression="gzip")
        h5.create_dataset("window_training_eligible", data=window_eligible, compression="gzip")
        _write_string_dataset(h5, "source_path", [record["source"] for record in source_records], json_dtype)
        _write_string_dataset(h5, "source_provenance", [record["provenance"] for record in source_records], json_dtype)
        h5.create_dataset("source_synthetic", data=np.asarray([record["synthetic"] for record in source_records], dtype=np.bool_))
        _write_string_dataset(h5, "source_data_quality_tier", [record["data_quality_tier"] for record in source_records], json_dtype)
        _write_string_dataset(h5, "source_training_lane", [record["training_lane"] for record in source_records], json_dtype)
        h5.create_dataset("source_training_quality_score", data=source_quality)
        h5.create_dataset("source_training_eligible", data=source_eligible)
        h5.create_dataset(
            "source_wgp_recovery_sfr_ratio",
            data=np.asarray([_float_or_nan(record["wgp_recovery_sfr_ratio"]) for record in source_records], dtype=np.float32),
        )
        _write_string_dataset(h5, "source_wgp_recovery_status", [record["wgp_recovery_status"] for record in source_records], json_dtype)
        h5.create_dataset("labels_json", data=json.dumps(all_labels, sort_keys=True), dtype=json_dtype)
        h5.create_dataset("sources_json", data=json.dumps(source_attrs, sort_keys=True), dtype=json_dtype)
        h5.create_dataset("source_training_records_json", data=json.dumps(source_records, sort_keys=True), dtype=json_dtype)
        h5.create_dataset("quality_summary_json", data=json.dumps(quality_summary, sort_keys=True), dtype=json_dtype)
    return out_path


def _expand_sources(values: Iterable[str | Path]) -> list[Path]:
    sources: list[Path] = []
    for value in values:
        path = Path(value)
        if path.is_dir():
            sources.extend(sorted(item for item in path.rglob("*") if item.is_file() and is_hdf5_path(item)))
        else:
            sources.append(path)
    return sources


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Preprocess CL1 native HDF5 files into ML-ready window tensors.")
    parser.add_argument("sources", nargs="+", help="HDF5 files or directories to expand recursively.")
    parser.add_argument("--out", required=True, help="Output preprocessed HDF5 path.")
    parser.add_argument("--bin-ms", type=float, default=20.0)
    parser.add_argument("--window-s", type=float, default=1.0)
    args = parser.parse_args(argv)
    sources = _expand_sources(args.sources)
    if not sources:
        raise SystemExit("no HDF5 sources found")
    out = preprocess_to_hdf5(sources, args.out, bin_ms=args.bin_ms, window_s=args.window_s)
    print(json.dumps({"out": str(out), "source_count": len(sources)}, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
