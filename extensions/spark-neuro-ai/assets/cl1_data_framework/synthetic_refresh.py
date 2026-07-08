"""Refresh strict-signal-conditioned synthetic HDF5 from COS sidecars."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

from .hdf5_schema import validate_recording
from .ibm_cos import DEFAULT_BUCKET, build_s3_client, export_once, load_state
from .synthetic import generate_synthetic_from_signal_index, load_signal_templates

DEFAULT_BASE = Path(os.environ.get("CL_EXPORT_BASE", str(Path.home() / "cl-export")))
DEFAULT_STATE_DIR = Path(os.environ.get("CL_EXPORT_STATE_DIR", str(Path.home() / ".local/state/cl-export")))
DEFAULT_SIGNAL_INDEX_DIR = DEFAULT_BASE / "artifacts" / "signal_index_csv"
DEFAULT_SYNTHETIC_DIR = DEFAULT_BASE / "artifacts" / "synthetic_hdf5"
DEFAULT_REFRESH_STATE = DEFAULT_STATE_DIR / "synthetic_refresh.json"


def _read_json(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: str | Path, data: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _flat_key(key: str) -> str:
    return key.strip("/").replace("/", "__")


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def signal_index_keys_from_state(state: dict[str, Any]) -> list[str]:
    keys: set[str] = set()
    for entry in state.get("uploaded", {}).values():
        if not isinstance(entry, dict):
            continue
        key = str(entry.get("watsonx_table_signal_index_key") or entry.get("watsonx_signal_index_key") or "")
        if key:
            keys.add(key)
    return sorted(keys)


def _csv_row_count(path: str | Path) -> int:
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        return sum(1 for _ in csv.DictReader(fh))


def download_signal_index_csvs(
    *,
    client: Any,
    bucket: str,
    keys: Iterable[str],
    out_dir: str | Path,
) -> list[dict[str, Any]]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[dict[str, Any]] = []
    for key in sorted({str(item) for item in keys if str(item)}):
        body = client.get_object(Bucket=bucket, Key=key)["Body"].read()
        path = out_dir / _flat_key(key)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(body)
        tmp.replace(path)
        downloaded.append({
            "bucket": bucket,
            "key": key,
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
            "row_count": _csv_row_count(path),
        })
    return downloaded


def _fingerprint(
    *,
    downloaded: list[dict[str, Any]],
    machines: int,
    duration_s: float,
    fps: float,
    channels: int,
    max_templates: int,
    seed: int,
) -> str:
    payload = {
        "schema": "cl1_synthetic_refresh_fingerprint_v1",
        "signal_index_files": [
            {
                "key": item["key"],
                "sha256": item["sha256"],
                "row_count": item["row_count"],
            }
            for item in downloaded
        ],
        "machines": int(machines),
        "duration_s": float(duration_s),
        "fps": float(fps),
        "channels": int(channels),
        "max_templates": int(max_templates),
        "seed": int(seed),
        "allowed_priorities": ["high", "medium"],
        "require_eligible": True,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _eligible_template_count(paths: list[Path], *, max_templates: int) -> int:
    try:
        return len(load_signal_templates(paths, max_templates=max_templates))
    except ValueError:
        return 0


def refresh_synthetic_from_state(
    *,
    real_state_path: str | Path,
    synthetic_state_path: str | Path,
    signal_index_dir: str | Path = DEFAULT_SIGNAL_INDEX_DIR,
    synthetic_dir: str | Path = DEFAULT_SYNTHETIC_DIR,
    refresh_state_path: str | Path = DEFAULT_REFRESH_STATE,
    bucket: str = DEFAULT_BUCKET,
    machines: int = 3,
    duration_s: float = 120.0,
    fps: float = 25_000.0,
    channels: int = 64,
    seed: int = 20260702,
    max_templates: int = 64,
    upload: bool = True,
    client: Any | None = None,
) -> dict[str, Any]:
    """Build synthetic native HDF5 from strict high-quality signal-index rows.

    Only the `high_quality_signal_index` table is consumed. Exploratory
    candidate rows are deliberately excluded so generated synthetic data is
    derived from FDR-qualified detector evidence only.
    """
    client = client or build_s3_client()
    state = load_state(real_state_path)
    keys = signal_index_keys_from_state(state)
    now = datetime.now(timezone.utc).isoformat()
    if not keys:
        summary = {
            "schema": "cl1_synthetic_refresh_v1",
            "generated_at_utc": now,
            "skipped": True,
            "skip_reason": "no_signal_index_keys_in_real_upload_state",
            "generated_paths": [],
            "uploaded": [],
        }
        _write_json(refresh_state_path, summary)
        return summary

    downloaded = download_signal_index_csvs(client=client, bucket=bucket, keys=keys, out_dir=signal_index_dir)
    csv_paths = [Path(item["path"]) for item in downloaded]
    eligible_count = _eligible_template_count(csv_paths, max_templates=max_templates)
    fingerprint = _fingerprint(
        downloaded=downloaded,
        machines=machines,
        duration_s=duration_s,
        fps=fps,
        channels=channels,
        max_templates=max_templates,
        seed=seed,
    )
    if eligible_count <= 0:
        summary = {
            "schema": "cl1_synthetic_refresh_v1",
            "generated_at_utc": now,
            "skipped": True,
            "skip_reason": "no_eligible_strict_signal_templates",
            "fingerprint": fingerprint,
            "downloaded_signal_index_count": len(downloaded),
            "downloaded_signal_index_rows": sum(int(item["row_count"]) for item in downloaded),
            "eligible_template_count": eligible_count,
            "generated_paths": [],
            "uploaded": [],
        }
        _write_json(refresh_state_path, summary)
        return summary

    synthetic_dir = Path(synthetic_dir)
    synthetic_dir.mkdir(parents=True, exist_ok=True)
    previous = _read_json(refresh_state_path)
    generated_paths: list[str] = []
    for index in range(max(1, int(machines))):
        path = synthetic_dir / f"signal_index_conditioned_{fingerprint[:12]}_machine_{index:03d}.h5"
        if not path.exists() or previous.get("fingerprint") != fingerprint:
            generate_synthetic_from_signal_index(
                path,
                csv_paths,
                machine_id=f"synthetic-template-{fingerprint[:8]}-{index:03d}",
                experiment_id="synthetic_signal_template",
                duration_s=float(duration_s),
                frames_per_second=float(fps),
                channel_count=int(channels),
                seed=int(seed) + (index * 9973),
                max_templates=int(max_templates),
                allowed_priorities=("high", "medium"),
                require_eligible=True,
                overwrite=True,
            )
        ok, detail = validate_recording(path)
        if not ok:
            raise ValueError(f"generated synthetic file failed validation: {path}: {detail}")
        generated_paths.append(str(path))

    uploaded: list[dict[str, str]] = []
    if upload:
        uploaded = export_once(
            recordings_dir=synthetic_dir,
            state_path=synthetic_state_path,
            bucket=bucket,
            min_age_s=0.0,
            client=client,
        )

    summary = {
        "schema": "cl1_synthetic_refresh_v1",
        "generated_at_utc": now,
        "skipped": False,
        "fingerprint": fingerprint,
        "downloaded_signal_index_count": len(downloaded),
        "downloaded_signal_index_rows": sum(int(item["row_count"]) for item in downloaded),
        "eligible_template_count": eligible_count,
        "machines": int(machines),
        "duration_s": float(duration_s),
        "fps": float(fps),
        "channels": int(channels),
        "max_templates": int(max_templates),
        "seed": int(seed),
        "generated_paths": generated_paths,
        "uploaded": uploaded,
        "real_state_path": str(real_state_path),
        "synthetic_state_path": str(synthetic_state_path),
        "signal_index_dir": str(signal_index_dir),
        "synthetic_dir": str(synthetic_dir),
        "template_source": "high_quality_signal_index_strict_only",
    }
    _write_json(refresh_state_path, summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Refresh strict-signal-conditioned synthetic CL1 HDF5.")
    parser.add_argument("--real-state", default=str(DEFAULT_STATE_DIR / "uploaded.json"))
    parser.add_argument("--synthetic-state", default=str(DEFAULT_STATE_DIR / "synthetic_uploaded.json"))
    parser.add_argument("--signal-index-dir", default=str(DEFAULT_SIGNAL_INDEX_DIR))
    parser.add_argument("--synthetic-dir", default=str(DEFAULT_SYNTHETIC_DIR))
    parser.add_argument("--refresh-state", default=str(DEFAULT_REFRESH_STATE))
    parser.add_argument("--bucket", default=os.environ.get("COS_BUCKET", DEFAULT_BUCKET))
    parser.add_argument("--machines", type=int, default=int(os.environ.get("CL_SYNTHETIC_TEMPLATE_MACHINES", "3")))
    parser.add_argument("--duration-s", type=float, default=float(os.environ.get("CL_SYNTHETIC_TEMPLATE_DURATION_S", "120")))
    parser.add_argument("--fps", type=float, default=float(os.environ.get("CL_SYNTHETIC_TEMPLATE_FPS", "25000")))
    parser.add_argument("--channels", type=int, default=int(os.environ.get("CL_SYNTHETIC_TEMPLATE_CHANNELS", "64")))
    parser.add_argument("--seed", type=int, default=int(os.environ.get("CL_SYNTHETIC_TEMPLATE_SEED", "20260702")))
    parser.add_argument("--max-templates", type=int, default=int(os.environ.get("CL_SYNTHETIC_TEMPLATE_MAX_TEMPLATES", "64")))
    parser.add_argument("--no-upload", action="store_true")
    args = parser.parse_args(argv)
    summary = refresh_synthetic_from_state(
        real_state_path=args.real_state,
        synthetic_state_path=args.synthetic_state,
        signal_index_dir=args.signal_index_dir,
        synthetic_dir=args.synthetic_dir,
        refresh_state_path=args.refresh_state,
        bucket=args.bucket,
        machines=args.machines,
        duration_s=args.duration_s,
        fps=args.fps,
        channels=args.channels,
        seed=args.seed,
        max_templates=args.max_templates,
        upload=not args.no_upload,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
