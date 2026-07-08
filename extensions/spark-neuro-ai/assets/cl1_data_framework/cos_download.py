"""Read CL1 recordings and watsonx annotation sidecars back down from IBM COS.

This is the read-down complement to ``ibm_cos`` (which is upload-only). It lets an
offline training box pull the accumulated Assay -> IBM volumes into a local corpus
for the data-assurance pipeline, without the trainer becoming the source of truth.

Two discovery modes:

- state-driven: reuse a local ``uploaded.json`` (exact object keys + sha256, so
  downloads are checksum-verified and precise).
- bucket-listing: ``list_objects_v2`` under a prefix, for a box that only has COS
  credentials and no device state file. Metadata comes from the JSON manifests.

Real recordings keep ``provenance=real_recording``; nothing here relabels data.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Iterable

from .hdf5_schema import HDF5_SUFFIXES, is_hdf5_path, sha256_file
from .ibm_cos import (
    DEFAULT_BUCKET,
    build_s3_client,
    load_state,
    manifest_object_key,
    watsonx_signal_index_object_key,
    watsonx_spike_channel_object_key,
    watsonx_stim_events_object_key,
    watsonx_wgp_response_object_key,
)

DOWNLOAD_MANIFEST_SCHEMA = "cl1_cos_download_manifest_v1"


def _read_object_bytes(client: Any, *, bucket: str, key: str) -> bytes:
    """Read a whole object into memory. Recordings here are ~MB-scale HDF5."""
    return client.get_object(Bucket=bucket, Key=key)["Body"].read()


def list_recording_keys(
    client: Any,
    *,
    bucket: str = DEFAULT_BUCKET,
    prefix: str = "real/",
    suffixes: Iterable[str] = tuple(HDF5_SUFFIXES),
) -> list[str]:
    """List recording object keys under a prefix using paginated list_objects_v2."""
    wanted = tuple(s.lower() for s in suffixes)
    keys: list[str] = []
    token: str | None = None
    while True:
        kwargs: dict[str, Any] = {"Bucket": bucket, "Prefix": prefix}
        if token:
            kwargs["ContinuationToken"] = token
        response = client.list_objects_v2(**kwargs)
        for obj in response.get("Contents", []) or []:
            key = str(obj.get("Key", ""))
            if key.lower().endswith(wanted):
                keys.append(key)
        if response.get("IsTruncated") and response.get("NextContinuationToken"):
            token = response["NextContinuationToken"]
        else:
            break
    return sorted(keys)


def _sidecar_keys(recording_key: str) -> dict[str, str]:
    """The manifest + watsonx annotation object keys derived from a recording key."""
    return {
        "manifest": manifest_object_key(recording_key),
        "stim_events": watsonx_stim_events_object_key(recording_key),
        "spike_channel_summary": watsonx_spike_channel_object_key(recording_key),
        "wgp_response_features": watsonx_wgp_response_object_key(recording_key),
        "high_quality_signal_index": watsonx_signal_index_object_key(recording_key),
    }


def download_recording(
    client: Any,
    *,
    bucket: str,
    key: str,
    out_dir: str | Path,
    expected_sha256: str | None = None,
    with_sidecars: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Download one recording (mirroring its key under out_dir) plus annotations.

    Returns a record with the local path, verification status, and which sidecars
    were retrieved. A checksum mismatch raises; a missing sidecar is tolerated.
    """
    out_dir = Path(out_dir)
    dest = out_dir / key
    dest.parent.mkdir(parents=True, exist_ok=True)

    verified = None
    if dest.exists() and not overwrite:
        local_digest = sha256_file(dest)
        if expected_sha256 is None or local_digest == expected_sha256:
            verified = expected_sha256 is not None
            return {
                "key": key,
                "path": str(dest),
                "bytes": dest.stat().st_size,
                "sha256": local_digest,
                "verified": verified,
                "reused_local": True,
                "sidecars": {},
            }

    body = _read_object_bytes(client, bucket=bucket, key=key)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(body)
    digest = sha256_file(tmp)
    if expected_sha256 is not None and digest != expected_sha256:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"checksum mismatch for {key}: expected {expected_sha256}, got {digest}")
    tmp.replace(dest)
    verified = expected_sha256 is not None

    sidecars: dict[str, str] = {}
    if with_sidecars:
        for kind, sidecar_key in _sidecar_keys(key).items():
            try:
                sidecar_bytes = _read_object_bytes(client, bucket=bucket, key=sidecar_key)
            except Exception:  # noqa: BLE001 - sidecar is optional; absence is not fatal
                continue
            sidecar_dest = out_dir / sidecar_key
            sidecar_dest.parent.mkdir(parents=True, exist_ok=True)
            sidecar_dest.write_bytes(sidecar_bytes)
            sidecars[kind] = str(sidecar_dest)

    return {
        "key": key,
        "path": str(dest),
        "bytes": dest.stat().st_size,
        "sha256": digest,
        "verified": verified,
        "reused_local": False,
        "sidecars": sidecars,
    }


def _keys_from_state(state: dict[str, Any], *, provenance_prefix: str) -> list[tuple[str, str | None]]:
    """Extract (recording_key, sha256) pairs from an uploaded.json state dict."""
    uploaded = state.get("uploaded", {}) if isinstance(state, dict) else {}
    pairs: list[tuple[str, str | None]] = []
    for entry in uploaded.values():
        if not isinstance(entry, dict):
            continue
        key = str(entry.get("key", ""))
        if not key or not key.startswith(provenance_prefix):
            continue
        pairs.append((key, entry.get("sha256") or None))
    return sorted(set(pairs))


def download_corpus(
    *,
    out_dir: str | Path,
    bucket: str = DEFAULT_BUCKET,
    client: Any | None = None,
    state_path: str | Path | None = None,
    prefix: str = "real/",
    with_sidecars: bool = True,
    limit: int | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Download a corpus of recordings + annotations from COS into out_dir.

    If ``state_path`` is given, downloads are driven by that upload state (exact
    keys + checksum verification). Otherwise recordings are discovered by listing
    the bucket under ``prefix``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    client = client or build_s3_client()

    if state_path is not None:
        pairs = _keys_from_state(load_state(state_path), provenance_prefix=prefix)
        discovery = "upload_state"
    else:
        pairs = [(key, None) for key in list_recording_keys(client, bucket=bucket, prefix=prefix)]
        discovery = "bucket_listing"

    if limit is not None:
        pairs = pairs[: int(limit)]

    downloaded: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for key, expected in pairs:
        try:
            downloaded.append(
                download_recording(
                    client,
                    bucket=bucket,
                    key=key,
                    out_dir=out_dir,
                    expected_sha256=expected,
                    with_sidecars=with_sidecars,
                    overwrite=overwrite,
                )
            )
        except Exception as exc:  # noqa: BLE001 - record and continue the batch
            errors.append({"key": key, "error": f"{type(exc).__name__}: {exc}"})

    manifest = {
        "schema": DOWNLOAD_MANIFEST_SCHEMA,
        "bucket": bucket,
        "prefix": prefix,
        "discovery": discovery,
        "out_dir": str(out_dir),
        "requested_count": len(pairs),
        "downloaded_count": len(downloaded),
        "reused_local_count": sum(1 for d in downloaded if d.get("reused_local")),
        "verified_count": sum(1 for d in downloaded if d.get("verified")),
        "total_bytes": sum(int(d.get("bytes", 0)) for d in downloaded),
        "error_count": len(errors),
        "downloaded": downloaded,
        "errors": errors,
    }
    manifest_path = out_dir / "cos_download_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def downloaded_recording_paths(out_dir: str | Path) -> list[Path]:
    """Local native-HDF5 recordings under a corpus download directory."""
    out_dir = Path(out_dir)
    return sorted(p for p in out_dir.rglob("*") if p.is_file() and is_hdf5_path(p))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download CL1 recordings + watsonx annotations from IBM COS.")
    parser.add_argument("--out-dir", required=True, help="Local corpus directory to download into.")
    parser.add_argument("--bucket", default=os.environ.get("COS_BUCKET", DEFAULT_BUCKET))
    parser.add_argument("--prefix", default="real/", help="Object key prefix (default real/).")
    parser.add_argument("--state", default=None, help="Optional uploaded.json for checksum-verified state-driven download.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-sidecars", action="store_true", help="Skip manifest/watsonx annotation sidecars.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    manifest = download_corpus(
        out_dir=args.out_dir,
        bucket=args.bucket,
        state_path=args.state,
        prefix=args.prefix,
        with_sidecars=not args.no_sidecars,
        limit=args.limit,
        overwrite=args.overwrite,
    )
    print(json.dumps({k: v for k, v in manifest.items() if k not in {"downloaded", "errors"}}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
