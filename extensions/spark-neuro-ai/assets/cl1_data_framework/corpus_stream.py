"""Stream an assured CL1 corpus as a looping spike timeline for offline training.

This is the SDK-free engine underneath the cl-sdk replay source. Given the assured
recordings (real, quality-gated), it concatenates their spike events into one
virtual timeline and serves any ``read(from_timestamp, frame_count)`` window,
looping so a short corpus can drive an arbitrarily long training session. An
optional Poisson synthetic blend augments volume; real vs synthetic spikes are
counted separately so provenance stays honest.

Keeping this independent of ``cl-sdk`` means it is unit-testable without the SDK;
``experiments/wgp_sdk/corpus_replay_source.py`` is the thin SimulatorDataSource
adapter over it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .preprocess import load_events

DEFAULT_FPS = 25_000
DEFAULT_CHANNELS = 64


class CorpusStream:
    """A looping real-spike timeline built from assured recordings."""

    def __init__(
        self,
        sources: Iterable[str | Path],
        *,
        channel_count: int | None = None,
        fps: int | None = None,
        synthetic_blend_fraction: float = 0.0,
        synthetic_rate_hz: float = 0.0,
        loop: bool = True,
        seed: int = 7,
    ) -> None:
        self.sources = [str(s) for s in sources]
        self.loop = bool(loop)
        self.synthetic_blend_fraction = float(max(0.0, min(1.0, synthetic_blend_fraction)))
        self.synthetic_rate_hz = float(max(0.0, synthetic_rate_hz))
        self.rng = np.random.default_rng(int(seed))

        ts_parts: list[np.ndarray] = []
        ch_parts: list[np.ndarray] = []
        self.segments: list[dict[str, Any]] = []
        cursor = 0
        resolved_fps = fps
        resolved_channels = channel_count or 0

        for source in self.sources:
            events = load_events(source)
            attrs = events["attrs"]
            if resolved_fps is None:
                resolved_fps = int(float(attrs.get("frames_per_second", attrs.get("sampling_frequency", DEFAULT_FPS))))
            resolved_channels = max(resolved_channels, int(float(attrs.get("channel_count", DEFAULT_CHANNELS))))
            ts = np.asarray(events["spikes"]["timestamps"], dtype=np.int64)
            ch = np.asarray(events["spikes"]["channels"], dtype=np.int64)
            if len(ts):
                base = int(ts.min())
                ts = ts - base
                order = np.argsort(ts, kind="stable")
                ts = ts[order]
                ch = ch[order]
                span = int(ts.max()) + 1
            else:
                span = 0
            duration_s = attrs.get("duration_seconds") or attrs.get("duration_s")
            if duration_s:
                try:
                    span = max(span, int(float(duration_s) * float(resolved_fps or DEFAULT_FPS)))
                except (TypeError, ValueError):
                    pass
            if span <= 0:
                continue
            ts_parts.append(ts + cursor)
            ch_parts.append(ch)
            self.segments.append({"source": source, "start_frame": cursor, "span_frames": span, "spike_count": int(len(ts))})
            cursor += span

        self.fps = int(resolved_fps or DEFAULT_FPS)
        self.channel_count = int(resolved_channels or DEFAULT_CHANNELS)
        self.total_frames = int(cursor)
        self._ts = np.concatenate(ts_parts) if ts_parts else np.asarray([], dtype=np.int64)
        self._ch = np.concatenate(ch_parts) if ch_parts else np.asarray([], dtype=np.int64)

        present = sorted({int(c) for c in self._ch.tolist()}) if self._ch.size else list(range(self.channel_count))
        self._active_channels = np.asarray(present or list(range(self.channel_count)), dtype=np.int64)

        self._origin: int | None = None
        self.stats = {"reads": 0, "frames_served": 0, "real_spikes": 0, "synthetic_spikes": 0}

    # -- introspection -------------------------------------------------------
    @property
    def is_empty(self) -> bool:
        return self.total_frames <= 0

    def summary(self) -> dict[str, Any]:
        return {
            "source_count": len(self.segments),
            "channel_count": self.channel_count,
            "fps": self.fps,
            "total_frames": self.total_frames,
            "total_seconds": round(self.total_frames / self.fps, 6) if self.fps else 0.0,
            "real_spike_events": int(self._ts.size),
            "active_channel_count": int(self._active_channels.size),
            "loop": self.loop,
            "synthetic_blend_fraction": self.synthetic_blend_fraction,
            "synthetic_rate_hz": self.synthetic_rate_hz,
        }

    # -- streaming -----------------------------------------------------------
    def _real_window(self, virtual_start: int, frame_count: int, emit_base: int) -> tuple[np.ndarray, np.ndarray]:
        """Real spikes for [virtual_start, virtual_start+frame_count), rebased to emit_base.

        Walks across loop boundaries so any frame_count is served, tiling the
        corpus as needed when looping is enabled.
        """
        if self._ts.size == 0 or self.total_frames <= 0:
            return np.asarray([], dtype=np.int64), np.asarray([], dtype=np.int64)
        out_ts: list[np.ndarray] = []
        out_ch: list[np.ndarray] = []
        filled = 0
        pos = virtual_start % self.total_frames
        while filled < frame_count:
            take = min(frame_count - filled, self.total_frames - pos)
            lo = int(np.searchsorted(self._ts, pos, side="left"))
            hi = int(np.searchsorted(self._ts, pos + take, side="left"))
            if hi > lo:
                out_ts.append(self._ts[lo:hi] - pos + emit_base + filled)
                out_ch.append(self._ch[lo:hi])
            filled += take
            pos = (pos + take) % self.total_frames
            if not self.loop:
                break
        if not out_ts:
            return np.asarray([], dtype=np.int64), np.asarray([], dtype=np.int64)
        return np.concatenate(out_ts), np.concatenate(out_ch)

    def _synthetic_window(self, frame_count: int, emit_base: int) -> tuple[np.ndarray, np.ndarray]:
        rate = self.synthetic_rate_hz * self.synthetic_blend_fraction
        if rate <= 0 or frame_count <= 0 or self._active_channels.size == 0:
            return np.asarray([], dtype=np.int64), np.asarray([], dtype=np.int64)
        n_active = int(self._active_channels.size)
        p = (rate / float(self.fps)) / float(n_active)
        p = min(max(p, 0.0), 1.0)
        hits = self.rng.random((frame_count, n_active)) < p
        frames, cols = np.nonzero(hits)
        if frames.size == 0:
            return np.asarray([], dtype=np.int64), np.asarray([], dtype=np.int64)
        return frames.astype(np.int64) + emit_base, self._active_channels[cols]

    def read(self, from_timestamp: int, frame_count: int) -> list[tuple[int, int]]:
        """Return ``[(timestamp, channel), ...]`` for a read window, timestamps in range."""
        from_timestamp = int(from_timestamp)
        frame_count = int(frame_count)
        if frame_count <= 0:
            return []
        if self._origin is None:
            self._origin = from_timestamp
        virtual_start = from_timestamp - self._origin

        real_ts, real_ch = self._real_window(virtual_start, frame_count, from_timestamp)
        syn_ts, syn_ch = self._synthetic_window(frame_count, from_timestamp)

        self.stats["reads"] += 1
        self.stats["frames_served"] += frame_count
        self.stats["real_spikes"] += int(real_ts.size)
        self.stats["synthetic_spikes"] += int(syn_ts.size)

        if real_ts.size == 0 and syn_ts.size == 0:
            return []
        all_ts = np.concatenate([real_ts, syn_ts])
        all_ch = np.concatenate([real_ch, syn_ch])
        order = np.argsort(all_ts, kind="stable")
        return [(int(t), int(c)) for t, c in zip(all_ts[order].tolist(), all_ch[order].tolist())]

    def reset(self) -> None:
        self._origin = None
        self.stats = {"reads": 0, "frames_served": 0, "real_spikes": 0, "synthetic_spikes": 0}

    # -- constructors --------------------------------------------------------
    @classmethod
    def from_manifest(cls, manifest: dict[str, Any] | str | Path, **kwargs: Any) -> "CorpusStream":
        """Build from an ``cl1_assured_corpus_v1`` manifest (dict or JSON path)."""
        if isinstance(manifest, (str, Path)):
            import json

            manifest = json.loads(Path(manifest).read_text(encoding="utf-8"))
        sources = [item["source"] for item in manifest.get("assured", [])]
        return cls(sources, **kwargs)
