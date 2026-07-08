"""Local CL1-style visualizer / front-end for the simulated neural API.

Serves a dark, CL1-like MEA activity visualizer backed by either a dependency-free
synthetic spike source (reactive to click-to-stimulate) or a replay of an assured
corpus (``cl1_data_framework.corpus_stream``). It uses only the Python standard
library for HTTP, so it runs anywhere without ``cl-sdk``.

It lets users watch live MEA activity, inject stimulations and see the closed-loop
response, and debug training pipelines before touching real hardware -- or run it
as a pure synthetic-data source.

    python -m cl1_data_framework.viz_server --port 8700
    python -m cl1_data_framework.viz_server --corpus artifacts/assured_corpus.json

Then open http://127.0.0.1:8700 in a browser.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

RESERVED_CHANNELS = {0, 4, 7, 56, 63}
CLIENT_HTML = Path(__file__).with_name("viz_client.html")
DEVICE_ID = "CL1-SIM"
GRID = 8


class NeuralSim:
    """Thread-safe rolling MEA activity model driving the visualizer.

    Synthetic mode: Poisson baseline with a spatial activity hotspot plus a
    decaying evoked response to injected stims (closed-loop feedback). Corpus
    mode: replays real assured spikes and treats stim-evoked bumps as synthetic
    augmentation, so provenance stays honest in the stats.
    """

    def __init__(self, *, channel_count: int = 64, window_ms: float = 7000.0, seed: int = 7,
                 corpus_manifest: str | None = None, model: dict[str, Any] | None = None) -> None:
        self.channel_count = int(channel_count)
        self.window_ms = float(window_ms)
        self.fps = 25_000
        self.rng = np.random.default_rng(int(seed))
        self.lock = threading.RLock()
        self.clock_ms = 0.0
        self.paused = False
        self.model = model
        self.stim_response: dict[str, list] = (model or {}).get("stim_response", {})
        self.model_burst_rate = float((model or {}).get("burst_rate_hz") or 0.6)
        self.model_burst_gain = float((model or {}).get("burst_gain") or 6.0)
        if model:
            self.channel_count = int(model.get("channel_count", self.channel_count))
        self.spikes: list[list[tuple[float, int]]] = [[] for _ in range(self.channel_count)]
        self.stims: list[tuple[float, int, float]] = []
        self.responses: list[dict[str, Any]] = []
        self.real_total = 0
        self.syn_total = 0
        self.stim_total = 0
        self.mode = "model" if model else ("corpus" if corpus_manifest else "synthetic")
        self.corpus = None
        self._corpus_frame = 0
        if corpus_manifest and not model:
            from .corpus_stream import CorpusStream  # lazy: only verbatim-replay mode needs h5py

            self.corpus = CorpusStream.from_manifest(corpus_manifest, loop=True)
            self.fps = self.corpus.fps
            self.channel_count = max(self.channel_count, self.corpus.channel_count)
            self.spikes = [[] for _ in range(self.channel_count)]
        self.base_rates = self._seed_rates()
        self.next_burst_ms = 1200.0

    def _seed_rates(self) -> np.ndarray:
        if self.model is not None:
            arr = np.asarray(self.model.get("base_rate_hz", []), dtype=float)
            rates = np.zeros(self.channel_count)
            rates[: min(len(arr), self.channel_count)] = arr[: self.channel_count]
            for ch in RESERVED_CHANNELS:
                if ch < self.channel_count:
                    rates[ch] = 0.0
            return rates
        rates = np.full(self.channel_count, 0.4)
        hubs = {18: 7.0, 19: 5.0, 20: 6.0, 27: 8.0, 33: 3.0, 44: 4.0}
        for hub, rate in hubs.items():
            if hub >= self.channel_count or hub in RESERVED_CHANNELS:
                continue
            rates[hub] = rate
            r, c = divmod(hub, GRID)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < GRID and 0 <= nc < GRID:
                        n = nr * GRID + nc
                        if n < self.channel_count and n not in RESERVED_CHANNELS:
                            rates[n] = max(rates[n], rate * 0.5)
        for ch in RESERVED_CHANNELS:
            if ch < self.channel_count:
                rates[ch] = 0.0
        return rates

    def _emit(self, ch: int, t_ms: float, prov: int) -> None:
        self.spikes[ch].append((t_ms, prov))
        if prov == 0:
            self.real_total += 1
        else:
            self.syn_total += 1

    def stimulate(self, channel: int, amplitude_uA: float = 0.25) -> bool:
        with self.lock:
            channel = int(channel)
            if channel in RESERVED_CHANNELS or not (0 <= channel < self.channel_count):
                return False
            self.stims.append((self.clock_ms, channel, float(amplitude_uA)))
            self.stim_total += 1
            if self.corpus is not None:
                return True  # verbatim-replay mode stays real-only (marker only)
            affected: dict[int, float] = {}
            resp = self.stim_response.get(str(channel)) if self.model is not None else None
            if resp:
                # DATA-GROUNDED response: excite the channels the real culture excited
                # when this electrode was stimulated (evoked Hz -> a visible rate bump).
                for ch_r, delta in resp:
                    ch_r = int(ch_r)
                    if 0 <= ch_r < self.channel_count and ch_r not in RESERVED_CHANNELS and float(delta) > 0:
                        affected[ch_r] = float(delta) * 6.0
            else:
                # no model / uncharacterised channel: generic local excitation
                r, c = divmod(channel, GRID)
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < GRID and 0 <= nc < GRID:
                            n = nr * GRID + nc
                            if n < self.channel_count and n not in RESERVED_CHANNELS:
                                affected[n] = 55.0 if n == channel else 28.0
            if affected:
                self.responses.append({"until": self.clock_ms + 320.0, "t0": self.clock_ms, "tau": 120.0, "rates": affected})
            return True

    def tick(self, dt_ms: float) -> None:
        with self.lock:
            if self.paused or dt_ms <= 0:
                return
            self.clock_ms += dt_ms
            now = self.clock_ms
            if self.corpus is not None:
                dframes = int(dt_ms / 1000.0 * self.fps)
                if dframes > 0:
                    for t_frame, ch in self.corpus.read(self._corpus_frame, dframes):
                        if 0 <= ch < self.channel_count:
                            t_ms = now - dt_ms + (t_frame - self._corpus_frame) / self.fps * 1000.0
                            self._emit(int(ch), t_ms, 0)
                    self._corpus_frame += dframes
            else:
                if now >= self.next_burst_ms:
                    # spontaneous network burst: active channels synchronise briefly.
                    # gain + cadence come from the fitted model in model mode.
                    gain = self.model_burst_gain if self.model is not None else 12.0
                    burst = {n: max(6.0, float(self.base_rates[n]) * gain) for n in range(self.channel_count) if self.base_rates[n] > 0.4}
                    self.responses.append({"until": now + 180.0, "t0": now, "tau": 60.0, "rates": burst})
                    period = (1000.0 / max(0.05, self.model_burst_rate)) if self.model is not None else 2200.0
                    self.next_burst_ms = now + float(self.rng.uniform(0.6, 1.5)) * period
                for ch in range(self.channel_count):
                    rate = float(self.base_rates[ch])
                    if rate <= 0:
                        continue
                    for _ in range(int(self.rng.poisson(rate * dt_ms / 1000.0))):
                        self._emit(ch, now - self.rng.random() * dt_ms, 1)
            live = []
            for resp in self.responses:
                if now >= resp["until"]:
                    continue
                frac = float(np.exp(-(now - resp["t0"]) / resp["tau"]))
                for ch, base in resp["rates"].items():
                    for _ in range(int(self.rng.poisson(base * frac * dt_ms / 1000.0))):
                        self._emit(int(ch), now - self.rng.random() * dt_ms, 1)
                live.append(resp)
            self.responses = live
            cutoff = now - self.window_ms
            for ch in range(self.channel_count):
                buf = self.spikes[ch]
                if buf and buf[0][0] < cutoff:
                    self.spikes[ch] = [s for s in buf if s[0] >= cutoff]
            self.stims = [s for s in self.stims if s[0] >= cutoff]

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            now = self.clock_ms
            channels = []
            active = 0
            for ch in range(self.channel_count):
                buf = self.spikes[ch]
                rate = sum(1 for t, _ in buf if t >= now - 1000.0)
                if rate > 0:
                    active += 1
                channels.append({"ch": ch, "t": [round(t, 1) for t, _ in buf], "rate": rate})
            return {
                "clock_ms": round(now, 1),
                "window_ms": self.window_ms,
                "channel_count": self.channel_count,
                "grid": GRID,
                "reserved": sorted(RESERVED_CHANNELS),
                "paused": self.paused,
                "mode": self.mode,
                "device_id": DEVICE_ID,
                "channels": channels,
                "stims": [{"t": round(t, 1), "ch": ch, "amp": amp} for t, ch, amp in self.stims],
                "stats": {
                    "active_channels": active,
                    "real_total": self.real_total,
                    "syn_total": self.syn_total,
                    "stim_total": self.stim_total,
                    "total_rate_hz": sum(c["rate"] for c in channels),
                },
            }

    def reset(self) -> None:
        with self.lock:
            self.spikes = [[] for _ in range(self.channel_count)]
            self.stims = []
            self.responses = []
            self.real_total = self.syn_total = self.stim_total = 0
            self.clock_ms = 0.0
            self._corpus_frame = 0

    def set_paused(self, paused: bool) -> None:
        with self.lock:
            self.paused = bool(paused)


def _ticker(sim: NeuralSim, stop: threading.Event) -> None:
    last = time.monotonic()
    while not stop.is_set():
        time.sleep(0.03)
        now = time.monotonic()
        sim.tick(min(120.0, (now - last) * 1000.0))
        last = now


def make_handler(sim: NeuralSim):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:  # quiet
            pass

        def _send(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")  # embeddable cross-origin (VS Code webview, etc.)
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:  # noqa: N802 - CORS preflight for POST from a webview
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _json(self, obj: Any, code: int = 200) -> None:
            self._send(code, json.dumps(obj).encode("utf-8"), "application/json")

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", 0) or 0)
            if not length:
                return {}
            try:
                return json.loads(self.rfile.read(length).decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                return {}

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                try:
                    self._send(200, CLIENT_HTML.read_bytes(), "text/html; charset=utf-8")
                except FileNotFoundError:
                    self._send(500, b"viz_client.html not found next to viz_server.py", "text/plain")
            elif path == "/api/frame":
                self._json(sim.snapshot())
            elif path == "/api/meta":
                self._json({"device_id": DEVICE_ID, "mode": sim.mode, "channel_count": sim.channel_count, "grid": GRID, "reserved": sorted(RESERVED_CHANNELS)})
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            body = self._read_json()
            if path == "/api/stim":
                ok = sim.stimulate(int(body.get("channel", -1)), float(body.get("amplitude_uA", 0.25)))
                self._json({"ok": ok})
            elif path == "/api/control":
                action = str(body.get("action", ""))
                if action == "pause":
                    sim.set_paused(True)
                elif action == "resume":
                    sim.set_paused(False)
                elif action == "reset":
                    sim.reset()
                self._json({"ok": True, "paused": sim.paused})
            else:
                self._send(404, b"not found", "text/plain")

    return Handler


def serve(*, host: str = "127.0.0.1", port: int = 8700, corpus_manifest: str | None = None,
          model: dict[str, Any] | None = None, seed: int = 7) -> None:
    sim = NeuralSim(corpus_manifest=corpus_manifest, model=model, seed=seed)
    stop = threading.Event()
    ticker = threading.Thread(target=_ticker, args=(sim, stop), daemon=True)
    ticker.start()
    httpd = ThreadingHTTPServer((host, port), make_handler(sim))
    print(f"CL1-SIM visualizer ({sim.mode} source) -> http://{host}:{port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        httpd.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve the CL1-style visualizer for the simulated neural API.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8700)
    parser.add_argument("--model", default=None, help="a fitted cl1_generative_model_v1 JSON (dynamic sim).")
    parser.add_argument("--corpus", default=None, help="assured corpus manifest -> FIT a generative model from it (dynamic sim).")
    parser.add_argument("--replay", default=None, help="assured corpus manifest -> verbatim real-spike replay (not a model).")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    model = None
    corpus_manifest = None
    if args.model:
        model = json.loads(Path(args.model).read_text(encoding="utf-8"))
    elif args.corpus:
        from .corpus_model import fit_from_manifest

        print(f"fitting generative model from {args.corpus} ...")
        model = fit_from_manifest(args.corpus)
    elif args.replay:
        corpus_manifest = args.replay
    serve(host=args.host, port=args.port, corpus_manifest=corpus_manifest, model=model, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
