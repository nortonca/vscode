# CL1 Data Framework

This folder is the standalone data framework for real and synthetic CL1 native
HDF5 data. It is separate from the trainer so the same data product can serve
offline ML, CL SDK customer tooling, and future watsonx.data ingestion without
turning the trainer into the source of truth.

## Data Contract

All recordings are native HDF5 and carry explicit provenance:

- Real CL1 recordings: `provenance=real_recording`, `synthetic=False`
- Generated recordings: `provenance=synthetic_generated`, `synthetic=True`
- Source schema: `cl1_native_recording_hdf5_v1`
- Upload metadata includes device, machine, experiment, capture timestamp,
  mode, channel count, frame rate, uV scaling, schema, and provenance.

The raw HDF5 file is the durable source of truth. Preprocessed HDF5 windows are
derived products for ML and can be regenerated.

## Spike Dynamics (`spike_dynamics.py`)

Synthetic spontaneous activity is generated with a biologically-grounded
network-burst model instead of homogeneous Poisson noise. Real dissociated /
iPSC-derived cultures on an MEA are dominated by two structures that a model of
wetware must learn, and that flat Poisson lacks:

- **Network bursts** — synchronised population events where most active channels
  fire together in a short window, separated by quieter inter-burst intervals.
  The population spike count is therefore strongly over-dispersed (Fano factor
  well above 1; Poisson gives ~1).
- **Single-unit refractoriness and heavy-tailed rates** — every unit obeys an
  absolute refractory floor (~2 ms, enforced), and per-channel firing rates are
  approximately log-normal, with a configurable fraction of silent channels.
  Hardware ground/reference channels `{0,4,7,56,63}` are never signal sources.

Both `generate_synthetic_recording` and `generate_synthetic_from_signal_index`
take `dynamics="network_burst"` (default) or `dynamics="poisson"` (legacy,
back-compatible). The generative assumptions travel with each file in the
`spontaneous_model` / `spike_dynamics_json` HDF5 attributes. Signal-index
generation additionally uses a two-component (direct + polysynaptic) evoked
response on readout channels (`evoked_response_model` attribute).

Each synthetic 'machine' gets a stable dynamical fingerprint via
`model_from_profile(machine_id, seed)`, mirroring `machine_profile`.

## Fidelity Metrics (`fidelity.py`)

Synthetic data is only useful for training if its statistics resemble the real
recordings it stands in for. `fidelity.py` computes interpretable,
distribution-level spike-train statistics from any native-HDF5 recording
(population Fano, per-unit ISI CV, refractory-violation fraction, network-burst
rate, burst spike fraction, log-rate spread) and compares two sets, returning a
per-metric divergence and an overall 0-1 `fidelity_score`.

```bash
# Compare a synthetic file/dir against a real file/dir; writes a JSON report.
python -m cl1_data_framework.fidelity \
  --real /data/recordings/real \
  --synthetic /data/recordings/synthetic \
  --out artifacts/synthetic_fidelity_report.json
```

The report schema is `cl1_synthetic_fidelity_report_v1`. Use it as a gate:
regenerate or retune the burst model until `fidelity_score` clears your
threshold before promoting synthetic data into a training set.

### Liveness gate (`fidelity.liveness_check`)

The training-quality score can pass a recording that is merely *quiet* but says
nothing about whether the spike train is statistically plausible for a living
culture. `liveness_check(path)` tests the fidelity statistics against a
living-culture floor (active-channel count, network firing floor, ISI CV above a
metronome, refractory-violation ceiling) and returns a per-check verdict plus an
overall `alive` boolean. It is wired into `data_assurance` as an opt-in gate:

```python
from cl1_data_framework.data_assurance import AssurancePolicy, curate_corpus
curate_corpus(sources, policy=AssurancePolicy(require_liveness=True))
```

Off by default (back-compatible). When on, flat / dead / artifactual captures
(empty wells, electrode metronomes) are rejected with a `liveness` reason, and
the per-recording verdict is recorded under `annotations.liveness`.

## Stim-Response Analysis (`stim_response.py`)

Every stim recording should self-report whether it carries signal — a pipeline
should not depend on a human running an ad-hoc notebook to find out.
`analyze_stim_response(path)` computes, on the native HDF5 schema, the same two
effects the CL1-2544-144 live report tested by hand:

- **Tonic modulation** — network firing baseline-epoch vs stim-epoch, tested with
  a label-permutation test. (This is the effect that survived in the live report:
  −9.9 %, p = 0.0047.)
- **Phasic evoked response** — per-burst pre/post windows about each stim-burst
  onset, tested against a **surrogate-onset null** (random onsets within the stim
  epoch). This controls for chance post>pre differences in a bursty culture; in
  the live report the phasic bump did *not* survive (p = 0.12) and was correctly
  downgraded.

The record carries a `yield.carries_signal` flag so curation can rank recordings
by scientific yield, not lane alone. A null recording returns a null result.

```bash
python -m cl1_data_framework.stim_response /data/recordings/*.h5 --out artifacts/stim_response.json
```

The analysis is validated against recordings with *deterministic planted*
structure (known tonic shift, known phasic bump, pure null) — see
`tests/test_stim_response.py`.

## Cross-Session Channel Evidence (`channel_evidence.py`)

The live report's per-channel map is `n = 2, single session` and it warns:
*reproduce across ≥ 3 sessions (n ≥ 6/channel) with surrogate controls before
naming a responder*, and *no multiple-comparison correction is applied*. This
module closes that gap with a durable evidence ledger:

- `add_session_observations(ledger, session_id=..., observations=[...])` folds one
  session's per-`(stim_channel, readout_channel)` response deltas into a
  persistent JSON ledger. Re-adding a `session_id` is idempotent.
- `evaluate_responders(ledger, policy=ResponderPolicy())` tests each pair's
  per-trial deltas against zero, applies **Benjamini-Hochberg FDR** across all
  tested pairs, and classifies each as `responder` (n ≥ 6, ≥ 3 sessions, q < 0.05),
  `null`, or `insufficient_evidence`.

A channel is never called a responder from a single strong session — it is held
as `insufficient_evidence` until the evidence reproduces, exactly as the report
requires. The ledger records contributing session ids so provenance is auditable.

### Wired into the online loop

The 59-channel ultimate scan captures a full stim × readout spike-count matrix
every run (`pre_spike_count_by_channel` / `post_spike_count_by_channel` on each
protocol event), but that matrix used to be discarded after the latest session.
`run_wgp_lite_assay(..., channel_evidence_ledger=<path>)` now folds it into the
persistent ledger on every completed, safe recording — right beside the Thompson
posterior update — via `channel_evidence.update_ledger_file`. Folding is idempotent
per `session_id` and a ledger failure never aborts a recording. Point
`evaluate_responders` at the accumulated ledger to get the FDR-gated responder map
across all sessions. Bridge helpers: `observations_from_protocol_events`,
`fold_scan_into_ledger`, `update_ledger_file`.

### Signal yield in the training manifest

`refresh_training_artifacts(..., analyze_signal_yield=True)` (CLI:
`--analyze-signal-yield`) runs the peri-stimulus significance analysis on each
real source and records a `signal_yield` block in the manifest: per-recording
`carries_signal` plus aggregate counts and the list of `signal_carrying_sources`.
This makes scientific yield a first-class, trainer-filterable field — the trainer
can select the recordings that actually carry significant stimulus-response signal
instead of trusting the training lane alone.

### Reading the ledger: `scripts/cl1_responder_map.py`

The read side of the evidence ledger. It answers the standing question *what has
this culture actually taught us across all sessions?* — loading the accumulated
ledger, applying the FDR-gated responder policy, and printing a ranked table of
reproducible responders plus the under-sampled pairs whose current effect is
largest (the collection to-do list). It never touches the device or recomputes
from raw recordings.

```bash
python scripts/cl1_responder_map.py --ledger ~/cl-export/channel_evidence.json
python scripts/cl1_responder_map.py --ledger LEDGER --min-sessions 3 --fdr-q 0.05 --json map.json
```

The strongest single-session effect is reported under UNDER-SAMPLED, never
promoted to a responder — so the report tells you what to collect *more* of
rather than overclaiming from one session.

## Device Flow

The default device flow is passive resting collection plus export:

1. `cl-collect-rest.timer` records resting native HDF5 into `/data/recordings`.
2. The collector writes `.done` next to completed files.
3. `cl-export.timer` uploads completed `.h5`/`.hdf5` files to IBM COS.
4. The exporter writes a JSON sidecar under `manifests/<object-key>.metadata.json`.
5. The exporter records checksums in `/var/lib/cl-export/uploaded.json` and
   never reuploads an unchanged file.

WGP-lite probing is only run when explicitly requested:

```bash
sudo systemctl start cl-wgp-lite.service
```

The WGP-lite service is not timer-enabled by deployment. It is gated by
`/var/lib/cl-export/assay_policy.json`, which defaults to a 6 hour minimum
cooldown, a 2 assay per 24 hour maximum, and a resting firing-rate ratio gate.
Resting captures update that health state. The rootless runner can also enable
an adaptive cadence mode so clean passive health and clean prior recovery shorten
the cooldown while watch/marginal health falls back to a conservative cadence.

## IBM COS / watsonx.data

The exporter uses the IBM COS S3-compatible endpoint:

- Endpoint: `https://s3.us-south.cloud-object-storage.appdomain.cloud`
- Region: `us-south`
- Bucket: `cl1-real-recordings`
- Default real object key: `real/<experiment_id>/<filename>`
- Default synthetic object key: `synthetic/<experiment_id>/<filename>`

Secrets are not in this repo. On the device, create:

```bash
sudo install -d -m 0700 /etc/cl-export
sudo cp cl1_data_framework/deployment/env.example /etc/cl-export/.env
sudo chown root:root /etc/cl-export/.env
sudo chmod 0600 /etc/cl-export/.env
sudoedit /etc/cl-export/.env
```

Fill `COS_ACCESS_KEY_ID` and `COS_SECRET_ACCESS_KEY` on the device only.

watsonx.data should treat the COS bucket as the landing zone. HDF5 is retained
as source data. The exporter writes:

- `manifests/<object-key>.metadata.json`: full JSON object manifest.
- `watsonx/recording_manifests/<object-key>.csv`: nested browse copy.
- `watsonx/stim_events/<object-key>.csv`: nested browse copy.
- `watsonx/spike_channel_summary/<object-key>.csv`: nested browse copy.
- `watsonx/wgp_response_features/<object-key>.csv`: nested browse copy.
- `watsonx/high_quality_signal_index/<object-key>.csv`: nested browse copy.
- `watsonx/tables/recording_manifests/*.csv`: flat ingestion folder.
- `watsonx/tables/stim_events/*.csv`: flat ingestion folder.
- `watsonx/tables/spike_channel_summary/*.csv`: flat ingestion folder.
- `watsonx/tables/wgp_response_features/*.csv`: flat ingestion folder.
- `watsonx/tables/high_quality_signal_index/*.csv`: flat ingestion folder.

Use `watsonx/tables/*` for watsonx.data folder ingestion because each folder
contains same-schema CSV files without experiment subdirectories. Each row keeps
`recording_s3_uri`, checksum, provenance, guideline, and health-gate fields so
Iceberg tables can preserve links back to the original HDF5 object. The
`wgp_response_features` table contains baseline-subtracted stim/readout features
with a negative-binomial moment fit when passive baseline windows support it,
Poisson fallback otherwise, and Benjamini-Hochberg FDR q-values for detector
discovery. The `high_quality_signal_index` table aggregates those rows into a
compact stim-channel/readout-channel candidate map with reliability,
training-priority, and synthetic-template eligibility fields.

For generated data, `recording_manifests` also exposes `generator`,
`synthetic_template_source`, `synthetic_template_source_schema`,
`synthetic_template_count`, `synthetic_event_count`, and
`template_provenance`, so watsonx tables and COS object details can distinguish
generic synthetic files from signal-index-conditioned synthetic files without
opening the raw HDF5.

Publish reusable table schemas and SQL assets into COS:

```bash
python -m cl1_data_framework.ibm_cos publish-watsonx-assets
```

This writes `watsonx/catalog_assets/table_schemas.json`,
`watsonx/catalog_assets/cl1_external_tables.sql`,
`watsonx/catalog_assets/cl1_iceberg_ctas.sql`, and a short ingestion README.
Attach the bucket in watsonx.data, ingest the flat CSV folders or run the SQL
from Query workspace, then materialize managed Iceberg tables.

## Deploy To CL1

The deploy script uses the local SSH key by default:

```bash
CL1_SSH_HOST=labuser@cl1-2544-149.corticalcloud \
CL1_SSH_KEY="$HOME/.ssh/id_ed25519" \
bash cl1_data_framework/deployment/deploy.sh
```

It installs the Python package under `/opt/cl-export`, systemd unit files under
`/etc/systemd/system`, state under `/var/lib/cl-export`, and recordings under
`/data/recordings`. It does not copy secrets.

Manual checks on the device:

```bash
sudo systemctl start cl-collect-rest.service
sudo systemctl start cl-export.service
journalctl -u cl-collect-rest.service -n 100 --no-pager
journalctl -u cl-export.service -n 100 --no-pager
```

## Rootless CL1 Deployment

If `labuser` has no sudo access, use the rootless deployment. It installs under
`/home/labuser/cl-export`, reads secrets from
`/home/labuser/.config/cl-export/.env`, writes state under
`/home/labuser/.local/state/cl-export`, and runs a `nohup`/`flock` loop.

```bash
bash cl1_data_framework/deployment/rootless_deploy.sh
ssh labuser@cl1-2544-149.corticalcloud \
  '/home/labuser/cl-export/cl1_data_framework/deployment/rootless_control.sh start'
```

Rootless config uses the same COS HMAC variables as systemd mode. It should
contain only the HMAC access key and secret, never the full IBM credential JSON.
By default the rootless runner records 10 minute passive CL SDK native HDF5
resting files every 15 minutes, does not include raw samples, skips historical
backfill, uploads only files newer than the runner's first-start timestamp, and
writes a sidecar manifest for watsonx.data ingestion.

Explicit WGP/BioLLM assay capture is available as a health-gated path:

```bash
ssh labuser@cl1-2544-149.corticalcloud \
  '/home/labuser/cl-export/cl1_data_framework/deployment/rootless_control.sh assay-once'
```

The assay records a CL SDK native HDF5 file while applying a WGP-style low-dose
probe set: reserved electrodes excluded, adaptive or all-channel sparse probes,
0.25 uA, 40 Hz, 160 us biphasic phases, 3 pulses, a 20-minute listen-only
baseline by default, then stim/readout windows, then a 120-second passive
recovery read. It writes `recording_mode=wgp_health_gated`,
`protocol=biollm_wgp_health_gated_v1`, cycle/channel schedule, stim-delivery audit,
post-assay recovery SFR ratio, and provenance metadata into the HDF5 before
export. The health gate uses recent passive spike-rate state, the post-assay
passive recovery window, and cooldown/daily limits from
`~/.local/state/cl-export/assay_policy.json`. Set `CL_ENABLE_WGP_ASSAY=1` to
let the service attempt this after passive cycles; the clean-window
health/cadence gate decides whether each attempt runs or is skipped. Keep
`CL_WGP_ALLOW_UNGATED=0` outside a supervised diagnostic.

For more stimulation data without bypassing health checks, set
`CL_WGP_CHANNELS=adaptive`. The assay then uses a constrained Thompson sampler:
candidate channels are still limited to non-reserved WGP-safe electrodes, the
global passive health gate still decides whether any stimulation can run, and
the sampler only ranks channels inside that safety envelope. It stores
per-channel response and safety posteriors in the assay policy state, chooses a
bounded mix of exploration and high-scoring driver candidates, and updates the
posterior from baseline-subtracted pre/post probe counts plus the measured
passive recovery result. A stimulation-forward profile can use
`CL_WGP_POLICY_ADAPTIVE_CADENCE=1`,
`CL_WGP_POLICY_ADAPTIVE_MIN_HOURS_BETWEEN_ASSAYS=0.5`,
`CL_WGP_POLICY_ADAPTIVE_MAX_ASSAYS_PER_24H=12`, `CL_WGP_CYCLES=2`, and
`CL_WGP_ADAPTIVE_MAX_CHANNELS=24`. This accelerates only when passive SFR,
active-channel ratio, and the prior post-assay recovery window are clean; the
default clean active-channel threshold is 0.90, while the sustained
active-channel hard stop remains 0.80.

The framework also has an opt-in UltimateAssay-compatible channel-scan shape:

```bash
CL_WGP_ASSAY_KIND=ultimate_channel_scan
CL_WGP_CHANNELS=all
CL_WGP_SCAN_STRIDE=7
CL_WGP_MID_CYCLE_REST_S=30
CL_WGP_PROBES_PER_REST=10
CL_WGP_CYCLE_RECOVERY_S=60
```

This is not the raw notebook script from `wgp-share-master/UltimateAssay`.
Instead it preserves the Step 1 ideas (spatially interleaved channel probes,
3-pulse 40 Hz bursts, all-channel readout, mid-cycle rests, cycle rests) inside
the production data framework: native HDF5, real/synthetic provenance,
simulator refusal, COS export, watsonx sidecars, and clean-window health gates.
Use it for deliberate characterization runs; keep routine unattended collection
on the adaptive low-dose profile unless the current substrate health justifies
the heavier scan load.

Rootless mode is active-session durable rather than boot durable. Without sudo
or `loginctl enable-linger`, no user process can guarantee restart after device
reboot. For hard perpetuity, install the systemd units with root or have an
administrator enable user lingering for `labuser`.

## Local Synthetic Data

Generate native synthetic HDF5 for many machine identities:

```bash
python - <<'PY'
from cl1_data_framework.synthetic import generate_fleet
generate_fleet("artifacts/cl1_synthetic", n_machines=5, recordings_per_machine=4)
PY
```

Synthetic files intentionally use different provenance from real CL1 data. They
are suitable for simulator tests, customer SDK examples, and scale tests, but
not for claims about real substrate recordings.

Generate synthetic HDF5 from watsonx `high_quality_signal_index` rows:

```bash
python -m cl1_data_framework.synthetic from-signal-index \
  watsonx/tables/high_quality_signal_index \
  --out artifacts/cl1_synthetic/template_conditioned.h5 \
  --machine-id synthetic-template-machine-000 \
  --duration-s 120 \
  --overwrite
```

This uses only summary-level stim/readout/effect templates from the signal
index. The generated file is still labeled `provenance=synthetic_generated`,
`synthetic=True`, and stores the source template manifest in
`synthetic_template_manifest_json`; it does not copy real spike samples or
pretend to be a CL1 recording.

## Preprocessing

The trainer and other ML jobs should consume preprocessed windows rather than
parsing device files directly:

```bash
python - <<'PY'
from pathlib import Path
from cl1_data_framework.preprocess import preprocess_to_hdf5
sources = sorted(Path("artifacts/cl1_synthetic").rglob("*.h5"))
preprocess_to_hdf5(sources, "artifacts/cl1_windows/synthetic_windows.h5")
PY
```

Or from the CLI:

```bash
python -m cl1_data_framework.preprocess artifacts/cl1_synthetic \
  --out artifacts/cl1_windows/synthetic_windows.h5 \
  --bin-ms 20 \
  --window-s 1
```

The preprocessor accepts both real and synthetic native-HDF5 sources and emits
`cl1_preprocessed_windows_hdf5_v1` with binned spike-count tensors plus source
metadata. The HDF5 also includes typed trainer-facing quality datasets:
`window_source_index`, `window_training_quality_score`,
`window_training_eligible`, `source_provenance`, `source_training_lane`,
`source_training_quality_score`, `source_wgp_recovery_sfr_ratio`, and
`source_wgp_recovery_status`. Models can then adapt to a unified tensor shape
while filtering or weighting examples by provenance, synthetic origin, WGP
health recovery, and data-quality tier without parsing JSON.

Refresh the CL1-side real, synthetic, and combined trainer artifacts from the
current upload state files:

```bash
python -m cl1_data_framework.training_artifacts \
  --real-state /home/labuser/.local/state/cl-export/uploaded.json \
  --synthetic-state /home/labuser/.local/state/cl-export/synthetic_uploaded.json \
  --out-dir /home/labuser/cl-export/artifacts/cl1_windows
```

This writes `real_state_tracked_windows.h5`,
`synthetic_state_tracked_windows.h5`, `combined_state_tracked_windows.h5`, and
`training_artifacts_manifest.json`. The manifest records source counts, missing
state entries, per-artifact quality summaries, and the exact preprocessing
parameters.

In rootless CL1 mode this refresh runs after each export when
`CL_REFRESH_TRAINING_ARTIFACTS=1` (default). It uses a state fingerprint and
skips work when `uploaded.json` / `synthetic_uploaded.json` have not changed.

## Offline Data-Assurance Pipeline

The Assay -> IBM pipeline accumulates real recordings over time. An offline
training box turns that volume into a curated, annotated, quality-assured corpus
and serves it back through the Cortical Labs SDK simulator, so training runs never
depend on the live device. It is not a thin signal once good data is aggregated.

1. Read the accumulated recordings (and their watsonx annotation sidecars) back
   down from COS. This is the read-down complement to the upload-only `ibm_cos`:

   ```bash
   python -m cl1_data_framework.cos_download --out-dir artifacts/corpus \
     --bucket cl1-real-recordings --prefix real/
   # or checksum-verified and precise, driven by a device upload state:
   python -m cl1_data_framework.cos_download --out-dir artifacts/corpus \
     --state /home/labuser/.local/state/cl-export/uploaded.json
   ```

2. Curate into an assured corpus. Gates are strict by default: real provenance,
   training-eligible, quality >= 0.8, stim-delivery audit passed, and no
   hyperexcitable windows. It deduplicates by checksum, ranks by quality,
   annotates each recording (stim channels, counts, health), and aggregates
   volume:

   ```bash
   python -m cl1_data_framework.data_assurance artifacts/corpus \
     --out-manifest artifacts/assured_corpus.json \
     --windows-out artifacts/assured_windows.h5
   ```

   The `cl1_assured_corpus_v1` manifest lists the training-grade recordings with
   annotations, a volume summary, and an explicit rejected/duplicate ledger. Every
   gate is tunable (`--min-quality`, `--allow-failed-audit`, `--require-recovery-clean`,
   ...).

3. Serve the assured corpus through the SDK for long, complex training sessions.
   `corpus_stream.CorpusStream` is the SDK-free engine that loops the corpus into
   an arbitrarily long timeline, with an optional Poisson synthetic blend counted
   separately. `experiments/wgp_sdk/corpus_replay_source.py` is the
   `cl.sim.SimulatorDataSource` adapter:

   ```python
   from cl.sim import set_simulator_data_source, SimulatorDataSourceMetadata
   set_simulator_data_source(
       "corpus_replay_source:make_source",
       config={"manifest": "artifacts/assured_corpus.json",
               "synthetic_blend_fraction": 0.0},
       metadata=SimulatorDataSourceMetadata(channel_count=64, frames_per_second=25000),
   )
   ```

Replayed spikes are real recorded events served via the simulator; provenance is
never relabeled to synthetic. The synthetic blend is optional augmentation and is
accounted for separately in the stream stats.

## Module Map

- `hdf5_schema.py`: native HDF5 writer, validator, checksum, COS metadata.
- `device/collect.py`: CL1 device collector for resting data and explicit
  WGP-lite probes.
- `assay_policy.py`: health and cadence gate for WGP-style assays.
- `ibm_cos.py`: env-only IBM COS uploader with upload state tracking.
- `synthetic.py`: synthetic multi-machine native HDF5 generation.
- `preprocess.py`: generalized ML-ready HDF5 window export.
- `cos_download.py`: IBM COS read-down for recordings + watsonx annotations.
- `data_assurance.py`: quality-gated curation into an assured training corpus.
- `corpus_stream.py`: SDK-free looping spike stream over the assured corpus.
- `training_artifacts.py`: state-driven BioLLM trainer artifact refresh.
- `deployment/`: systemd units, deploy script, and secret-free env template.
