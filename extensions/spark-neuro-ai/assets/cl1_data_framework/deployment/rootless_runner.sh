#!/usr/bin/env bash
set -euo pipefail

BASE="${CL_EXPORT_BASE:-$HOME/cl-export}"
STATE_DIR="${CL_EXPORT_STATE_DIR:-$HOME/.local/state/cl-export}"
CONFIG_FILE="${CL_EXPORT_CONFIG:-$HOME/.config/cl-export/.env}"
LOG_DIR="${CL_EXPORT_LOG_DIR:-$BASE/logs}"

mkdir -p "$STATE_DIR" "$LOG_DIR"
chmod 700 "$STATE_DIR" "$LOG_DIR"

export PYTHONPATH="$BASE${PYTHONPATH:+:$PYTHONPATH}"
NOT_BEFORE_FILE="$STATE_DIR/not_before_epoch"

if [ ! -f "$NOT_BEFORE_FILE" ]; then
  date +%s > "$NOT_BEFORE_FILE"
fi
load_config() {
  if [ -f "$CONFIG_FILE" ]; then
    set -a
    # shellcheck disable=SC1090
    . "$CONFIG_FILE"
    set +a
  fi

  export CL_RECORDINGS_DIR="${CL_RECORDINGS_DIR:-/data/recordings}"
  export CL_EXPORT_STATE="${CL_EXPORT_STATE:-$STATE_DIR/uploaded.json}"
  export COS_BUCKET="${COS_BUCKET:-cl1-real-recordings}"
  export COS_ENDPOINT_URL="${COS_ENDPOINT_URL:-https://s3.us-south.cloud-object-storage.appdomain.cloud}"
  export COS_REGION="${COS_REGION:-us-south}"

  COLLECT_DURATION_S="${CL_COLLECT_DURATION_S:-600}"
  COLLECT_INTERVAL_S="${CL_COLLECT_INTERVAL_S:-900}"
  EXPORT_MIN_AGE_S="${CL_EXPORT_MIN_AGE_S:-10}"
  DEVICE_ID="${CL_DEVICE_ID:-cl1-2544-149}"
  EXPERIMENT_ID="${CL_EXPERIMENT_ID:-continuous_resting}"
  WGP_ASSAY_KIND="${CL_WGP_ASSAY_KIND:-wgp_health_gated}"
  WGP_EXPERIMENT_ID="${CL_WGP_EXPERIMENT_ID:-wgp_lite}"
  WGP_RECORDING_MODE="${CL_WGP_RECORDING_MODE:-wgp_health_gated}"
  WGP_PROTOCOL="${CL_WGP_PROTOCOL:-biollm_wgp_health_gated_v1}"
  INCLUDE_RAW="${CL_NATIVE_INCLUDE_RAW_SAMPLES:-0}"
  WGP_INCLUDE_RAW="${CL_WGP_INCLUDE_RAW_SAMPLES:-0}"
  ENABLE_WGP_ASSAY="${CL_ENABLE_WGP_ASSAY:-0}"
  WGP_CHANNELS="${CL_WGP_CHANNELS:-}"
  WGP_ADAPTIVE_MAX_CHANNELS="${CL_WGP_ADAPTIVE_MAX_CHANNELS:-24}"
  WGP_ADAPTIVE_EXPLORATION_FRACTION="${CL_WGP_ADAPTIVE_EXPLORATION_FRACTION:-0.25}"
  WGP_BASELINE_S="${CL_WGP_BASELINE_S:-1200}"
  WGP_PRE_STIM_S="${CL_WGP_PRE_STIM_S:-0.5}"
  WGP_POST_STIM_S="${CL_WGP_POST_STIM_S:-1}"
  WGP_INTER_STIM_S="${CL_WGP_INTER_STIM_S:-1}"
  WGP_RECOVERY_S="${CL_WGP_RECOVERY_S:-120}"
  WGP_AMPLITUDE_UA="${CL_WGP_AMPLITUDE_UA:-0.25}"
  WGP_FREQUENCY_HZ="${CL_WGP_FREQUENCY_HZ:-40}"
  WGP_PHASE_US="${CL_WGP_PHASE_US:-160}"
  WGP_BURST_N="${CL_WGP_BURST_N:-3}"
  WGP_TICK_RATE_HZ="${CL_WGP_TICK_RATE_HZ:-200}"
  WGP_CYCLES="${CL_WGP_CYCLES:-1}"
  WGP_ALLOW_UNGATED="${CL_WGP_ALLOW_UNGATED:-0}"
  WGP_SCAN_STRIDE="${CL_WGP_SCAN_STRIDE:-}"
  WGP_MID_CYCLE_REST_S="${CL_WGP_MID_CYCLE_REST_S:-}"
  WGP_PROBES_PER_REST="${CL_WGP_PROBES_PER_REST:-}"
  WGP_CYCLE_RECOVERY_S="${CL_WGP_CYCLE_RECOVERY_S:-}"
  WGP_POLICY_MIN_HOURS_BETWEEN_ASSAYS="${CL_WGP_POLICY_MIN_HOURS_BETWEEN_ASSAYS:-}"
  WGP_POLICY_MAX_ASSAYS_PER_24H="${CL_WGP_POLICY_MAX_ASSAYS_PER_24H:-}"
  WGP_POLICY_MIN_RESTING_SFR_RATIO="${CL_WGP_POLICY_MIN_RESTING_SFR_RATIO:-}"
  WGP_POLICY_MAX_RESTING_SFR_RATIO="${CL_WGP_POLICY_MAX_RESTING_SFR_RATIO:-}"
  WGP_POLICY_MIN_ACTIVE_CHANNEL_RATIO="${CL_WGP_POLICY_MIN_ACTIVE_CHANNEL_RATIO:-}"
  WGP_POLICY_ACTIVE_CHANNEL_DROP_CONSECUTIVE_READS="${CL_WGP_POLICY_ACTIVE_CHANNEL_DROP_CONSECUTIVE_READS:-}"
  WGP_POLICY_MAX_HEALTH_AGE_HOURS="${CL_WGP_POLICY_MAX_HEALTH_AGE_HOURS:-}"
  WGP_POLICY_ADAPTIVE_CADENCE="${CL_WGP_POLICY_ADAPTIVE_CADENCE:-0}"
  WGP_POLICY_ADAPTIVE_MIN_HOURS_BETWEEN_ASSAYS="${CL_WGP_POLICY_ADAPTIVE_MIN_HOURS_BETWEEN_ASSAYS:-}"
  WGP_POLICY_ADAPTIVE_MAX_ASSAYS_PER_24H="${CL_WGP_POLICY_ADAPTIVE_MAX_ASSAYS_PER_24H:-}"
  WGP_POLICY_ADAPTIVE_CLEAN_MIN_RESTING_SFR_RATIO="${CL_WGP_POLICY_ADAPTIVE_CLEAN_MIN_RESTING_SFR_RATIO:-}"
  WGP_POLICY_ADAPTIVE_CLEAN_MAX_RESTING_SFR_RATIO="${CL_WGP_POLICY_ADAPTIVE_CLEAN_MAX_RESTING_SFR_RATIO:-}"
  WGP_POLICY_ADAPTIVE_CLEAN_MIN_ACTIVE_CHANNEL_RATIO="${CL_WGP_POLICY_ADAPTIVE_CLEAN_MIN_ACTIVE_CHANNEL_RATIO:-}"
  WGP_POLICY_ADAPTIVE_WATCH_MIN_RESTING_SFR_RATIO="${CL_WGP_POLICY_ADAPTIVE_WATCH_MIN_RESTING_SFR_RATIO:-}"
  WGP_POLICY_ADAPTIVE_WATCH_MAX_RESTING_SFR_RATIO="${CL_WGP_POLICY_ADAPTIVE_WATCH_MAX_RESTING_SFR_RATIO:-}"
  WGP_POLICY_ADAPTIVE_WATCH_MIN_ACTIVE_CHANNEL_RATIO="${CL_WGP_POLICY_ADAPTIVE_WATCH_MIN_ACTIVE_CHANNEL_RATIO:-}"
  REFRESH_TRAINING_ARTIFACTS="${CL_REFRESH_TRAINING_ARTIFACTS:-1}"
  SYNTHETIC_EXPORT_STATE="${CL_SYNTHETIC_EXPORT_STATE:-$STATE_DIR/synthetic_uploaded.json}"
  REFRESH_SYNTHETIC_FROM_SIGNALS="${CL_REFRESH_SYNTHETIC_FROM_SIGNALS:-1}"
  SYNTHETIC_SIGNAL_INDEX_DIR="${CL_SYNTHETIC_SIGNAL_INDEX_DIR:-$BASE/artifacts/signal_index_csv}"
  SYNTHETIC_HDF5_DIR="${CL_SYNTHETIC_HDF5_DIR:-$BASE/artifacts/synthetic_hdf5}"
  SYNTHETIC_REFRESH_STATE="${CL_SYNTHETIC_REFRESH_STATE:-$STATE_DIR/synthetic_refresh.json}"
  SYNTHETIC_TEMPLATE_MACHINES="${CL_SYNTHETIC_TEMPLATE_MACHINES:-3}"
  SYNTHETIC_TEMPLATE_DURATION_S="${CL_SYNTHETIC_TEMPLATE_DURATION_S:-120}"
  SYNTHETIC_TEMPLATE_FPS="${CL_SYNTHETIC_TEMPLATE_FPS:-25000}"
  SYNTHETIC_TEMPLATE_CHANNELS="${CL_SYNTHETIC_TEMPLATE_CHANNELS:-64}"
  SYNTHETIC_TEMPLATE_SEED="${CL_SYNTHETIC_TEMPLATE_SEED:-20260702}"
  SYNTHETIC_TEMPLATE_MAX_TEMPLATES="${CL_SYNTHETIC_TEMPLATE_MAX_TEMPLATES:-64}"
  TRAINING_ARTIFACT_DIR="${CL_TRAINING_ARTIFACT_DIR:-$BASE/artifacts/cl1_windows}"
  TRAINING_ARTIFACT_BIN_MS="${CL_TRAINING_ARTIFACT_BIN_MS:-20}"
  TRAINING_ARTIFACT_WINDOW_S="${CL_TRAINING_ARTIFACT_WINDOW_S:-1}"
  BACKFILL="${CL_EXPORT_BACKFILL:-0}"
  NOT_BEFORE="$(cat "$NOT_BEFORE_FILE")"

  case "${WGP_ASSAY_KIND,,}" in
    ultimate_channel_scan|ultimate_assay|ultimate)
      WGP_EXPERIMENT_ID="${CL_WGP_EXPERIMENT_ID:-ultimate_channel_scan_health_gated}"
      WGP_RECORDING_MODE="${CL_WGP_RECORDING_MODE:-ultimate_channel_scan_health_gated}"
      WGP_PROTOCOL="${CL_WGP_PROTOCOL:-ultimate_assay_channel_scan_v011_health_gated}"
      WGP_CHANNELS="${CL_WGP_CHANNELS:-all}"
      WGP_SCAN_STRIDE="${CL_WGP_SCAN_STRIDE:-7}"
      WGP_MID_CYCLE_REST_S="${CL_WGP_MID_CYCLE_REST_S:-30}"
      WGP_PROBES_PER_REST="${CL_WGP_PROBES_PER_REST:-10}"
      WGP_CYCLE_RECOVERY_S="${CL_WGP_CYCLE_RECOVERY_S:-60}"
      ;;
  esac

  if [ "$BACKFILL" = "1" ]; then
    NOT_BEFORE_ARGS=()
  else
    NOT_BEFORE_ARGS=(--not-before-epoch "$NOT_BEFORE")
  fi

  raw_args=()
  case "${INCLUDE_RAW,,}" in
    1|true|yes|on) raw_args=(--include-raw-samples) ;;
  esac

  wgp_raw_args=()
  case "${WGP_INCLUDE_RAW,,}" in
    1|true|yes|on) wgp_raw_args=(--include-raw-samples) ;;
  esac

  wgp_gate_args=()
  case "${WGP_ALLOW_UNGATED,,}" in
    1|true|yes|on) wgp_gate_args=(--allow-ungated) ;;
  esac

  wgp_adaptive_args=()
  case "${WGP_CHANNELS,,}" in
    adaptive|thompson|thompson_sampler)
      wgp_adaptive_args=(
        --adaptive-channel-selection
        --adaptive-max-channels "$WGP_ADAPTIVE_MAX_CHANNELS"
        --adaptive-exploration-fraction "$WGP_ADAPTIVE_EXPLORATION_FRACTION"
      )
      ;;
  esac

  wgp_policy_args=()
  if [ -n "$WGP_POLICY_MIN_HOURS_BETWEEN_ASSAYS" ]; then
    wgp_policy_args+=(--policy-min-hours-between-assays "$WGP_POLICY_MIN_HOURS_BETWEEN_ASSAYS")
  fi
  if [ -n "$WGP_POLICY_MAX_ASSAYS_PER_24H" ]; then
    wgp_policy_args+=(--policy-max-assays-per-24h "$WGP_POLICY_MAX_ASSAYS_PER_24H")
  fi
  if [ -n "$WGP_POLICY_MIN_RESTING_SFR_RATIO" ]; then
    wgp_policy_args+=(--policy-min-resting-sfr-ratio "$WGP_POLICY_MIN_RESTING_SFR_RATIO")
  fi
  if [ -n "$WGP_POLICY_MAX_RESTING_SFR_RATIO" ]; then
    wgp_policy_args+=(--policy-max-resting-sfr-ratio "$WGP_POLICY_MAX_RESTING_SFR_RATIO")
  fi
  if [ -n "$WGP_POLICY_MIN_ACTIVE_CHANNEL_RATIO" ]; then
    wgp_policy_args+=(--policy-min-active-channel-ratio "$WGP_POLICY_MIN_ACTIVE_CHANNEL_RATIO")
  fi
  if [ -n "$WGP_POLICY_ACTIVE_CHANNEL_DROP_CONSECUTIVE_READS" ]; then
    wgp_policy_args+=(--policy-active-channel-drop-consecutive-reads "$WGP_POLICY_ACTIVE_CHANNEL_DROP_CONSECUTIVE_READS")
  fi
  if [ -n "$WGP_POLICY_MAX_HEALTH_AGE_HOURS" ]; then
    wgp_policy_args+=(--policy-max-health-age-hours "$WGP_POLICY_MAX_HEALTH_AGE_HOURS")
  fi
  case "${WGP_POLICY_ADAPTIVE_CADENCE,,}" in
    1|true|yes|on) wgp_policy_args+=(--policy-adaptive-cadence) ;;
  esac
  if [ -n "$WGP_POLICY_ADAPTIVE_MIN_HOURS_BETWEEN_ASSAYS" ]; then
    wgp_policy_args+=(--policy-adaptive-min-hours-between-assays "$WGP_POLICY_ADAPTIVE_MIN_HOURS_BETWEEN_ASSAYS")
  fi
  if [ -n "$WGP_POLICY_ADAPTIVE_MAX_ASSAYS_PER_24H" ]; then
    wgp_policy_args+=(--policy-adaptive-max-assays-per-24h "$WGP_POLICY_ADAPTIVE_MAX_ASSAYS_PER_24H")
  fi
  if [ -n "$WGP_POLICY_ADAPTIVE_CLEAN_MIN_RESTING_SFR_RATIO" ]; then
    wgp_policy_args+=(--policy-adaptive-clean-min-resting-sfr-ratio "$WGP_POLICY_ADAPTIVE_CLEAN_MIN_RESTING_SFR_RATIO")
  fi
  if [ -n "$WGP_POLICY_ADAPTIVE_CLEAN_MAX_RESTING_SFR_RATIO" ]; then
    wgp_policy_args+=(--policy-adaptive-clean-max-resting-sfr-ratio "$WGP_POLICY_ADAPTIVE_CLEAN_MAX_RESTING_SFR_RATIO")
  fi
  if [ -n "$WGP_POLICY_ADAPTIVE_CLEAN_MIN_ACTIVE_CHANNEL_RATIO" ]; then
    wgp_policy_args+=(--policy-adaptive-clean-min-active-channel-ratio "$WGP_POLICY_ADAPTIVE_CLEAN_MIN_ACTIVE_CHANNEL_RATIO")
  fi
  if [ -n "$WGP_POLICY_ADAPTIVE_WATCH_MIN_RESTING_SFR_RATIO" ]; then
    wgp_policy_args+=(--policy-adaptive-watch-min-resting-sfr-ratio "$WGP_POLICY_ADAPTIVE_WATCH_MIN_RESTING_SFR_RATIO")
  fi
  if [ -n "$WGP_POLICY_ADAPTIVE_WATCH_MAX_RESTING_SFR_RATIO" ]; then
    wgp_policy_args+=(--policy-adaptive-watch-max-resting-sfr-ratio "$WGP_POLICY_ADAPTIVE_WATCH_MAX_RESTING_SFR_RATIO")
  fi
  if [ -n "$WGP_POLICY_ADAPTIVE_WATCH_MIN_ACTIVE_CHANNEL_RATIO" ]; then
    wgp_policy_args+=(--policy-adaptive-watch-min-active-channel-ratio "$WGP_POLICY_ADAPTIVE_WATCH_MIN_ACTIVE_CHANNEL_RATIO")
  fi

  wgp_scan_args=()
  case "${WGP_ASSAY_KIND,,}" in
    ultimate_channel_scan|ultimate_assay|ultimate)
      wgp_scan_args+=(--ultimate-assay-compatible)
      ;;
  esac
  if [ -n "$WGP_SCAN_STRIDE" ]; then
    wgp_scan_args+=(--scan-stride "$WGP_SCAN_STRIDE")
  fi
  if [ -n "$WGP_MID_CYCLE_REST_S" ]; then
    wgp_scan_args+=(--mid-cycle-rest-s "$WGP_MID_CYCLE_REST_S")
  fi
  if [ -n "$WGP_PROBES_PER_REST" ]; then
    wgp_scan_args+=(--probes-per-rest "$WGP_PROBES_PER_REST")
  fi
  if [ -n "$WGP_CYCLE_RECOVERY_S" ]; then
    wgp_scan_args+=(--cycle-recovery-s "$WGP_CYCLE_RECOVERY_S")
  fi
}

log() {
  printf '%s %s\n' "$(date -Is)" "$*"
}

run_once() {
  load_config
  log "collecting native resting HDF5 duration_s=$COLLECT_DURATION_S raw_samples=$INCLUDE_RAW"
  python3 -m cl1_data_framework.device.native_record \
    --out-dir "$CL_RECORDINGS_DIR" \
    --duration-s "$COLLECT_DURATION_S" \
    --device-id "$DEVICE_ID" \
    --experiment-id "$EXPERIMENT_ID" \
    --assay-policy-state "$STATE_DIR/assay_policy.json" \
    "${raw_args[@]}"

  if [ -z "${COS_ACCESS_KEY_ID:-}" ] || [ -z "${COS_SECRET_ACCESS_KEY:-}" ]; then
    log "COS credentials missing; skipping export"
    return 0
  fi

  log "exporting completed HDF5 recordings newer_than_epoch=$NOT_BEFORE"
  python3 -m cl1_data_framework.ibm_cos export-once \
    --recordings-dir "$CL_RECORDINGS_DIR" \
    --state "$CL_EXPORT_STATE" \
    --bucket "$COS_BUCKET" \
    --min-age-s "$EXPORT_MIN_AGE_S" \
    "${NOT_BEFORE_ARGS[@]}"

  case "${ENABLE_WGP_ASSAY,,}" in
    1|true|yes|on)
      log "attempting explicit WGP/BioLLM assay if health gate permits"
      run_assay_once || log "WGP/BioLLM assay skipped or failed rc=$?"
      python3 -m cl1_data_framework.ibm_cos export-once \
        --recordings-dir "$CL_RECORDINGS_DIR" \
        --state "$CL_EXPORT_STATE" \
        --bucket "$COS_BUCKET" \
        --min-age-s "$EXPORT_MIN_AGE_S" \
        "${NOT_BEFORE_ARGS[@]}"
      ;;
  esac

	  refresh_synthetic_from_signals
	  refresh_training_artifacts
}

run_assay_once() {
  load_config
  assay_args=()
  if [ -n "$WGP_CHANNELS" ]; then
    assay_args+=(--channels "$WGP_CHANNELS")
  fi
  log "running explicit WGP/BioLLM assay experiment_id=$WGP_EXPERIMENT_ID"
  python3 -m cl1_data_framework.device.native_assay \
    --out-dir "$CL_RECORDINGS_DIR" \
    --device-id "$DEVICE_ID" \
    --experiment-id "$WGP_EXPERIMENT_ID" \
    --assay-policy-state "$STATE_DIR/assay_policy.json" \
    --recording-mode "$WGP_RECORDING_MODE" \
    --protocol "$WGP_PROTOCOL" \
    --baseline-s "$WGP_BASELINE_S" \
    --pre-stim-s "$WGP_PRE_STIM_S" \
    --post-stim-s "$WGP_POST_STIM_S" \
    --inter-stim-s "$WGP_INTER_STIM_S" \
    --recovery-s "$WGP_RECOVERY_S" \
    --amplitude-uA "$WGP_AMPLITUDE_UA" \
    --frequency-hz "$WGP_FREQUENCY_HZ" \
    --phase-us "$WGP_PHASE_US" \
    --burst-n "$WGP_BURST_N" \
    --tick-rate-hz "$WGP_TICK_RATE_HZ" \
    --cycles "$WGP_CYCLES" \
    "${wgp_raw_args[@]}" \
    "${wgp_gate_args[@]}" \
    "${wgp_adaptive_args[@]}" \
    "${wgp_policy_args[@]}" \
    "${wgp_scan_args[@]}" \
    "${assay_args[@]}"
}

refresh_training_artifacts() {
  case "${REFRESH_TRAINING_ARTIFACTS,,}" in
    1|true|yes|on)
      log "refreshing BioLLM trainer artifacts if upload state changed"
      python3 -m cl1_data_framework.training_artifacts \
        --real-state "$CL_EXPORT_STATE" \
        --synthetic-state "$SYNTHETIC_EXPORT_STATE" \
        --out-dir "$TRAINING_ARTIFACT_DIR" \
        --bin-ms "$TRAINING_ARTIFACT_BIN_MS" \
        --window-s "$TRAINING_ARTIFACT_WINDOW_S" \
        --skip-if-current
      ;;
  esac
}

refresh_synthetic_from_signals() {
  case "${REFRESH_SYNTHETIC_FROM_SIGNALS,,}" in
    1|true|yes|on)
      if [ -z "${COS_ACCESS_KEY_ID:-}" ] || [ -z "${COS_SECRET_ACCESS_KEY:-}" ]; then
        log "COS credentials missing; skipping strict-signal synthetic refresh"
        return 0
      fi
      log "refreshing strict-signal synthetic native HDF5 if signal index changed"
      python3 -m cl1_data_framework.synthetic_refresh \
        --real-state "$CL_EXPORT_STATE" \
        --synthetic-state "$SYNTHETIC_EXPORT_STATE" \
        --signal-index-dir "$SYNTHETIC_SIGNAL_INDEX_DIR" \
        --synthetic-dir "$SYNTHETIC_HDF5_DIR" \
        --refresh-state "$SYNTHETIC_REFRESH_STATE" \
        --bucket "$COS_BUCKET" \
        --machines "$SYNTHETIC_TEMPLATE_MACHINES" \
        --duration-s "$SYNTHETIC_TEMPLATE_DURATION_S" \
        --fps "$SYNTHETIC_TEMPLATE_FPS" \
        --channels "$SYNTHETIC_TEMPLATE_CHANNELS" \
        --seed "$SYNTHETIC_TEMPLATE_SEED" \
        --max-templates "$SYNTHETIC_TEMPLATE_MAX_TEMPLATES"
      ;;
  esac
}

loop() {
  exec 9>"$STATE_DIR/runner.lock"
  if ! flock -n 9; then
    log "runner already active"
    exit 0
  fi
  log "runner started pid=$$"
  while true; do
    load_config
    started="$(date +%s)"
    if run_once; then
      :
    else
      rc=$?
      log "run_once failed rc=$rc"
    fi
    elapsed="$(( $(date +%s) - started ))"
    sleep_s="$(( COLLECT_INTERVAL_S - elapsed ))"
    if [ "$sleep_s" -lt 30 ]; then
      sleep_s=30
    fi
    log "sleeping seconds=$sleep_s"
    sleep "$sleep_s"
  done
}

case "${1:-loop}" in
  once) run_once ;;
  assay-once) run_assay_once ;;
  loop) loop ;;
  *) echo "usage: $0 [once|assay-once|loop]" >&2; exit 2 ;;
esac
