#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Bill-Cipher: Phase 1, 2 & 3 Execution on RTX 5090 (Voices-Store / Manual Dataset)
# ==============================================================================

SOURCE="${SOURCE:-voices_store}"
REPO="${REPO:?set REPO to the destination dataset repo}"
DATA_DIR="${DATA_DIR:-data/manual}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/manual}"
DEST_DIR="${DEST_DIR:-dataset/manual}"
NUM_SHARDS="${NUM_SHARDS:-4}"
WITH_T2T="${WITH_T2T:-true}"

# Parse optional CLI flags
while [[ $# -gt 0 ]]; do
  case "$1" in
    --num-shards|-n)
      NUM_SHARDS="$2"
      shift 2
      ;;
    --num-shards=*)
      NUM_SHARDS="${1#*=}"
      shift 1
      ;;
    --source)
      SOURCE="$2"
      shift 2
      ;;
    --source=*)
      SOURCE="${1#*=}"
      shift 1
      ;;
    --repo)
      REPO="$2"
      shift 2
      ;;
    --repo=*)
      REPO="${1#*=}"
      shift 1
      ;;
    --data-dir)
      DATA_DIR="$2"
      shift 2
      ;;
    --data-dir=*)
      DATA_DIR="${1#*=}"
      shift 1
      ;;
    --output-dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --output-dir=*)
      OUTPUT_DIR="${1#*=}"
      shift 1
      ;;
    --dest-dir)
      DEST_DIR="$2"
      shift 2
      ;;
    --dest-dir=*)
      DEST_DIR="${1#*=}"
      shift 1
      ;;
    --with-t2t)
      WITH_T2T="true"
      shift 1
      ;;
    --no-t2t)
      WITH_T2T="false"
      shift 1
      ;;
    --help|-h)
      echo "Usage: $0 [--num-shards N] [--source SOURCE] [--repo REPO] [--data-dir DIR] [--output-dir DIR] [--dest-dir DIR] [--with-t2t|--no-t2t]"
      echo "  --num-shards, -n N   Number of parallel worker shards (default: 4, or \$NUM_SHARDS)"
      echo "  --source SOURCE      Source dataset name from registry (default: ${SOURCE})"
      echo "  --repo REPO          Target Hugging Face repository (default: ${REPO})"
      echo "  --data-dir DIR       Input data directory (default: ${DATA_DIR})"
      echo "  --output-dir DIR     Pipeline outputs directory (default: ${OUTPUT_DIR})"
      echo "  --dest-dir DIR       Exported dataset directory (default: ${DEST_DIR})"
      echo "  --with-t2t           Enable T2T / NMT translation stage (default: true, or \$WITH_T2T)"
      echo "  --no-t2t             Disable T2T / NMT translation stage"
      exit 0
      ;;
    *)
      echo "[WARNING] Unknown argument: $1" >&2
      shift 1
      ;;
  esac
done

if ! [[ "$NUM_SHARDS" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: NUM_SHARDS must be a positive integer, got '${NUM_SHARDS}'" >&2
  exit 1
fi

# Token separation: Read token for source datasets vs Write token for destination repo
HF_READ_TOKEN="${HF_READ_TOKEN:?HF_VOICES_STORE_TOKEN must be set}"
HF_WRITE_TOKEN="${HF_WRITE_TOKEN:?HF_WRITE_TOKEN must be set}"

export HF_READ_TOKEN
export HF_WRITE_TOKEN
export HF_TOKEN="${HF_WRITE_TOKEN}"
export BILL_CIPHER_DISABLE_LLM=1

echo "=== 1. Checking Environment ==="
if [ -z "${TMUX:-}" ]; then
    echo "[INFO] Running outside tmux. Tip: Consider running inside tmux ('tmux new -s bill_cipher') for long GPU jobs."
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
echo "[OK] Parallel Sharding: NUM_SHARDS=${NUM_SHARDS}"
echo "[OK] Source: ${SOURCE}"
echo "[OK] Read Token configured for ${SOURCE}."
echo "[OK] Write Token configured for ${REPO}."
echo "[OK] LLM Guard: BILL_CIPHER_DISABLE_LLM=1"

if [ "$WITH_T2T" = "true" ]; then
    echo "[OK] T2T / NMT Translation: ENABLED (IndicTrans2 1B local model, zero LLM)"
    T2T_FLAG="--with-t2t"
else
    echo "[INFO] T2T / NMT Translation: DISABLED (--no-t2t specified)"
    T2T_FLAG=""
fi

echo "=== 2. Downloading Neural Models (Canary / IndicTranscribe, Vakyansh, Cadence, IndicTrans2) ==="
uv run python scripts/download_models.py

echo "=== 3. Ingesting Audio & Metadata from ${SOURCE} into ${DATA_DIR} ==="
uv run python scripts/fetch_hf_audio.py --source "${SOURCE}" --out "${DATA_DIR}" --token "${HF_READ_TOKEN}"

echo "=== 4. Running Phase 1 (ASR + Aligner), Phase 2 (Punctuation) & Phase 3 (IndicTrans2 NMT) ==="
mkdir -p "${OUTPUT_DIR}"

MANIFEST_FILE="${DATA_DIR}/dataset_manifest.json"

if [ "$NUM_SHARDS" -eq 1 ]; then
    echo "[INFO] Running single worker synchronously in foreground..."
    uv run python -m src.cli "${DATA_DIR}" "${OUTPUT_DIR}" --staged ${T2T_FLAG} --no-llm --manifest "${MANIFEST_FILE}"
else
    echo "[INFO] Launching ${NUM_SHARDS} parallel workers on GPU..."
    worker_pids=()

    cleanup_workers() {
        echo ""
        echo "[WARNING] Signal caught! Terminating background worker shards..."
        for pid in "${worker_pids[@]}"; do
            if kill -0 "$pid" 2>/dev/null; then
                kill -TERM "$pid" 2>/dev/null || true
            fi
        done
        exit 130
    }
    trap cleanup_workers SIGINT SIGTERM

    for (( shard=0; shard<NUM_SHARDS; shard++ )); do
        shard_log="${OUTPUT_DIR}/shard_${shard}.log"
        echo "[INFO] Launching Shard ${shard}/${NUM_SHARDS} (log: ${shard_log})..."
        uv run python -m src.cli "${DATA_DIR}" "${OUTPUT_DIR}" --staged ${T2T_FLAG} --no-llm --manifest "${MANIFEST_FILE}" --num-shards "${NUM_SHARDS}" --shard-id "${shard}" > "${shard_log}" 2>&1 &
        worker_pids+=("$!")
    done

    echo "[INFO] All ${NUM_SHARDS} workers active. Monitoring progress..."
    shopt -s nullglob
    while true; do
        active_count=0
        for pid in "${worker_pids[@]}"; do
            if kill -0 "$pid" 2>/dev/null; then
                active_count=$((active_count + 1))
            fi
        done

        if [ "$active_count" -eq 0 ]; then
            break
        fi

        json_done_files=("${OUTPUT_DIR}"/*.json)
        total_done="${#json_done_files[@]}"
        echo -ne "[PROGRESS] Active workers: ${active_count}/${NUM_SHARDS} | Completed JSONs: ${total_done}\r"
        sleep 5
    done
    echo ""

    failed_shards=()
    for (( shard=0; shard<NUM_SHARDS; shard++ )); do
        pid="${worker_pids[$shard]}"
        if wait "$pid"; then
            echo "[OK] Shard ${shard} completed successfully."
        else
            echo "[ERROR] Shard ${shard} (PID ${pid}) failed! Check ${OUTPUT_DIR}/shard_${shard}.log for details." >&2
            failed_shards+=("$shard")
        fi
    done

    trap - SIGINT SIGTERM

    if [ ${#failed_shards[@]} -gt 0 ]; then
        echo "[FATAL] The following shard(s) failed during execution: ${failed_shards[*]}" >&2
        echo "Check the corresponding logs in ${OUTPUT_DIR}/shard_<id>.log for traceback." >&2
        exit 1
    fi
fi

echo "=== 5. Checking for Failed Clips ==="
shopt -s nullglob
failed_candidates=("${OUTPUT_DIR}"/failed_clips.log "${OUTPUT_DIR}"/failed_clips_shard_*.log)
active_failed_logs=()
for flog in "${failed_candidates[@]}"; do
    if [[ ! "$flog" =~ _run[0-9]+\.log$ ]]; then
        active_failed_logs+=("$flog")
    fi
done

total_failed=0
if [ ${#active_failed_logs[@]} -gt 0 ]; then
    for flog in "${active_failed_logs[@]}"; do
        if [ -s "$flog" ]; then
            count=$(wc -l < "$flog" || echo "0")
            total_failed=$((total_failed + count))
        fi
    done
fi

if [ "$total_failed" -gt 0 ]; then
    echo "Found ${total_failed} failed clip event(s) across: ${active_failed_logs[*]}"
    echo "Archiving failed clip logs and retrying..."
    for flog in "${active_failed_logs[@]}"; do
        mv "$flog" "${flog%.log}_run1.log"
    done

    if [ "$NUM_SHARDS" -eq 1 ]; then
        echo "[INFO] Retrying synchronously (NUM_SHARDS=1)..."
        uv run python -m src.cli "${DATA_DIR}" "${OUTPUT_DIR}" --staged ${T2T_FLAG} --no-llm --manifest "${MANIFEST_FILE}" || true
    else
        echo "[INFO] Retrying across ${NUM_SHARDS} parallel workers..."
        retry_pids=()
        for (( shard=0; shard<NUM_SHARDS; shard++ )); do
            uv run python -m src.cli "${DATA_DIR}" "${OUTPUT_DIR}" --staged ${T2T_FLAG} --no-llm --manifest "${MANIFEST_FILE}" --num-shards "${NUM_SHARDS}" --shard-id "${shard}" >> "${OUTPUT_DIR}/shard_${shard}.log" 2>&1 &
            retry_pids+=("$!")
        done
        for (( shard=0; shard<NUM_SHARDS; shard++ )); do
            wait "${retry_pids[$shard]}" || true
        done
    fi

    # Re-check for remaining failures
    new_failed_candidates=("${OUTPUT_DIR}"/failed_clips.log "${OUTPUT_DIR}"/failed_clips_shard_*.log)
    remaining_failed=()
    for flog in "${new_failed_candidates[@]}"; do
        if [ -s "$flog" ] && [[ ! "$flog" =~ _run[0-9]+\.log$ ]]; then
            remaining_failed+=("$flog")
        fi
    done

    if [ ${#remaining_failed[@]} -gt 0 ]; then
        echo "[WARNING] Some clips still failed after retry. See: ${remaining_failed[*]}."
    else
        echo "[OK] All failed clips recovered successfully on retry!"
    fi
else
    echo "[OK] No failed clips found across execution!"
fi

echo "=== 6. Exporting Manual Dataset (Hybrid A1 + A2) ==="
CACHE_FILE="${DATA_DIR}/voices_store_cache.json"
uv run python -m scripts.export_manual_dataset \
    --outputs "${OUTPUT_DIR}" \
    --dest "${DEST_DIR}" \
    --cache "${CACHE_FILE}" \
    --manifest "${MANIFEST_FILE}" \
    --require-translation

echo "=== 7. Validating Export Against Sarvam §5.2 Specification ==="
uv run python -c "from pathlib import Path; from scripts.validate_part_a import validate_manifest; import sys; sys.exit(validate_manifest(Path('${DEST_DIR}')))"

echo "=== 8. Uploading Hybrid Dataset to HF (${REPO}) in One Atomic Commit ==="
if [ "$WITH_T2T" = "true" ]; then
    PUSH_TRANS_FLAG="--require-translation"
else
    PUSH_TRANS_FLAG="--allow-no-translation"
fi

uv run python -m scripts.push_to_hf \
    --repo "${REPO}" \
    --outputs "${OUTPUT_DIR}" \
    --dest "${DEST_DIR}" \
    --manifest "${MANIFEST_FILE}" \
    --cache "${CACHE_FILE}" \
    --source-type manual \
    ${PUSH_TRANS_FLAG} \
    --token "${HF_WRITE_TOKEN}"

echo "=== Pipeline Completed Successfully! ==="
