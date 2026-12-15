#!/bin/bash
# ============================================================
# run_all.sh — Full Objective 3 experiment runner
# All jobs run via nohup, PIDs saved for monitoring
# ============================================================
#
# Usage:
#   chmod +x run_all.sh
#   ./run_all.sh            # run everything in sequence
#   ./run_all.sh baselines  # only Phase 2 (baseline A/B/C)
#   ./run_all.sh hmse       # only Phase 3 (HMSE detection)
#   ./run_all.sh resume     # resume all interrupted jobs
#   ./run_all.sh status     # check which jobs are done
#
# Monitor any job:
#   tail -f logs/baseline_A.log
#   tail -f logs/hmse_C.log
#
# Check GPU:
#   watch -n5 nvidia-smi
# ============================================================

set -e

# ── Conda / Python ───────────────────────────────────────────
# Use xview_env which has torch, ultralytics, cv2 installed
source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null || \
    source "$HOME/miniconda3/etc/profile.d/conda.sh" 2>/dev/null || \
    source "$HOME/anaconda3/etc/profile.d/conda.sh" 2>/dev/null || true
conda activate xview_env 2>/dev/null || true

# Point PYTHON to xview_env explicitly as fallback
PYTHON=$(conda run -n xview_env which python3 2>/dev/null || which python3)
echo "[INFO] Using Python: $PYTHON"
"$PYTHON" -c "import torch; print('[INFO] torch', torch.__version__)" 2>/dev/null || \
    echo "[WARN] torch not found in $PYTHON"

# ── Paths ────────────────────────────────────────────────────
SCRIPTS_DIR="/workspace/scripts/o3"
OUTPUT_DIR="/workspace/scripts/o3/pipeline_results"
LOG_DIR="$OUTPUT_DIR/logs"
YOLO_DATA_DIR="/workspace/scripts/o3/yolo_data"
HMSE_CKPT="$OUTPUT_DIR/hmse/best_model.pth"
EPOCHS=150
SEED=42

mkdir -p "$LOG_DIR"
mkdir -p "$OUTPUT_DIR"
mkdir -p "$YOLO_DATA_DIR"

# ── Helpers ──────────────────────────────────────────────────
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }
save_pid() { echo "$2" > "$LOG_DIR/pid_$1.txt"; }
load_pid() { cat "$LOG_DIR/pid_$1.txt" 2>/dev/null || echo ""; }

check_done() {
    # Returns 0 (done) or 1 (not done) for a run
    local name="$1"
    local state_file
    case "$name" in
        baseline_*)
            pipe="${name#baseline_}"
            state_file="$OUTPUT_DIR/pipeline_${pipe}_ep${EPOCHS}_s${SEED}/run_state.json"
            ;;
        hmse_*)
            pipe="${name#hmse_}"
            state_file="$OUTPUT_DIR/hmse/hmse_pipeline_${pipe}_ep${EPOCHS}_s${SEED}/run_state.json"
            ;;
        hmse_pretrain)
            state_file="$OUTPUT_DIR/hmse/training_complete.flag"
            ;;
        *)
            return 1
            ;;
    esac
    if [ -f "$state_file" ]; then
        phase=$("$PYTHON" -c "import json; d=json.load(open('$state_file')); print(d.get('phase',''))" 2>/dev/null || echo "")
        [ "$phase" = "complete" ] && return 0
    fi
    return 1
}

is_running() {
    local pid="$1"
    [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null
}

# ── Phase 0: Install deps ────────────────────────────────────
phase0_install() {
    log "Phase 0: Installing dependencies..."
    pip install ultralytics huggingface_hub datasets h5py scikit-learn \
        --break-system-packages -q
    log "Phase 0: Done."
}

# ── Phase 1: HMSE Pretraining ────────────────────────────────
phase1_hmse_pretrain() {
    local mode="${1:-run}"   # run or resume

    if [ "$mode" != "resume" ] && check_done "hmse_pretrain"; then
        log "Phase 1: HMSE pretraining already done. Skipping."
        return 0
    fi

    local pid
    pid=$(load_pid "hmse_pretrain")
    if is_running "$pid"; then
        log "Phase 1: HMSE pretraining already running (PID=$pid)"
        return 0
    fi

    log "Phase 1: Starting HMSE pretraining..."

    HMSE_TRAIN="/workspace/scripts/o2/hmse_train.py"
    if [ ! -f "$HMSE_TRAIN" ]; then
        log "ERROR: hmse_train.py not found at $HMSE_TRAIN"
        log "Upload it first, then re-run."
        exit 1
    fi

    nohup "$PYTHON" "$HMSE_TRAIN" \
        --areas rotterdam_port dubai_jebel_ali frankfurt_airport shenzhen_port \
        --batch 16 --workers 0 \
        > "$LOG_DIR/hmse_pretrain.log" 2>&1 &

    PID=$!
    save_pid "hmse_pretrain" $PID
    log "Phase 1: HMSE pretraining started (PID=$PID)"
    log "         Monitor: tail -f $LOG_DIR/hmse_pretrain.log"

    # Wait for it to finish before moving to detection
    log "Phase 1: Waiting for pretraining to complete..."
    wait $PID
    EXIT_CODE=$?

    if [ $EXIT_CODE -eq 0 ]; then
        touch "$OUTPUT_DIR/hmse/training_complete.flag"
        log "Phase 1: HMSE pretraining complete!"
    else
        log "Phase 1: HMSE pretraining FAILED (exit code $EXIT_CODE)"
        log "         Check: tail -50 $LOG_DIR/hmse_pretrain.log"
        exit 1
    fi
}

# ── Phase 2: Baseline Detection (A, B, C) ────────────────────
run_baseline() {
    local pipe="$1"
    local mode="${2:-run}"   # run or resume
    local name="baseline_${pipe}"

    if [ "$mode" != "resume" ] && check_done "$name"; then
        log "Phase 2 Pipeline $pipe: Already complete. Skipping."
        return 0
    fi

    local pid
    pid=$(load_pid "$name")
    if is_running "$pid"; then
        log "Phase 2 Pipeline $pipe: Already running (PID=$pid)"
        return 0
    fi

    local resume_flag=""
    [ "$mode" = "resume" ] && resume_flag="--resume"

    log "Phase 2: Starting baseline pipeline $pipe (epochs=$EPOCHS, seed=$SEED)..."

    nohup "$PYTHON" "$SCRIPTS_DIR/cdse_detect_baseline.py" \
        --pipeline "$pipe" \
        --epochs   "$EPOCHS" \
        --seed     "$SEED" \
        $resume_flag \
        > "$LOG_DIR/baseline_${pipe}.log" 2>&1 &

    PID=$!
    save_pid "$name" $PID
    log "Phase 2 Pipeline $pipe: Started (PID=$PID)"
    log "         Monitor: tail -f $LOG_DIR/baseline_${pipe}.log"
}

phase2_baselines() {
    local mode="${1:-run}"
    log "Phase 2: Starting detection baselines (A, B, C)..."

    # Run A, B, C SEQUENTIALLY to avoid OOM and resource contention
    for pipe in A B C; do
        log "Phase 2: Launching Pipeline $pipe (sequential)..."
        run_baseline "$pipe" "$mode"
        pid=$(load_pid "baseline_${pipe}")
        if [ -n "$pid" ] && is_running "$pid"; then
            log "  Waiting for Pipeline $pipe to finish (PID=$pid)..."
            wait "$pid" 2>/dev/null || true
            log "  Pipeline $pipe done."
        fi
    done

    # Check results
    log "Phase 2: Results summary:"
    for pipe in A B C; do
        summary="$OUTPUT_DIR/pipeline_${pipe}_ep${EPOCHS}_s${SEED}/summary.json"
        if [ -f "$summary" ]; then
            map50=$("$PYTHON" -c "import json; d=json.load(open('$summary')); v=d.get('map50'); print(f'{v*100:.1f}' if v else 'N/A')" 2>/dev/null || echo "N/A")
            paper=$("$PYTHON" -c "import json; d=json.load(open('$summary')); print(d.get('paper_map50_50ep','?'))" 2>/dev/null || echo "?")
            log "  Pipeline $pipe: mAP@0.5=${map50}  (paper 50ep: ${paper})"
        else
            log "  Pipeline $pipe: No results yet"
        fi
    done
}

# ── Phase 3: HMSE Detection ───────────────────────────────────
run_hmse_detect() {
    local pipe="$1"
    local mode="${2:-run}"
    local name="hmse_${pipe}"

    if [ "$mode" != "resume" ] && check_done "$name"; then
        log "Phase 3 Pipeline $pipe: Already complete. Skipping."
        return 0
    fi

    local pid
    pid=$(load_pid "$name")
    if is_running "$pid"; then
        log "Phase 3 Pipeline $pipe: Already running (PID=$pid)"
        return 0
    fi

    if [ ! -f "$HMSE_CKPT" ]; then
        log "WARNING: HMSE checkpoint not found: $HMSE_CKPT"
        log "         Running with random backbone (no pretrained weights)"
    fi

    local resume_flag=""
    [ "$mode" = "resume" ] && resume_flag="--resume"

    log "Phase 3: Starting HMSE detection pipeline $pipe..."

    nohup "$PYTHON" "$SCRIPTS_DIR/cdse_detect_hmse.py" \
        --hmse-ckpt    "$HMSE_CKPT" \
        --pipeline     "$pipe" \
        --epochs       "$EPOCHS" \
        --seed         "$SEED" \
        --yolo-data-dir "$YOLO_DATA_DIR" \
        --output-dir   "$OUTPUT_DIR/hmse" \
        $resume_flag \
        > "$LOG_DIR/hmse_${pipe}.log" 2>&1 &

    PID=$!
    save_pid "$name" $PID
    log "Phase 3 Pipeline $pipe: Started (PID=$PID)"
    log "         Monitor: tail -f $LOG_DIR/hmse_${pipe}.log"
}

phase3_hmse() {
    local mode="${1:-run}"
    log "Phase 3: Starting HMSE detection (pipeline C)..."
    run_hmse_detect C "$mode"

    pid=$(load_pid "hmse_C")
    if [ -n "$pid" ] && is_running "$pid"; then
        log "Phase 3: Waiting for HMSE detection (PID=$pid)..."
        wait "$pid" 2>/dev/null || true
    fi

    summary="$OUTPUT_DIR/hmse/hmse_pipeline_C_ep${EPOCHS}_s${SEED}/summary.json"
    if [ -f "$summary" ]; then
        map50=$("$PYTHON" -c "import json; d=json.load(open('$summary')); v=d.get('map50'); print(f'{v*100:.1f}' if v else 'N/A')" 2>/dev/null || echo "N/A")
        log "Phase 3: HMSE Detection mAP@0.5=${map50}"
    fi
}

# ── Status check ─────────────────────────────────────────────
show_status() {
    log "============================================================"
    log "STATUS CHECK"
    log "============================================================"

    echo ""
    printf "%-25s %-12s %-10s %s\n" "Job" "Phase" "PID" "mAP@0.5"
    printf "%-25s %-12s %-10s %s\n" "---" "-----" "---" "-------"

    for name in hmse_pretrain baseline_A baseline_B baseline_C hmse_C; do
        pid=$(load_pid "$name" 2>/dev/null || echo "")
        running=""
        is_running "$pid" && running="(running)" || running="(stopped)"

        # Get phase
        case "$name" in
            baseline_*)
                pipe="${name#baseline_}"
                sf="$OUTPUT_DIR/pipeline_${pipe}_ep${EPOCHS}_s${SEED}/run_state.json"
                rf="$OUTPUT_DIR/pipeline_${pipe}_ep${EPOCHS}_s${SEED}/summary.json"
                ;;
            hmse_*)
                pipe="${name#hmse_}"
                sf="$OUTPUT_DIR/hmse/hmse_pipeline_${pipe}_ep${EPOCHS}_s${SEED}/run_state.json"
                rf="$OUTPUT_DIR/hmse/hmse_pipeline_${pipe}_ep${EPOCHS}_s${SEED}/summary.json"
                ;;
            hmse_pretrain)
                sf="$OUTPUT_DIR/hmse/training_complete.flag"
                rf=""
                ;;
        esac

        phase="not_started"
        [ -f "$sf" ] && phase=$("$PYTHON" -c "import json; d=json.load(open('$sf')); print(d.get('phase','?'))" 2>/dev/null || echo "started")

        map50="—"
        if [ -n "$rf" ] && [ -f "$rf" ]; then
            map50=$("$PYTHON" -c "import json; d=json.load(open('$rf')); v=d.get('map50'); print(f'{v*100:.1f}%' if v else '—')" 2>/dev/null || echo "—")
        fi

        pid_str="${pid:-—} $running"
        printf "%-25s %-12s %-20s %s\n" "$name" "$phase" "$pid_str" "$map50"
    done

    echo ""
    log "Logs directory: $LOG_DIR"
    echo ""
}

# ── Main dispatcher ───────────────────────────────────────────
MODE="${1:-all}"

case "$MODE" in
    all)
        log "Running full pipeline: Phase 1 → 2 → 3"
        phase0_install
        phase1_hmse_pretrain run
        phase2_baselines run
        phase3_hmse run
        log "ALL PHASES COMPLETE"
        show_status
        ;;

    baselines)
        log "Running Phase 2 (baselines A/B/C) only"
        phase2_baselines run
        ;;

    hmse)
        log "Running Phase 3 (HMSE detection) only"
        phase3_hmse run
        ;;

    pretrain)
        log "Running Phase 1 (HMSE pretraining) only"
        phase1_hmse_pretrain run
        ;;

    resume)
        log "Resuming all interrupted jobs..."
        # Resume in background — check each
        pid=$(load_pid "hmse_pretrain")
        is_running "$pid" || phase1_hmse_pretrain resume

        for pipe in A B C; do
            pid=$(load_pid "baseline_${pipe}")
            is_running "$pid" || run_baseline "$pipe" resume
        done

        pid=$(load_pid "hmse_C")
        is_running "$pid" || run_hmse_detect C resume

        log "Resume commands issued. Monitor:"
        log "  tail -f $LOG_DIR/baseline_A.log"
        log "  tail -f $LOG_DIR/hmse_C.log"
        ;;

    resume_baselines)
        for pipe in A B C; do
            pid=$(load_pid "baseline_${pipe}")
            is_running "$pid" || run_baseline "$pipe" resume
        done
        ;;

    resume_hmse)
        pid=$(load_pid "hmse_C")
        is_running "$pid" || run_hmse_detect C resume
        ;;

    status)
        show_status
        ;;

    kill)
        log "Stopping all jobs..."
        for name in hmse_pretrain baseline_A baseline_B baseline_C hmse_C; do
            pid=$(load_pid "$name" 2>/dev/null || echo "")
            if [ -n "$pid" ] && is_running "$pid"; then
                kill "$pid" && log "Killed $name (PID=$pid)" || true
            fi
        done
        ;;

    *)
        echo "Usage: $0 [all|baselines|hmse|pretrain|resume|resume_baselines|resume_hmse|status|kill]"
        exit 1
        ;;
esac
