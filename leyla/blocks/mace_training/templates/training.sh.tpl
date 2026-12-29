#!/bin/bash
{{SBATCH_HEADERS}}

#LOAD YOUR MODULES
{{MODULE_LOADS}}

{{ENV_ACTIVATE_LINE}}
unset PYTHONPATH
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
CUEQ_CACHE_BASE="{{NVRTC_CACHE_DIR}}"
export CUEQUIVARIANCE_OPS_NVRTC_CACHE_DIR="${CUEQ_CACHE_BASE}/seed_{{SEED}}_job_${SLURM_JOB_ID:-local}"
export CUEQUIVARIANCE_OPS_PARALLEL_COMPILE=1
mkdir -p "$CUEQUIVARIANCE_OPS_NVRTC_CACHE_DIR"

MACE_ARGS=(
{{MACE_ARGS}}
)

LOG_FILE="mace_training.log"
> "$LOG_FILE"

{{PHASE1_AUTO_RESUME_BLOCK}}

echo "Starting first training phase (Seed {{SEED}})..."

{{PYTHON_BIN}} {{MACE_SCRIPT}} \
    "${MACE_ARGS[@]}" \
    "${PHASE1_EXTRA_ARGS[@]}" \
    --max_num_epochs={{MAX_NUM_EPOCHS}} > "$LOG_FILE" 2>&1 &

MACE_PID=$!
echo "Training started in background with PID: $MACE_PID"

STOPPED_BY_SIGNAL=0
echo "Monitoring log..."
while kill -0 $MACE_PID 2>/dev/null; do
    if tail -n 50 "$LOG_FILE" 2>/dev/null | grep -q "Stopping optimization"; then
        echo "Condition 'Stopping optimization' found! Terminating..."
        STOPPED_BY_SIGNAL=1
        kill -INT $MACE_PID 2>/dev/null
        for t in {1..15}; do
            kill -0 $MACE_PID 2>/dev/null || break
            sleep 1
        done
        if kill -0 $MACE_PID 2>/dev/null; then
            kill -TERM $MACE_PID 2>/dev/null
        fi
        break
    fi
    sleep 5
done

wait $MACE_PID
P1_RC=$?

if [ "$STOPPED_BY_SIGNAL" -eq 0 ] && [ "$P1_RC" -ne 0 ]; then
    echo "ERROR: Phase 1 MACE training (Seed {{SEED}}) exited abnormally with code $P1_RC. Aborting before Phase 2." >&2
    exit "$P1_RC"
fi

echo "Training phase completed. Creating backup..."
BACKUP_DIR="backup_mace_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$BACKUP_DIR"
rsync -a --exclude="$BACKUP_DIR" --exclude="{{SLURM_OUTPUT}}" --exclude="{{SLURM_ERROR}}" --exclude="*.err" --exclude="*.out" ./ "$BACKUP_DIR/"

echo "Starting final phase (--max_num_epochs=0{{PHASE2_RESTART_DESC}})..."
{{PYTHON_BIN}} {{MACE_SCRIPT}} \
    "${MACE_ARGS[@]}" \
    --max_num_epochs=0{{PHASE2_RESTART_ARG}}
P2_RC=$?

if [ "$P2_RC" -ne 0 ]; then
    echo "ERROR: Phase 2 MACE training (Seed {{SEED}}) failed with exit code $P2_RC." >&2
    exit "$P2_RC"
fi

echo "Job completed successfully!"
