#!/bin/bash
{{SBATCH_HEADERS}}

{{MODULE_LOADS}}

export OMP_NUM_THREADS=${THREADS_PER_RANK:-1}

# =========================================================================
# CONFIGURATION VARIABLES RENDERED FROM LEYLA CONFIG
# =========================================================================
INP_FILE="{{INP_FILE}}"
TRAJ_FILE="{{TRAJ_FILE}}"
COORD_DAT="{{COORD_DAT}}"
COORD_XYZ="{{COORD_XYZ}}"
CP2K_BIN="{{CP2K_BIN}}"
CHUNK_ID="{{CHUNK_ID}}"
AUTO_RESUBMIT={{AUTO_RESUBMIT}}
MAX_WALLTIME_RESUBMITS={{MAX_WALLTIME_RESUBMITS}}
JOB_SCRIPT="{{JOB_SCRIPT}}"

BASE_DIR=$PWD
STATUS_FILE="$BASE_DIR/chunk_status.json"
SKIPPED_FILE="$BASE_DIR/skipped_frames.txt"
RESUBMIT_COUNT_FILE="$BASE_DIR/.resubmit_count"

RESUBMIT_COUNT=0
if [ -f "$RESUBMIT_COUNT_FILE" ]; then
    RESUBMIT_COUNT=$(tr -d '[:space:]' < "$RESUBMIT_COUNT_FILE")
    [ -z "$RESUBMIT_COUNT" ] && RESUBMIT_COUNT=0
fi

count_skipped_frames() {
    if [ -f "$SKIPPED_FILE" ]; then
        wc -l < "$SKIPPED_FILE" | tr -d '[:space:]'
    else
        echo 0
    fi
}

write_chunk_status() {
    local st="$1"
    local done_snap="$2"
    local last_snap="${3:-$LAST_SNAPSHOT}"
    local skipped_cnt
    skipped_cnt=$(count_skipped_frames)
    local now_utc
    now_utc=$(date -u "+%Y-%m-%dT%H:%M:%SZ" 2>/dev/null || date "+%Y-%m-%dT%H:%M:%S")
    cat <<EOF > "$STATUS_FILE"
{
  "chunk_id": "$CHUNK_ID",
  "status": "$st",
  "max_done_snap": ${done_snap:-0},
  "last_snapshot": ${last_snap:-0},
  "skipped_count": ${skipped_cnt:-0},
  "resubmit_count": ${RESUBMIT_COUNT:-0},
  "updated_at": "$now_utc"
}
EOF
}

compute_max_done_snap() {
    local max_done=0
    local d
    for d in "$BASE_DIR" "$BASE_DIR"/run_*; do
        [ -d "$d" ] || continue
        if [ -f "$d/$INP_FILE" ]; then
            local df dp de ds lines last_in
            df=$(grep "FIRST_SNAPSHOT" "$d/$INP_FILE" | awk '{print $2}' | tr -d ',\r')
            dp=$(grep -i "PROJECT" "$d/$INP_FILE" | head -n 1 | awk '{print $2}' | tr -d '\r')
            de="$d/${dp}-1.ener"
            ds=0
            if [ -f "$de" ]; then
                lines=$(wc -l < "$de")
                [ "$lines" -gt 1 ] && ds=$((lines - 1))
            fi
            if [ "$ds" -gt 0 ] && [ -n "$df" ]; then
                last_in=$((df + ds - 1))
                [ "$last_in" -gt "$max_done" ] && max_done=$last_in
            fi
        fi
    done
    echo "$max_done"
}

CP2K_PID=""

handle_sigterm() {
    trap - TERM
    echo "WARNING: Received SIGTERM near SLURM walltime limit for chunk '$CHUNK_ID'."
    if [ -n "$CP2K_PID" ] && kill -0 "$CP2K_PID" 2>/dev/null; then
        kill -TERM "$CP2K_PID" 2>/dev/null || true
        wait "$CP2K_PID" 2>/dev/null || true
    fi
    local cur_done
    cur_done=$(compute_max_done_snap)
    if [ "$AUTO_RESUBMIT" -eq 1 ] && [ "$RESUBMIT_COUNT" -lt "$MAX_WALLTIME_RESUBMITS" ]; then
        RESUBMIT_COUNT=$((RESUBMIT_COUNT + 1))
        echo "$RESUBMIT_COUNT" > "$RESUBMIT_COUNT_FILE"
        write_chunk_status "RESUBMITTED" "$cur_done" "$LAST_SNAPSHOT"
        echo "Resubmitting chunk '$CHUNK_ID' (attempt $RESUBMIT_COUNT of $MAX_WALLTIME_RESUBMITS)..."
        (cd "$BASE_DIR" && sbatch "$JOB_SCRIPT") || echo "WARNING: auto-resubmit sbatch failed."
    else
        write_chunk_status "TIMED_OUT_PARTIAL" "$cur_done" "$LAST_SNAPSHOT"
        echo "Clean timeout stop recorded in chunk_status.json (TIMED_OUT_PARTIAL)."
    fi
    exit 0
}

trap handle_sigterm TERM

# =========================================================================
# FAST-EXIT GUARD FOR ALREADY COMPLETED OR EMPTY CHUNKS (e.g. cp2k_prep)
# =========================================================================
if [ -f "$STATUS_FILE" ] && grep -Eq '"status"[[:space:]]*:[[:space:]]*"COMPLETED"' "$STATUS_FILE" 2>/dev/null; then
    echo "Chunk '$CHUNK_ID' is already marked COMPLETED in $STATUS_FILE. Exiting cleanly."
    exit 0
fi

# =========================================================================
# PREVENTIVE SYSTEM CHECK
# =========================================================================
LAST_SNAPSHOT=$(grep "LAST_SNAPSHOT" "$BASE_DIR/$INP_FILE" 2>/dev/null | awk '{print $2}' | tr -d ',\r')

if [ ! -f "$BASE_DIR/$INP_FILE" ]; then
    echo "FATAL ERROR: Input file '$INP_FILE' not found in $BASE_DIR!"
    write_chunk_status "FAILED_FATAL" 0 0
    exit 1
fi

if [ ! -f "$BASE_DIR/$TRAJ_FILE" ]; then
    echo "FATAL ERROR: Trajectory file '$TRAJ_FILE' not found in $BASE_DIR!"
    echo "Check the name of the TRAJ_FILE variable in the script!"
    write_chunk_status "FAILED_FATAL" 0 "${LAST_SNAPSHOT:-0}"
    exit 1
fi

# =========================================================================
# AUTO-RESUME CHECK (IN CASE OF PREVIOUS SLURM TIMEOUT)
# =========================================================================
MAX_DONE_SNAP=0
MAX_RUN_NUM=1

for d in "$BASE_DIR" "$BASE_DIR"/run_*; do
    [ -d "$d" ] || continue
    bname=$(basename "$d")
    if [[ "$bname" =~ ^run_([0-9]+)$ ]]; then
        rnum="${BASH_REMATCH[1]}"
        [ "$rnum" -gt "$MAX_RUN_NUM" ] && MAX_RUN_NUM=$rnum
    fi

    if [ -f "$d/$INP_FILE" ]; then
        DIR_FIRST=$(grep "FIRST_SNAPSHOT" "$d/$INP_FILE" | awk '{print $2}' | tr -d ',\r')
        DIR_PROJ=$(grep -i "PROJECT" "$d/$INP_FILE" | head -n 1 | awk '{print $2}' | tr -d '\r')
        DIR_ENER="$d/${DIR_PROJ}-1.ener"
        DIR_STEPS=0

        if [ -f "$DIR_ENER" ]; then
            LINES=$(wc -l < "$DIR_ENER")
            [ "$LINES" -gt 1 ] && DIR_STEPS=$((LINES - 1))
        fi

        # Last snapshot effectively completed in this directory
        LAST_IN_DIR=$((DIR_FIRST + DIR_STEPS - 1))
        [ "$LAST_IN_DIR" -gt "$MAX_DONE_SNAP" ] && MAX_DONE_SNAP=$LAST_IN_DIR
    fi
done

if [ "$MAX_DONE_SNAP" -gt 0 ]; then
    RESUME_SNAP=$((MAX_DONE_SNAP + 1))
    if [ "$RESUME_SNAP" -gt "$LAST_SNAPSHOT" ]; then
        echo "All snapshots up to $LAST_SNAPSHOT were already completed in previous jobs!"
        write_chunk_status "COMPLETED" "$MAX_DONE_SNAP" "$LAST_SNAPSHOT"
        exit 0
    fi

    RUN_COUNT=$((MAX_RUN_NUM + 1))
    CURRENT_DIR="${BASE_DIR}/run_${RUN_COUNT}"
    mkdir -p "$CURRENT_DIR"

    echo "=========================================================="
    echo "AUTO-RESUME DETECTED: Highest completed snapshot is $MAX_DONE_SNAP."
    echo "Resuming from snapshot $RESUME_SNAP in $CURRENT_DIR..."
    echo "=========================================================="

    cp "${BASE_DIR}/$INP_FILE" "$CURRENT_DIR/" || { echo "Error copying $INP_FILE"; write_chunk_status "FAILED_FATAL" "$MAX_DONE_SNAP" "$LAST_SNAPSHOT"; exit 1; }
    cp "${BASE_DIR}/$TRAJ_FILE" "$CURRENT_DIR/" || { echo "Error copying $TRAJ_FILE"; write_chunk_status "FAILED_FATAL" "$MAX_DONE_SNAP" "$LAST_SNAPSHOT"; exit 1; }
    [ -n "$COORD_DAT" ] && [ -f "${BASE_DIR}/$COORD_DAT" ] && cp "${BASE_DIR}/$COORD_DAT" "$CURRENT_DIR/"
    [ -n "$COORD_XYZ" ] && [ -f "${BASE_DIR}/$COORD_XYZ" ] && cp "${BASE_DIR}/$COORD_XYZ" "$CURRENT_DIR/"

    sed -i "s/.*FIRST_SNAPSHOT.*/      FIRST_SNAPSHOT $RESUME_SNAP/" "$CURRENT_DIR/$INP_FILE"

    CURRENT_DATE=$(date "+%d/%m/%Y %H:%M:%S")
    cat <<EOF > "$CURRENT_DIR/README"
Date: $CURRENT_DATE
Automatic resume after previous SLURM job interruption (last completed snapshot: $MAX_DONE_SNAP).
New start from snapshot $RESUME_SNAP.
EOF
else
    CURRENT_DIR=$BASE_DIR
    RUN_COUNT=1
fi

write_chunk_status "RUNNING" "$MAX_DONE_SNAP" "$LAST_SNAPSHOT"
SYSTEM_CRASHES=0  # Counter for true system/setup errors only

# =========================================================================
# START OF AUTOMATION LOOP
# =========================================================================
while true; do
    echo "=========================================================="
    echo "Starting RUN $RUN_COUNT in folder: $CURRENT_DIR"
    echo "=========================================================="

    cd "$CURRENT_DIR"

    # 1. CP2K Execution (background + wait allows SIGTERM trap to fire immediately)
    mpirun -np $SLURM_NTASKS $CP2K_BIN -i $INP_FILE -o output &
    CP2K_PID=$!
    wait "$CP2K_PID"
    CP2K_STATUS=$?
    CP2K_PID=""

    # If CP2K finished without errors
    if [ $CP2K_STATUS -eq 0 ]; then
        echo "Job completed successfully or reached LAST_SNAPSHOT!"
        FINAL_DONE=$(compute_max_done_snap)
        write_chunk_status "COMPLETED" "$FINAL_DONE" "$LAST_SNAPSHOT"
        break
    fi

    echo "Detected CP2K crash."

    # 2. Crash point identification
    CURRENT_FIRST=$(grep "FIRST_SNAPSHOT" $INP_FILE | awk '{print $2}' | tr -d ',\r')
    PROJECT_NAME=$(grep -i "PROJECT" "$INP_FILE" | head -n 1 | awk '{print $2}' | tr -d '\r')
    ENER_FILE="${PROJECT_NAME}-1.ener"
    COMPLETED_STEPS=0

    if [ -f "$ENER_FILE" ]; then
        LINES=$(wc -l < "$ENER_FILE")
        if [ "$LINES" -gt 1 ]; then
            COMPLETED_STEPS=$((LINES - 1))
        fi
    fi

    # Check if CP2K output contains an explicit SCF failure message
    IS_SCF_FAILURE=0
    if grep -iE "SCF run NOT converged|failed to converge|Maximum number of SCF" output > /dev/null 2>&1; then
        IS_SCF_FAILURE=1
    fi

    # CRITICALITY CHECK:
    if [ $COMPLETED_STEPS -eq 0 ] && [ $IS_SCF_FAILURE -eq 0 ]; then
        SYSTEM_CRASHES=$((SYSTEM_CRASHES + 1))
        echo "WARNING: SYSTEM / SETUP crash on startup! (Attempt $SYSTEM_CRASHES of 2)"

        if [ $SYSTEM_CRASHES -ge 2 ]; then
            echo "FATAL ERROR: CP2K keeps crashing on startup due to non-SCF convergence errors."
            echo "Check output file or cp2k.err to verify permissions, memory, or modules."
            FATAL_DONE=$(compute_max_done_snap)
            write_chunk_status "FAILED_FATAL" "$FATAL_DONE" "$LAST_SNAPSHOT"
            exit 1
        fi
    else
        SYSTEM_CRASHES=0
    fi

    # Calculation of crash and restart points
    FAILED_SNAP=$((CURRENT_FIRST + COMPLETED_STEPS))
    NEXT_SNAP=$((FAILED_SNAP + 1))

    if [ $IS_SCF_FAILURE -eq 1 ]; then
        FAIL_REASON="SCF_NOT_CONVERGED"
    else
        FAIL_REASON="NON_SCF_CRASH_SKIPPED"
    fi
    printf "%s\t%s\n" "$FAILED_SNAP" "$FAIL_REASON" >> "$SKIPPED_FILE"

    if [ $COMPLETED_STEPS -eq 0 ] && [ $IS_SCF_FAILURE -eq 1 ]; then
        echo "The initial snapshot ($FAILED_SNAP) did not reach SCF convergence at the very first step."
    else
        echo "Last snapshot calculated successfully: $((FAILED_SNAP - 1))"
        echo "Crash at snapshot: $FAILED_SNAP"
    fi

    if [ $NEXT_SNAP -gt $LAST_SNAPSHOT ]; then
        echo "All valid snapshots up to $LAST_SNAPSHOT have been processed. Finished."
        FINAL_DONE=$(compute_max_done_snap)
        write_chunk_status "COMPLETED" "$FINAL_DONE" "$LAST_SNAPSHOT"
        break
    fi

    # 3. Creation of new run_n folder
    RUN_COUNT=$((RUN_COUNT + 1))
    NEW_DIR="${BASE_DIR}/run_${RUN_COUNT}"
    mkdir -p "$NEW_DIR"

    echo "Preparing restart from snapshot $NEXT_SNAP in $NEW_DIR..."

    # 4. Copying necessary files
    cp "${BASE_DIR}/$INP_FILE" "$NEW_DIR/" || { echo "Error copying $INP_FILE"; write_chunk_status "FAILED_FATAL" "$(compute_max_done_snap)" "$LAST_SNAPSHOT"; exit 1; }
    cp "${BASE_DIR}/$TRAJ_FILE" "$NEW_DIR/" || { echo "Error copying $TRAJ_FILE"; write_chunk_status "FAILED_FATAL" "$(compute_max_done_snap)" "$LAST_SNAPSHOT"; exit 1; }

    [ -n "$COORD_DAT" ] && [ -f "${BASE_DIR}/$COORD_DAT" ] && cp "${BASE_DIR}/$COORD_DAT" "$NEW_DIR/"
    [ -n "$COORD_XYZ" ] && [ -f "${BASE_DIR}/$COORD_XYZ" ] && cp "${BASE_DIR}/$COORD_XYZ" "$NEW_DIR/"

    # 5. Updating the input file
    sed -i "s/.*FIRST_SNAPSHOT.*/      FIRST_SNAPSHOT $NEXT_SNAP/" "$NEW_DIR/$INP_FILE"

    # 6. Generating the README file
    CURRENT_DATE=$(date "+%d/%m/%Y %H:%M:%S")
    cat <<EOF > "$NEW_DIR/README"
Date: $CURRENT_DATE
Automatic restart after crash at snapshot $FAILED_SNAP.
New start from snapshot $NEXT_SNAP.
EOF

    # 7. Moving to the new folder
    CURRENT_DIR=$NEW_DIR
    write_chunk_status "RUNNING" "$(compute_max_done_snap)" "$LAST_SNAPSHOT"

done

echo "Automation script completed successfully."
