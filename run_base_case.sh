#!/bin/bash
# run_base_case.sh
# Main execution wrapper for FogNet Base Case Pipeline on OpenShift
set -e

# --- Configuration ---
# Data preparation will fetch from the min to max of these years
START_YEAR=2011
END_YEAR=2022

# Explicitly define Train, Validation, and Test years for model training
TRAIN_YEARS="2011,2012,2013,2014,2015,2016,2017,2019,2021"
VAL_YEARS="2018,2020"
TEST_YEARS="2022"

TARGET_MODE="C"
# Forecast lead time: inputs at time t are labelled with fog at t + LEAD_HOURS
LEAD_HOURS=24
# Fog label station: Cork (inside the ERA5 domain; second-foggiest Irish airport, ~98 fog days/yr)
ASOS_STATIONS="EICK"
# Months of the label time to keep. Cork fog varies little through the year
# (Met Eireann), so all months are used.
MONTHS="all"
# Input history: fields at t-12 h and t-6 h are stacked with those at t
HISTORY_HOURS="6,12"
BATCH_SIZE=32
EPOCHS=50
# One training run per seed; results are reported as mean +/- std over the seeds.
# Each run takes roughly 30-40 min.
SEEDS="1 2 3 4 5"

export PYTHONPATH="$HOME/persistent_packages:$PYTHONPATH"
export LD_LIBRARY_PATH=/lib64:/usr/lib64:$LD_LIBRARY_PATH

# --- Run folder: everything this pipeline run produces goes here ---
RUN_ID="Run_$(date +%Y%m%d_%H%M%S)"
RUN_DIR="./base_case_output/${RUN_ID}"
mkdir -p "$RUN_DIR"
# Copy all console output of this run into the run folder
exec > >(tee -a "$RUN_DIR/pipeline.log") 2>&1

# Record the settings and the exact code version, for reproducibility
{
    echo "run_id:          $RUN_ID"
    echo "started:         $(date '+%Y-%m-%d %H:%M:%S %Z')"
    echo "git_commit:      $(git rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "uncommitted:     $(git status --porcelain --untracked-files=no 2>/dev/null | wc -l) tracked file(s) changed (see uncommitted.diff)"
    echo "years:           $START_YEAR-$END_YEAR"
    echo "train_years:     $TRAIN_YEARS"
    echo "val_years:       $VAL_YEARS"
    echo "test_years:      $TEST_YEARS"
    echo "target_mode:     $TARGET_MODE"
    echo "stations:        $ASOS_STATIONS"
    echo "lead_hours:      $LEAD_HOURS"
    echo "history_hours:   $HISTORY_HOURS"
    echo "months:          $MONTHS"
    echo "batch_size:      $BATCH_SIZE"
    echo "epochs:          $EPOCHS"
    echo "seeds:           $SEEDS"
} > "$RUN_DIR/run_config.txt"
git diff > "$RUN_DIR/uncommitted.diff" 2>/dev/null || true

echo "=========================================================="
echo "    FogNet OpenShift Base Case Pipeline ($START_YEAR - $END_YEAR)"
echo "    Run folder: $RUN_DIR"
echo "=========================================================="

# 1. Prepare data directly from remote S3 Zarr store (skip if ALL years already done)
echo "[STEP 1] Checking data availability for years $START_YEAR to $END_YEAR..."
DATA_MISSING=0
MISSING_YEARS=""
for YEAR in $(seq $START_YEAR $END_YEAR); do
    PROBE="./data/${LEAD_HOURS}HOURS/INPUT/ERA5_CUBE_${YEAR}_PhG1_${LEAD_HOURS}.npy"
    TARGET="./data/${LEAD_HOURS}HOURS/TARGET/target${YEAR}_${LEAD_HOURS}.csv"
    if [ ! -f "$PROBE" ] || [ ! -f "$TARGET" ]; then
        DATA_MISSING=1
        MISSING_YEARS="$MISSING_YEARS $YEAR"
    fi
done

if [ $DATA_MISSING -eq 0 ]; then
    echo "[STEP 1] All data cubes and targets found for years $START_YEAR-$END_YEAR. Skipping data preparation."
    echo "         Delete ./data/ and re-run to regenerate from scratch."
else
    # Trim leading space and convert to comma-separated
    MISSING_YEARS_CSV=$(echo "$MISSING_YEARS" | xargs | tr ' ' ',')
    echo "[STEP 1] Missing data for years: $MISSING_YEARS_CSV"
    echo "[STEP 1] Generating Cubes & Targets for missing years only (Mode $TARGET_MODE)..."
    python prepare_base_case_data.py \
        --years "$MISSING_YEARS_CSV" \
        --target_mode $TARGET_MODE \
        --lead_hours $LEAD_HOURS \
        --months "$MONTHS" \
        --history_hours "$HISTORY_HOURS" \
        --asos_stations $ASOS_STATIONS
fi

# 2. Train and Evaluate
echo "[STEP 2] Training 3D-CNN Model..."

echo "  -> Training Years:   $TRAIN_YEARS"
echo "  -> Validation Years: $VAL_YEARS"
echo "  -> Testing Years:    $TEST_YEARS"

# --- Auto-detect MIG GPU UUID for H100 MIG mode ---
echo "[GPU] Detecting available GPU/MIG instance..."
MIG_UUID=$(nvidia-smi -L 2>/dev/null | grep -oP 'MIG-[a-f0-9-]+' | head -1)
if [ -n "$MIG_UUID" ]; then
    export CUDA_VISIBLE_DEVICES="$MIG_UUID"
    echo "[GPU] MIG instance found: $MIG_UUID"
    echo "[GPU] CUDA_VISIBLE_DEVICES set to: $CUDA_VISIBLE_DEVICES"
elif nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
    export CUDA_VISIBLE_DEVICES=0
    echo "[GPU] Standard GPU found. CUDA_VISIBLE_DEVICES=0"
else
    echo "[GPU] WARNING: No GPU found. Training will use CPU."
fi

for SEED in $SEEDS; do
    echo "[STEP 2] Training run with seed $SEED -> $RUN_DIR/seed_${SEED}"
    python src/train.py \
        --name "BaseCase_S3" \
        --directory "./data/" \
        --output_directory "$RUN_DIR/seed_${SEED}" \
        --time_horizon $LEAD_HOURS \
        --train_years "$TRAIN_YEARS" \
        --val_years "$VAL_YEARS" \
        --test_years "$TEST_YEARS" \
        --batch_size $BATCH_SIZE \
        --epochs $EPOCHS \
        --seed $SEED \
        --force
done

# 3. Summary over seeds and reference forecasts (climatology, persistence, logistic regression)
echo "[STEP 3] Summarising runs and computing reference forecasts..."
SEED_DIRS=""
for SEED in $SEEDS; do SEED_DIRS="$SEED_DIRS $RUN_DIR/seed_${SEED}"; done
python summarize_runs.py --runs $SEED_DIRS --out "$RUN_DIR/seed_summary.csv"
python reference_baselines.py \
    --data_dir "./data" \
    --lead_hours $LEAD_HOURS \
    --train_years "$TRAIN_YEARS" \
    --val_years "$VAL_YEARS" \
    --test_years "$TEST_YEARS" \
    --out "$RUN_DIR/reference_baselines.csv"

echo "finished:        $(date '+%Y-%m-%d %H:%M:%S %Z')" >> "$RUN_DIR/run_config.txt"
echo "=========================================================="
echo "    Pipeline Completed. Outputs in $RUN_DIR"
echo "=========================================================="
