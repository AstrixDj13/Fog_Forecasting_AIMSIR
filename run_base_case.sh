#!/bin/bash
# run_base_case.sh
# FogNet pipeline on OpenShift: ERA5 data preparation, then the paper-faithful FogNet
# for every lead time in LEADS (one run per seed), reference forecasts and summaries.
set -e

# --- Configuration ---
START_YEAR=2011
END_YEAR=2022
TRAIN_YEARS="2011,2012,2013,2014,2015,2016,2017,2019,2021"
VAL_YEARS="2018,2020"
TEST_YEARS="2022"

TARGET_MODE="C"
# Fog label stations: one 32x32 patch centred on each, every year used for every station
STATIONS="EICK,EIKN,EIDW"          # Cork, Knock, Dublin
# Lead times: inputs at t are labelled with fog at t + lead (0 = diagnosis at the input time)
LEADS="0 6 12 24"
# Months of the label time to keep (Cork fog varies little through the year, Met Eireann)
MONTHS="all"
# Input history: fields at t-12 h and t-6 h are stacked with those at t
HISTORY_HOURS="6,12"
BATCH_SIZE=32
EPOCHS=50
# Hyperparameters: paper Table 2 (24 h) by default; set to the grid search's selected
# setting (base_case_output/Grid_*/best_config.txt) to run the tuned configuration.
LEARNING_RATE=0.0009
WEIGHT_PENALTY=0.001
DROPOUT=0.4
# One training run per seed and lead time; results reported as mean +/- std over seeds.
# With three stations each run takes roughly 1.5-2 h.
SEEDS="1 2 3"

export PYTHONPATH="$HOME/persistent_packages:$PYTHONPATH"
export LD_LIBRARY_PATH=/lib64:/usr/lib64:$LD_LIBRARY_PATH

# --- Run folder: everything this pipeline run produces goes here ---
RUN_ID="Run_$(date +%Y%m%d_%H%M%S)"
RUN_DIR="./base_case_output/${RUN_ID}"
mkdir -p "$RUN_DIR"
exec > >(tee -a "$RUN_DIR/pipeline.log") 2>&1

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
    echo "stations:        $STATIONS"
    echo "leads:           $LEADS"
    echo "history_hours:   $HISTORY_HOURS"
    echo "months:          $MONTHS"
    echo "batch_size:      $BATCH_SIZE"
    echo "epochs:          $EPOCHS"
    echo "learning_rate:   $LEARNING_RATE"
    echo "weight_penalty:  $WEIGHT_PENALTY"
    echo "dropout:         $DROPOUT"
    echo "seeds:           $SEEDS"
} > "$RUN_DIR/run_config.txt"
git diff > "$RUN_DIR/uncommitted.diff" 2>/dev/null || true

echo "=========================================================="
echo "    FogNet OpenShift Pipeline ($START_YEAR - $END_YEAR)"
echo "    Stations: $STATIONS   Leads: $LEADS h"
echo "    Run folder: $RUN_DIR"
echo "=========================================================="

# 1. Prepare data (cubes once per station-year, labels per lead; finished station-years are skipped)
echo "[STEP 1] Checking data availability..."
DATA_MISSING=0
for YEAR in $(seq $START_YEAR $END_YEAR); do
    for ST in ${STATIONS//,/ }; do
        # Label files are written last, so their presence means the station-year is done
        # (station-years without any observation have empty label files and no cubes)
        for LEAD in $LEADS; do
            [ -f "./data/${LEAD}HOURS/TARGET/target${YEAR}_${ST}_${LEAD}.csv" ] || DATA_MISSING=1
        done
    done
done
if [ $DATA_MISSING -eq 0 ]; then
    echo "[STEP 1] All cubes and labels found. Skipping data preparation."
else
    echo "[STEP 1] Preparing missing station-years (Mode $TARGET_MODE)..."
    python prepare_base_case_data.py \
        --start_year $START_YEAR --end_year $END_YEAR \
        --stations "$STATIONS" \
        --lead_hours "${LEADS// /,}" \
        --target_mode $TARGET_MODE \
        --months "$MONTHS" \
        --history_hours "$HISTORY_HOURS"
fi

# 2. Train and evaluate, per lead time and seed
echo "[GPU] Detecting available GPU/MIG instance..."
MIG_UUID=$(nvidia-smi -L 2>/dev/null | grep -oP 'MIG-[a-f0-9-]+' | head -1)
if [ -n "$MIG_UUID" ]; then
    export CUDA_VISIBLE_DEVICES="$MIG_UUID"
    echo "[GPU] MIG instance found: $MIG_UUID"
elif nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
    export CUDA_VISIBLE_DEVICES=0
    echo "[GPU] Standard GPU found. CUDA_VISIBLE_DEVICES=0"
else
    echo "[GPU] WARNING: No GPU found. Training will use CPU."
fi

for LEAD in $LEADS; do
    LEAD_DIR="$RUN_DIR/lead_${LEAD}h"
    SEED_DIRS=""
    for SEED in $SEEDS; do
        echo "[STEP 2] Lead $LEAD h, seed $SEED -> $LEAD_DIR/seed_${SEED}"
        python src/train.py \
            --name "BaseCase_S3" \
            --directory "./data/" \
            --output_directory "$LEAD_DIR/seed_${SEED}" \
            --time_horizon $LEAD \
            --stations "$STATIONS" \
            --train_years "$TRAIN_YEARS" \
            --val_years "$VAL_YEARS" \
            --test_years "$TEST_YEARS" \
            --batch_size $BATCH_SIZE \
            --epochs $EPOCHS \
            --learning_rate $LEARNING_RATE \
            --weight_penalty $WEIGHT_PENALTY \
            --dropout $DROPOUT \
            --seed $SEED \
            --force
        SEED_DIRS="$SEED_DIRS $LEAD_DIR/seed_${SEED}"
    done

    # 3. Summary over seeds and reference forecasts for this lead time
    echo "[STEP 3] Lead $LEAD h: summarising seeds and computing reference forecasts..."
    python summarize_runs.py --runs $SEED_DIRS --out "$LEAD_DIR/seed_summary.csv"
    python reference_baselines.py \
        --data_dir "./data" \
        --lead_hours $LEAD \
        --stations "$STATIONS" \
        --train_years "$TRAIN_YEARS" \
        --val_years "$VAL_YEARS" \
        --test_years "$TEST_YEARS" \
        --out "$LEAD_DIR/reference_baselines.csv"
done

# 4. Skill against lead time
echo "[STEP 4] Summarising all lead times..."
python lead_summary.py --sweep_dir "$RUN_DIR"

echo "finished:        $(date '+%Y-%m-%d %H:%M:%S %Z')" >> "$RUN_DIR/run_config.txt"
echo "=========================================================="
echo "    Pipeline Completed. Outputs in $RUN_DIR"
echo "=========================================================="
