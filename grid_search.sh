#!/bin/bash
# grid_search.sh
# Hyperparameter search for the FogNet benchmark, following Kamangir et al. (2021),
# Section 2.4.6: settings within the paper's Table 2 ranges are compared by their
# validation loss, and the best setting is then trained with several seeds.
#
#   Stage 1: one run (seed 1) per L2 / dropout combination
#   Stage 2: the setting with the lowest validation loss, with every seed in SEEDS
#   Stage 3: mean +/- std over the seeds, and the reference forecasts
#
# Requires prepared data (run run_base_case.sh once first).
set -e

# --- Configuration (keep in line with run_base_case.sh) ---
TRAIN_YEARS="2011,2012,2013,2014,2015,2016,2017,2019,2021"
VAL_YEARS="2018,2020"
TEST_YEARS="2022"
START_YEAR=2011
END_YEAR=2022
LEAD_HOURS=24
STATIONS="EICK,EIKN,EIWF"
BATCH_SIZE=32
EPOCHS=50

# Search space, within the paper's Table 2 ranges
# (learning rate 0.0009-0.01, dropout 0.2-0.6, L2 0.00001-0.01)
L2_VALUES="0.00001 0.0001 0.001"
DROPOUT_VALUES="0.2 0.4"
LEARNING_RATE=0.0009
SEARCH_SEED=1
SEEDS="1 2 3 4 5"

export PYTHONPATH="$HOME/persistent_packages:$PYTHONPATH"
export LD_LIBRARY_PATH=/lib64:/usr/lib64:$LD_LIBRARY_PATH

# --- Run folder ---
RUN_ID="Grid_$(date +%Y%m%d_%H%M%S)"
RUN_DIR="./base_case_output/${RUN_ID}"
mkdir -p "$RUN_DIR/stage1" "$RUN_DIR/stage2"
exec > >(tee -a "$RUN_DIR/pipeline.log") 2>&1

{
    echo "run_id:          $RUN_ID"
    echo "started:         $(date '+%Y-%m-%d %H:%M:%S %Z')"
    echo "git_commit:      $(git rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "uncommitted:     $(git status --porcelain --untracked-files=no 2>/dev/null | wc -l) tracked file(s) changed (see uncommitted.diff)"
    echo "train_years:     $TRAIN_YEARS"
    echo "val_years:       $VAL_YEARS"
    echo "test_years:      $TEST_YEARS"
    echo "lead_hours:      $LEAD_HOURS"
    echo "stations:        $STATIONS"
    echo "batch_size:      $BATCH_SIZE"
    echo "epochs:          $EPOCHS (early stopping patience 5)"
    echo "l2_values:       $L2_VALUES"
    echo "dropout_values:  $DROPOUT_VALUES"
    echo "learning_rate:   $LEARNING_RATE"
    echo "search_seed:     $SEARCH_SEED"
    echo "seeds:           $SEEDS"
} > "$RUN_DIR/run_config.txt"
git diff > "$RUN_DIR/uncommitted.diff" 2>/dev/null || true

echo "=========================================================="
echo "    FogNet hyperparameter search"
echo "    Run folder: $RUN_DIR"
echo "=========================================================="

# --- Data must already exist ---
for YEAR in $(seq $START_YEAR $END_YEAR); do
    for ST in ${STATIONS//,/ }; do
        if [ ! -f "./data/ERA5_INPUT/ERA5_CUBE_${YEAR}_${ST}_PhG1.npy" ] || \
           [ ! -f "./data/${LEAD_HOURS}HOURS/TARGET/target${YEAR}_${ST}_${LEAD_HOURS}.csv" ]; then
            echo "ERROR: data for $YEAR / $ST missing. Run run_base_case.sh first to prepare the data."
            exit 1
        fi
    done
done

# --- GPU ---
MIG_UUID=$(nvidia-smi -L 2>/dev/null | grep -oP 'MIG-[a-f0-9-]+' | head -1)
if [ -n "$MIG_UUID" ]; then
    export CUDA_VISIBLE_DEVICES="$MIG_UUID"
    echo "[GPU] MIG instance: $MIG_UUID"
elif nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
    export CUDA_VISIBLE_DEVICES=0
    echo "[GPU] Standard GPU, CUDA_VISIBLE_DEVICES=0"
else
    echo "[GPU] WARNING: No GPU found. Training will use CPU."
fi

train() {   # train <output_dir> <weight_penalty> <dropout> <seed>
    python src/train.py \
        --name "BaseCase_S3" \
        --directory "./data/" \
        --output_directory "$1" \
        --time_horizon $LEAD_HOURS \
        --stations "$STATIONS" \
        --train_years "$TRAIN_YEARS" \
        --val_years "$VAL_YEARS" \
        --test_years "$TEST_YEARS" \
        --batch_size $BATCH_SIZE \
        --epochs $EPOCHS \
        --learning_rate $LEARNING_RATE \
        --weight_penalty "$2" \
        --dropout "$3" \
        --seed "$4" \
        --force
}

# --- Stage 1: one run per setting ---
for L2 in $L2_VALUES; do
    for DROP in $DROPOUT_VALUES; do
        OUT="$RUN_DIR/stage1/l2_${L2}_dropout_${DROP}"
        echo "[STAGE 1] L2 $L2, dropout $DROP, seed $SEARCH_SEED -> $OUT"
        train "$OUT" "$L2" "$DROP" "$SEARCH_SEED"
    done
done

echo "[STAGE 1] Ranking settings by validation loss..."
python grid_summary.py --runs "$RUN_DIR"/stage1/* \
    --out "$RUN_DIR/grid_summary.csv" --best_out "$RUN_DIR/best_config.txt"
read BEST_L2 BEST_DROP BEST_LR < "$RUN_DIR/best_config.txt"
echo "best_setting:    L2 $BEST_L2, dropout $BEST_DROP, learning rate $BEST_LR" >> "$RUN_DIR/run_config.txt"

# --- Stage 2: best setting with every seed ---
SEED_DIRS=""
for SEED in $SEEDS; do
    OUT="$RUN_DIR/stage2/seed_${SEED}"
    echo "[STAGE 2] Best setting (L2 $BEST_L2, dropout $BEST_DROP), seed $SEED -> $OUT"
    train "$OUT" "$BEST_L2" "$BEST_DROP" "$SEED"
    SEED_DIRS="$SEED_DIRS $OUT"
done

# --- Stage 3: summary and reference forecasts ---
echo "[STAGE 3] Summarising seeds and computing reference forecasts..."
python summarize_runs.py --runs $SEED_DIRS --out "$RUN_DIR/seed_summary.csv"
python reference_baselines.py \
    --data_dir "./data" \
    --lead_hours $LEAD_HOURS \
    --stations "$STATIONS" \
    --train_years "$TRAIN_YEARS" \
    --val_years "$VAL_YEARS" \
    --test_years "$TEST_YEARS" \
    --out "$RUN_DIR/reference_baselines.csv"

echo "finished:        $(date '+%Y-%m-%d %H:%M:%S %Z')" >> "$RUN_DIR/run_config.txt"
echo "=========================================================="
echo "    Grid search completed. Outputs in $RUN_DIR"
echo "=========================================================="
