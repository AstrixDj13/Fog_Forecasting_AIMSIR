#!/bin/bash
# grid_search.sh
# Hyperparameter search for the FogNet benchmark, following Kamangir et al. (2021),
# Section 2.4.6: settings within the paper's Table 2 ranges are compared by their
# validation loss, and the best setting is then trained with several seeds.
#
#   Stage 0: prepare any missing data (cubes once per station-year, labels per lead)
#   Stage 1: every setting with each seed in SEARCH_SEEDS; ranked by mean best validation
#            loss (paper criterion), with validation HSS reported alongside. The extra
#            "no regularisation" setting lies outside the paper's ranges: it is reported
#            as a diagnostic and cannot be selected.
#   Stage 2: the selected setting with every seed in SEEDS
#   Stage 3: mean +/- std over the seeds, and the reference forecasts
set -e

# --- Configuration (keep in line with run_base_case.sh) ---
TRAIN_YEARS="2011,2012,2013,2014,2015,2016,2017,2019,2021"
VAL_YEARS="2018,2020"
TEST_YEARS="2022"
START_YEAR=2011
END_YEAR=2022
# Cork and Knock only (supervisors' decision, Oct 2026, until a higher-quality station is found)
STATIONS="EICK,EIKN"
LEAD_HOURS=24                      # lead time of the search
PREP_LEADS="0 6 12 24"             # labels prepared for all lead times, for the later sweep
TARGET_MODE="C"
MONTHS="all"
HISTORY_HOURS="6,12"
BATCH_SIZE=32
EPOCHS=50

# Search space: L2:dropout pairs within the paper's Table 2 ranges
# (learning rate 0.0009-0.01, dropout 0.2-0.6, L2 0.00001-0.01), plus "0:0"
# (no regularisation) as a diagnostic outside those ranges.
SETTINGS="0.00001:0.2 0.00001:0.4 0.0001:0.2 0.0001:0.4 0.001:0.2 0.001:0.4 0:0"
LEARNING_RATE=0.0009
SEARCH_SEEDS="1 2"
SEEDS="1 2 3 4 5"

export PYTHONPATH="$HOME/persistent_packages:$PYTHONPATH"
# PyTorch brings its own CUDA and cuDNN libraries; no library path is needed. Since the
# October 2026 OpenShift update, /lib64 holds a different cuDNN that breaks convolutions
# (CUDNN_STATUS_NOT_INITIALIZED) when put first, so the path is cleared.
unset LD_LIBRARY_PATH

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
    echo "stations:        $STATIONS"
    echo "lead_hours:      $LEAD_HOURS"
    echo "batch_size:      $BATCH_SIZE"
    echo "epochs:          $EPOCHS (early stopping patience 5)"
    echo "settings:        $SETTINGS (L2:dropout; 0:0 = diagnostic, not selectable)"
    echo "learning_rate:   $LEARNING_RATE"
    echo "search_seeds:    $SEARCH_SEEDS"
    echo "seeds:           $SEEDS"
} > "$RUN_DIR/run_config.txt"
git diff > "$RUN_DIR/uncommitted.diff" 2>/dev/null || true

echo "=========================================================="
echo "    FogNet hyperparameter search ($STATIONS, lead $LEAD_HOURS h)"
echo "    Run folder: $RUN_DIR"
echo "=========================================================="

# --- Stage 0: prepare missing data ---
DATA_MISSING=0
for YEAR in $(seq $START_YEAR $END_YEAR); do
    for ST in ${STATIONS//,/ }; do
        for L in $PREP_LEADS; do
            [ -f "./data/${L}HOURS/TARGET/target${YEAR}_${ST}_${L}.csv" ] || DATA_MISSING=1
        done
    done
done
if [ $DATA_MISSING -eq 0 ]; then
    echo "[STAGE 0] All cubes and labels found."
else
    echo "[STAGE 0] Preparing missing station-years..."
    python prepare_base_case_data.py \
        --start_year $START_YEAR --end_year $END_YEAR \
        --stations "$STATIONS" \
        --lead_hours "${PREP_LEADS// /,}" \
        --target_mode $TARGET_MODE \
        --months "$MONTHS" \
        --history_hours "$HISTORY_HOURS"
fi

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

# --- Stage 1: every setting with every search seed ---
for SETTING in $SETTINGS; do
    L2=${SETTING%%:*}; DROP=${SETTING##*:}
    for SEED in $SEARCH_SEEDS; do
        OUT="$RUN_DIR/stage1/l2_${L2}_dropout_${DROP}_seed_${SEED}"
        echo "[STAGE 1] L2 $L2, dropout $DROP, seed $SEED -> $OUT"
        train "$OUT" "$L2" "$DROP" "$SEED"
    done
done

echo "[STAGE 1] Ranking settings by mean validation loss..."
python grid_summary.py --runs "$RUN_DIR"/stage1/* \
    --out "$RUN_DIR/grid_summary.csv" --best_out "$RUN_DIR/best_config.txt"
read BEST_L2 BEST_DROP BEST_LR < "$RUN_DIR/best_config.txt"
echo "best_setting:    L2 $BEST_L2, dropout $BEST_DROP, learning rate $BEST_LR" >> "$RUN_DIR/run_config.txt"

# --- Stage 2: selected setting with every seed ---
SEED_DIRS=""
for SEED in $SEEDS; do
    OUT="$RUN_DIR/stage2/seed_${SEED}"
    echo "[STAGE 2] Selected setting (L2 $BEST_L2, dropout $BEST_DROP), seed $SEED -> $OUT"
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
echo "    Selected setting: L2 $BEST_L2, dropout $BEST_DROP, learning rate $BEST_LR"
echo "=========================================================="
