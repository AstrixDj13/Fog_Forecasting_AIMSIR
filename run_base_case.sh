#!/bin/bash
# run_base_case.sh
# FogNet pipeline on OpenShift: ERA5 data preparation, then the paper-faithful FogNet
# for every fog label window in FOG_WINDOWS and lead time in LEADS (one run per seed),
# reference forecasts, bootstrap confidence intervals and summaries.
set -e

# --- Configuration ---
START_YEAR=2011
END_YEAR=2022
TRAIN_YEARS="2011,2012,2013,2014,2015,2016,2017,2019,2021"
VAL_YEARS="2018,2020"
TEST_YEARS="2022"

TARGET_MODE="C"
# Fog label stations: one 32x32 patch centred on each, every year used for every station.
# Cork and Knock only (supervisors' decision, Oct 2026, until a higher-quality station is found)
STATIONS="EICK,EIKN"
# Lead times: inputs at t are labelled with fog at t + lead (0 = diagnosis at the input time).
# Leads off the 6 h ERA5 grid (e.g. 3) take METAR labels at t + lead (03/09/15/21 UTC for 3 h);
# persistence then needs the 0 h exact-time labels, which earlier runs have prepared.
LEADS="${LEADS:-0 6 12 24}"
# Fog label window in hours: 0 = fog reported within +/-30 min of the label time (paper);
# 3 = fog reported at any time within +/-3 h. Each window has its own label folders
# (<lead>HOURS, <lead>HOURS_W3); the input cubes are shared.
FOG_WINDOWS="${FOG_WINDOWS:-0 3}"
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
# One training run per seed, lead time and label window; results as mean +/- std over seeds
# and as the seed ensemble. With two stations each run takes about 1.4 h (24 runs: ~34 h).
SEEDS="${SEEDS:-1 2 3}"
# Training variant (the defaults are the paper's FogNet, the benchmark). Override when
# launching, e.g.  SELECT_BY=val_hss CLASS_WEIGHTS=1 nohup bash run_base_case.sh ...
#   SELECT_BY      val_loss (paper), val_hss (epoch kept / early stopping by validation HSS)
#                  or last (no early stopping: all EPOCHS trained, final epoch kept)
#   CLASS_WEIGHTS  0 (paper) or 1: inverse-frequency weighted cross-entropy
SELECT_BY="${SELECT_BY:-val_loss}"
CLASS_WEIGHTS="${CLASS_WEIGHTS:-0}"
VARIANT_TAG=""
[ "$SELECT_BY" != "val_loss" ] && VARIANT_TAG="${VARIANT_TAG}_${SELECT_BY#val_}"     # _hss or _last
[ "$CLASS_WEIGHTS" = "1" ] && VARIANT_TAG="${VARIANT_TAG}_cw"
#   RUN_TAG        optional suffix for the run folder name, e.g. RUN_TAG=_lead3
VARIANT_TAG="${VARIANT_TAG}${RUN_TAG:-}"
#   BENCHMARK_RUN  optional run folder to compare against at the end (compare_runs.py),
#                  e.g. BENCHMARK_RUN=./base_case_output/Run_20261013_104853
BENCHMARK_RUN="${BENCHMARK_RUN:-}"
VARIANT_ARGS="--select_by $SELECT_BY"
[ "$CLASS_WEIGHTS" = "1" ] && VARIANT_ARGS="$VARIANT_ARGS --class_weights"

export PYTHONPATH="$HOME/persistent_packages:$PYTHONPATH"
# PyTorch brings its own CUDA and cuDNN libraries; no library path is needed. Since the
# October 2026 OpenShift update, /lib64 holds a different cuDNN that breaks convolutions
# (CUDNN_STATUS_NOT_INITIALIZED) when put first, so the path is cleared.
unset LD_LIBRARY_PATH

# --- Run folder: everything this pipeline run produces goes here ---
RUN_ID="Run_$(date +%Y%m%d_%H%M%S)${VARIANT_TAG}"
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
    echo "fog_windows:     $FOG_WINDOWS"
    echo "history_hours:   $HISTORY_HOURS"
    echo "months:          $MONTHS"
    echo "batch_size:      $BATCH_SIZE"
    echo "epochs:          $EPOCHS"
    echo "learning_rate:   $LEARNING_RATE"
    echo "weight_penalty:  $WEIGHT_PENALTY"
    echo "dropout:         $DROPOUT"
    echo "seeds:           $SEEDS"
    echo "select_by:       $SELECT_BY"
    echo "class_weights:   $CLASS_WEIGHTS"
} > "$RUN_DIR/run_config.txt"
git diff > "$RUN_DIR/uncommitted.diff" 2>/dev/null || true

echo "=========================================================="
echo "    FogNet OpenShift Pipeline ($START_YEAR - $END_YEAR)"
echo "    Stations: $STATIONS   Leads: $LEADS h   Fog windows: $FOG_WINDOWS h"
echo "    Seeds: $SEEDS   Epoch selection: $SELECT_BY   Class weights: $CLASS_WEIGHTS"
echo "    Run folder: $RUN_DIR"
echo "=========================================================="

# Label folder suffix of a fog window (matches prepare_base_case_data.py)
label_tag() { if [ "$1" = "0" ]; then echo ""; else echo "_W$1"; fi; }

# 1. Prepare data (cubes once per station-year, labels per lead and window; finished station-years are skipped)
for W in $FOG_WINDOWS; do
    TAG=$(label_tag $W)
    echo "[STEP 1] Fog window $W h: checking data availability..."
    DATA_MISSING=0
    for YEAR in $(seq $START_YEAR $END_YEAR); do
        for ST in ${STATIONS//,/ }; do
            # Label files are written last, so their presence means the station-year is done
            # (station-years without any observation have empty label files and no cubes)
            for LEAD in $LEADS; do
                [ -f "./data/${LEAD}HOURS${TAG}/TARGET/target${YEAR}_${ST}_${LEAD}.csv" ] || DATA_MISSING=1
            done
        done
    done
    if [ $DATA_MISSING -eq 0 ]; then
        echo "[STEP 1] Fog window $W h: all cubes and labels found. Skipping data preparation."
    else
        echo "[STEP 1] Fog window $W h: preparing missing station-years (Mode $TARGET_MODE; existing cubes are reused)..."
        python prepare_base_case_data.py \
            --start_year $START_YEAR --end_year $END_YEAR \
            --stations "$STATIONS" \
            --lead_hours "${LEADS// /,}" \
            --target_mode $TARGET_MODE \
            --fog_window_hours $W \
            --months "$MONTHS" \
            --history_hours "$HISTORY_HOURS"
    fi
done

# 2. Train and evaluate, per label window, lead time and seed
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

for W in $FOG_WINDOWS; do
    TAG=$(label_tag $W)
    for LEAD in $LEADS; do
        LEAD_DIR="$RUN_DIR/lead_${LEAD}h_w${W}"
        SEED_DIRS=""
        for SEED in $SEEDS; do
            echo "[STEP 2] Fog window $W h, lead $LEAD h, seed $SEED -> $LEAD_DIR/seed_${SEED}"
            python src/train.py \
                --name "BaseCase_S3" \
                --directory "./data/" \
                --output_directory "$LEAD_DIR/seed_${SEED}" \
                --time_horizon $LEAD \
                --label_tag "$TAG" \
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
                $VARIANT_ARGS \
                --force
            SEED_DIRS="$SEED_DIRS $LEAD_DIR/seed_${SEED}"
        done

        # 3. Summary over seeds, reference forecasts and bootstrap intervals for this lead time and window
        echo "[STEP 3] Fog window $W h, lead $LEAD h: summarising seeds, reference forecasts, bootstrap intervals..."
        python summarize_runs.py --runs $SEED_DIRS --out "$LEAD_DIR/seed_summary.csv"
        python reference_baselines.py \
            --data_dir "./data" \
            --lead_hours $LEAD \
            --label_tag "$TAG" \
            --stations "$STATIONS" \
            --train_years "$TRAIN_YEARS" \
            --val_years "$VAL_YEARS" \
            --test_years "$TEST_YEARS" \
            --out "$LEAD_DIR/reference_baselines.csv"
        python bootstrap_ci.py --lead_dir "$LEAD_DIR"
    done
done

# 4. Skill against lead time, per label window
echo "[STEP 4] Summarising all lead times and label windows..."
python lead_summary.py --sweep_dir "$RUN_DIR"

# 5. Paired comparison with a benchmark run (same samples, common seeds), if one is given
if [ -n "$BENCHMARK_RUN" ]; then
    if [ -d "$BENCHMARK_RUN" ]; then
        echo "[STEP 5] Comparing with benchmark $BENCHMARK_RUN..."
        python compare_runs.py --benchmark "$BENCHMARK_RUN" --variant "$RUN_DIR"
    else
        echo "[STEP 5] WARNING: benchmark folder $BENCHMARK_RUN not found; comparison skipped"
    fi
fi

echo "finished:        $(date '+%Y-%m-%d %H:%M:%S %Z')" >> "$RUN_DIR/run_config.txt"
echo "=========================================================="
echo "    Pipeline Completed. Outputs in $RUN_DIR"
echo "=========================================================="
