#!/usr/bin/env bash

set -u   # error on undefined vars, but continue on failures

# === Paths ===
PRETRAIN_DIR=/home/myid/sb92570/nerf_research/satnerf_pretrained
DATASET_DIR=/home/myid/sb92570/nerf_research/satnerf_dataset
OUT_ROOT=/home/myid/sb92570/nerf_research/nerf_research_v1/01_original/satnerf/out_dsm_path
LOG_DIR=/home/myid/sb92570/nerf_research/nerf_research_v1/01_original/satnerf/terminal

mkdir -p "$OUT_ROOT" "$LOG_DIR"

# === 1. ALL MODELS ===
MODELS=(
  "NeRF"
  "S-NeRF"
  "S-NeRF+SC"
  "Sat-NeRF"
  "Sat-NeRF+DS"
  "Sat-NeRF+DS+SC"
  "Sat-NeRF+SC"
  "Sat-NeRF+SC(noBA)"
)

# === 2. ALL TILES ===
TILES=(
  "JAX_004"
  "JAX_068"
  "JAX_214"
  "JAX_260"
)

# === LOOP over model variants & tiles ===
for MODEL in "${MODELS[@]}"; do
  for TILE in "${TILES[@]}"; do

    echo "========================================================="
    echo "Running MODEL: $MODEL   | TILE: $TILE"
    echo

    # logs_dir / checkpoint root for this tile
    # Matches your working command:
    #   arg2 = /home/.../satnerf_pretrained/JAX_068
    LOGS_DIR="$PRETRAIN_DIR/$TILE"

    # Set number of views per tile
    case "$TILE" in
      "JAX_004") N_VIEWS=52 ;;
      "JAX_068") N_VIEWS=28 ;;
      "JAX_214") N_VIEWS=32 ;;
      "JAX_260") N_VIEWS=28 ;;
      *)         N_VIEWS=28 ;;  # fallback
    esac

    RPC_BA_DIR="$DATASET_DIR/root_dir/crops_rpcs_ba_v2/$TILE"
    RGB_DIR="$DATASET_DIR/DFC2019/Track3-RGB-crops/$TILE"
    GT_DIR="$DATASET_DIR/DFC2019/Track3-Truth"

    OUT_DIR="$OUT_ROOT/$MODEL/$TILE"
    LOG_FILE="$LOG_DIR/${MODEL//\//_}_${TILE}.out"

    mkdir -p "$OUT_DIR"

    echo "Checkpoint / logs_dir: $LOGS_DIR"
    echo "RPC + BA Folder:       $RPC_BA_DIR"
    echo "RGB Crops:             $RGB_DIR"
    echo "Ground Truth DSM:      $GT_DIR"
    echo "Output Folder:         $OUT_DIR"
    echo "Log File:              $LOG_FILE"
    echo "Number of views:       $N_VIEWS"
    echo

    # === RUN COMMAND ===
    # This mirrors the working single command:
    #   python3 create_satnerf_dsm.py MODEL LOGS_DIR OUT_DIR N_VIEWS LOGS_DIR RPC_BA_DIR RGB_DIR GT_DIR
    nohup python3 create_satnerf_dsm.py \
      "$MODEL" \
      "$LOGS_DIR" \
      "$OUT_DIR" \
      "$N_VIEWS" \
      "$LOGS_DIR" \
      "$RPC_BA_DIR" \
      "$RGB_DIR" \
      "$GT_DIR" \
      > "$LOG_FILE" 2>&1

    EXIT_CODE=$?
    if [ $EXIT_CODE -ne 0 ]; then
      echo "❌ FAILED: $MODEL | $TILE (exit code $EXIT_CODE)"
    else
      echo "✅ DONE:   $MODEL | $TILE"
    fi

    echo
  done
done

echo "================ ALL JOBS FINISHED ================"
