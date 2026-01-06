#!/usr/bin/env bash

set -u  # treat unset vars as errors

# ==== Common paths ====
DATASET_DIR=/home/myid/sb92570/nerf_research/satnerf_dataset
BASE_EXP_DIR=/home/myid/sb92570/nerf_research/nerf_research_v1/03_codecarbon/satnerf

LOGS_DIR=${BASE_EXP_DIR}/logs
CKPTS_DIR=${BASE_EXP_DIR}/ckpts
CACHE_ROOT=${BASE_EXP_DIR}/cache
TERM_DIR=${BASE_EXP_DIR}/terminal

mkdir -p "$LOGS_DIR" "$CKPTS_DIR" "$CACHE_ROOT" "$TERM_DIR"

GT_DIR=${DATASET_DIR}/DFC2019/Track3-Truth

########################################
# 1) Shadow-NeRF (s-nerf) on 4 scenes  #
########################################

SHADOW_SCENES=(JAX_004 JAX_068 JAX_214 JAX_260)

for TILE in "${SHADOW_SCENES[@]}"; do
  EXP_NAME="${TILE}_ds1_s-nerf"

  ROOT_DIR="${DATASET_DIR}/root_dir/crops_rpcs_ba_v2/${TILE}"
  IMG_DIR="${DATASET_DIR}/DFC2019/Track3-RGB-crops/${TILE}"
  CACHE_DIR="${CACHE_ROOT}/crops_rpcs_ba_v2/${TILE}_ds1"
  LOG_FILE="${TERM_DIR}/${EXP_NAME}.out"

  mkdir -p "$(dirname "$CACHE_DIR")" "$CACHE_DIR"

  echo "===================================================="
  echo "Launching Shadow-NeRF (s-nerf) for ${TILE}"
  echo "Log file: ${LOG_FILE}"
  echo

  nohup python3 main.py \
    --model s-nerf \
    --exp_name "${EXP_NAME}" \
    --root_dir "${ROOT_DIR}" \
    --img_dir "${IMG_DIR}" \
    --cache_dir "${CACHE_DIR}" \
    --gt_dir "${GT_DIR}" \
    --logs_dir "${LOGS_DIR}" \
    --ckpts_dir "${CKPTS_DIR}" \
    --gpu_id 0 \
    > "${LOG_FILE}" 2>&1

  EXIT_CODE=$?
  if [ $EXIT_CODE -ne 0 ]; then
    echo "❌ FAILED: s-nerf | ${TILE} (exit code ${EXIT_CODE})"
  else
    echo "✅ DONE:   s-nerf | ${TILE}"
  fi
  echo
done

##############################
# 2) NeRF (nerf) on 2 scenes #
##############################

NERF_SCENES=(JAX_004 JAX_260)

for TILE in "${NERF_SCENES[@]}"; do
  EXP_NAME="${TILE}_ds1_nerf"

  ROOT_DIR="${DATASET_DIR}/root_dir/crops_rpcs_ba_v2/${TILE}"
  IMG_DIR="${DATASET_DIR}/DFC2019/Track3-RGB-crops/${TILE}"
  CACHE_DIR="${CACHE_ROOT}/crops_rpcs_ba_v2/${TILE}_ds1"
  LOG_FILE="${TERM_DIR}/${EXP_NAME}.out"

  mkdir -p "$(dirname "$CACHE_DIR")" "$CACHE_DIR"

  echo "===================================================="
  echo "Launching NeRF (nerf) for ${TILE}"
  echo "Log file: ${LOG_FILE}"
  echo

  nohup python3 main.py \
    --model nerf \
    --exp_name "${EXP_NAME}" \
    --root_dir "${ROOT_DIR}" \
    --img_dir "${IMG_DIR}" \
    --cache_dir "${CACHE_DIR}" \
    --gt_dir "${GT_DIR}" \
    --logs_dir "${LOGS_DIR}" \
    --ckpts_dir "${CKPTS_DIR}" \
    --gpu_id 0 \
    > "${LOG_FILE}" 2>&1

  EXIT_CODE=$?
  if [ $EXIT_CODE -ne 0 ]; then
    echo "❌ FAILED: nerf | ${TILE} (exit code ${EXIT_CODE})"
  else
    echo "✅ DONE:   nerf | ${TILE}"
  fi
  echo
done

echo "All training jobs finished. Check logs in: ${TERM_DIR}"
