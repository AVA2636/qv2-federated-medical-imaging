#!/usr/bin/env bash
set -euo pipefail

DEST=/home/zmh/preserved_assets/isic2018_task1
LOG=/home/zmh/spu-flexfair/code/logs/isic2018_task1_download.log
mkdir -p "$DEST"
exec > >(tee -a "$LOG") 2>&1

urls=(
  "https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1-2_Training_Input.zip"
  "https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1_Training_GroundTruth.zip"
  "https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1-2_Validation_Input.zip"
  "https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1_Validation_GroundTruth.zip"
  "https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1-2_Test_Input.zip"
  "https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1_Test_GroundTruth.zip"
)

for url in "${urls[@]}"; do
  file="$DEST/${url##*/}"
  echo "START $file"
  curl -L --fail --retry 8 --retry-delay 10 --continue-at - --output "$file" "$url"
  echo "DONE $file $(stat -c %s "$file") bytes"
done
echo "ALL_DOWNLOADS_COMPLETE"
