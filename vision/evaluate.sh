#!/usr/bin/env bash
set -euo pipefail
MODEL_PATH=$1
EVAL_DIR=$2
METRICS_DIR=$3
CONV_MODE=$4
MODEL_NAME=$5
REPO_ROOT=$PWD
mkdir -p "$METRICS_DIR"
CHUNKS=1
for IDX in 0; do
  python -m tinyllava.eval.model_vqa_loader \
    --model-path "$MODEL_PATH" \
    --question-file "$EVAL_DIR/gqa/llava_gqa_testdev_balanced.jsonl" \
    --image-folder "$EVAL_DIR/gqa/images" \
    --answers-file "$EVAL_DIR/gqa/answers/llava_gqa_testdev_balanced/$MODEL_NAME/${CHUNKS}_${IDX}.jsonl" \
    --num-chunks $CHUNKS \
    --chunk-idx $IDX \
    --temperature 0 \
    --conv-mode "$CONV_MODE"
done
output_file="$EVAL_DIR/gqa/answers/llava_gqa_testdev_balanced/$MODEL_NAME/merge.jsonl"
mkdir -p "$EVAL_DIR/gqa/answers/llava_gqa_testdev_balanced/$MODEL_NAME"
> "$output_file"
for IDX in 0; do
  cat "$EVAL_DIR/gqa/answers/llava_gqa_testdev_balanced/$MODEL_NAME/${CHUNKS}_${IDX}.jsonl" >> "$output_file"
done
python scripts/convert_gqa_for_eval.py --src "$output_file" --dst "$EVAL_DIR/gqa/testdev_balanced_predictions.json"
cd "$EVAL_DIR/gqa"
python eval/eval.py --tier testdev_balanced 2>&1 | tee "$METRICS_DIR/gqa.log"
cd "$REPO_ROOT"

python -m tinyllava.eval.model_vqa_science \
  --model-path "$MODEL_PATH" \
  --question-file "$EVAL_DIR/scienceqa/llava_test_CQM-A.json" \
  --image-folder "$EVAL_DIR/scienceqa/images/test" \
  --answers-file "$EVAL_DIR/scienceqa/answers/$MODEL_NAME.jsonl" \
  --single-pred-prompt \
  --temperature 0 \
  --conv-mode "$CONV_MODE"
python tinyllava/eval/eval_science_qa.py \
  --base-dir "$EVAL_DIR/scienceqa" \
  --result-file "$EVAL_DIR/scienceqa/answers/$MODEL_NAME.jsonl" \
  --output-file "$EVAL_DIR/scienceqa/answers/${MODEL_NAME}_output.jsonl" \
  --output-result "$EVAL_DIR/scienceqa/answers/${MODEL_NAME}_result.json" \
  2>&1 | tee "$METRICS_DIR/scienceqa.log"

python -m tinyllava.eval.model_vqa_loader \
  --model-path "$MODEL_PATH" \
  --question-file "$EVAL_DIR/textvqa/llava_textvqa_val_v051_ocr.jsonl" \
  --image-folder "$EVAL_DIR/textvqa/train_images" \
  --answers-file "$EVAL_DIR/textvqa/answers/$MODEL_NAME.jsonl" \
  --temperature 0 \
  --conv-mode "$CONV_MODE"
python -m tinyllava.eval.eval_textvqa \
  --annotation-file "$EVAL_DIR/textvqa/TextVQA_0.5.1_val.json" \
  --result-file "$EVAL_DIR/textvqa/answers/$MODEL_NAME.jsonl" \
  2>&1 | tee "$METRICS_DIR/textvqa.log"

python -m tinyllava.eval.model_vqa_pope \
  --model-path "$MODEL_PATH" \
  --question-file "$EVAL_DIR/pope/llava_pope_test.jsonl" \
  --image-folder "$EVAL_DIR/pope/val2014" \
  --answers-file "$EVAL_DIR/pope/answers/$MODEL_NAME.jsonl" \
  --temperature 0 \
  --conv-mode "$CONV_MODE"
python tinyllava/eval/eval_pope.py \
  --annotation-dir "$EVAL_DIR/pope/coco" \
  --question-file "$EVAL_DIR/pope/llava_pope_test.jsonl" \
  --result-file "$EVAL_DIR/pope/answers/$MODEL_NAME.jsonl" \
  2>&1 | tee "$METRICS_DIR/pope.log"

python -m tinyllava.eval.model_vqa_loader \
  --model-path "$MODEL_PATH" \
  --question-file "$EVAL_DIR/MME/llava_mme.jsonl" \
  --image-folder "$EVAL_DIR/MME/MME_Benchmark_release_version" \
  --answers-file "$EVAL_DIR/MME/answers/$MODEL_NAME.jsonl" \
  --temperature 0 \
  --conv-mode "$CONV_MODE"
cd "$EVAL_DIR/MME"
python convert_answer_to_mme.py --experiment "$MODEL_NAME"
cd eval_tool
python calculation.py --results_dir "answers/$MODEL_NAME" 2>&1 | tee "$METRICS_DIR/mme.log"
cd "$REPO_ROOT"

python -m tinyllava.eval.model_vqa_mmmu \
  --model-path "$MODEL_PATH" \
  --question-file "$EVAL_DIR/MMMU/anns_for_eval.json" \
  --image-folder "$EVAL_DIR/MMMU/all_images" \
  --answers-file "$EVAL_DIR/MMMU/answers/$MODEL_NAME.jsonl" \
  --temperature 0 \
  --conv-mode "$CONV_MODE"
python scripts/convert_answer_to_mmmu.py \
  --answers-file "$EVAL_DIR/MMMU/answers/$MODEL_NAME.jsonl" \
  --answers-output "$EVAL_DIR/MMMU/answers/${MODEL_NAME}_output.json"
cd "$EVAL_DIR/MMMU/eval"
python main_eval_only.py --output_path "$EVAL_DIR/MMMU/answers/${MODEL_NAME}_output.json" \
  2>&1 | tee "$METRICS_DIR/mmmu.log"
