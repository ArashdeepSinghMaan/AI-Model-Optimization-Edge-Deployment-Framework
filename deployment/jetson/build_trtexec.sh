#!/usr/bin/env bash
# Build + profile TensorRT engines with trtexec on Jetson Orin (run on the device).
# Usage: deployment/jetson/build_trtexec.sh artifacts/seg_unet/model.onnx seg 64
set -euo pipefail
ONNX=${1:?onnx path}; NAME=${2:?name}; S=${3:-64}
TRTEXEC=${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}
SHAPES="--minShapes=input:1x3x${S}x${S} --optShapes=input:1x3x${S}x${S} --maxShapes=input:8x3x${S}x${S}"
mkdir -p engines logs
for P in fp32 fp16; do
  FLAG=""; [ "$P" = fp16 ] && FLAG="--fp16"
  $TRTEXEC --onnx="$ONNX" $SHAPES $FLAG --saveEngine=engines/${NAME}_${P}.engine \
    --useCudaGraph --useSpinWait --separateProfileRun --dumpLayerInfo --profilingVerbosity=detailed \
    --exportLayerInfo=logs/${NAME}_${P}_layers.json --exportProfile=logs/${NAME}_${P}_profile.json \
    | tee logs/${NAME}_${P}_trtexec.log
done
# INT8 needs calibration data: use the Python builder (entropy calibrator, train-split images)
#   python -m conversion.tensorrt.build_engine --onnx $ONNX --precision int8 --calib calib.npy --out engines/${NAME}_int8.engine
# or a QDQ ONNX produced by EXP-010/014 (explicit quantization, no calibrator needed):
#   $TRTEXEC --onnx=artifacts/<task>/model_int8_minmax.onnx --int8 --fp16 $SHAPES --saveEngine=engines/${NAME}_qdq_int8.engine
