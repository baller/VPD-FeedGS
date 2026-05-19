#!/bin/sh
set -eu

CONFIG_PATH="${CONFIG_PATH:-config/vpd_feedgs.yaml}"
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT_DIR=$(CDPATH= cd -- "${SCRIPT_DIR}/.." && pwd)
cd "${ROOT_DIR}"

export CONFIG_PATH

eval "$(python - <<'PY'
import os
from pathlib import Path
import shlex
import yaml

root = Path.cwd()
cfg_path = root / os.environ["CONFIG_PATH"]
with cfg_path.open("r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
staged = cfg["staged_training"]
print(f"GPU_ID={shlex.quote(str(staged.get('gpu_id', 1)))}")
print(f"CONDA_ENV={shlex.quote(str(staged.get('conda_env', 'gps_plus_env')))}")
print(f"RUN_TAG={shlex.quote(str(staged.get('run_tag', 'phase2_100k_gpu1')))}")
print(f"TOTAL_STEPS={shlex.quote(str(staged.get('total_steps', 100000)))}")
PY
)"

LOG_DIR="${ROOT_DIR}/experiments/${RUN_TAG}_logs"
mkdir -p "${LOG_DIR}"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export RUN_TAG
export CONDA_ENV
export TOTAL_STEPS

run_stage() {
  name=$1
  steps=$2
  shift 2

  exp_name="${RUN_TAG}_${name}_${steps}"
  log_file="${LOG_DIR}/${exp_name}.log"

  echo "[$(date '+%F %T')] START ${exp_name} on CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
  conda run -n "${CONDA_ENV}" python src/train.py \
    --config "${CONFIG_PATH}" \
    --num_steps "${steps}" \
    --exp_name "${exp_name}" \
    "$@" > "${log_file}" 2>&1
  echo "[$(date '+%F %T')] DONE  ${exp_name}; log=${log_file}"
}

python - <<'PY' > "${LOG_DIR}/stage_manifest.txt"
import os
from pathlib import Path
import yaml

root = Path.cwd()
yaml_path = root / os.environ["CONFIG_PATH"]
with yaml_path.open("r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
staged = cfg["staged_training"]
total = sum(int(stage["steps"]) for stage in staged["stages"])
expected = int(staged.get("total_steps", total))
if total != expected:
    raise SystemExit(f"staged step sum {total} does not match staged_training.total_steps {expected}")
for stage in staged["stages"]:
    flags = []
    method = stage.get("method", {})
    if method.get("use_sapd"):
        flags.append("--use_sapd")
    if method.get("use_bgl"):
        flags.append("--use_bgl")
    if method.get("use_wgs"):
        flags.append("--use_wgs")
    if stage.get("wgs_version"):
        flags.extend(["--wgs_version", str(stage["wgs_version"])])
    flags = " ".join(flags)
    print(f"{stage['name']}|{stage['steps']}|{flags}")
PY

while IFS='|' read -r stage_name stage_steps stage_flags; do
  [ -n "${stage_name}" ] || continue
  set -- ${stage_flags}
  run_stage "${stage_name}" "${stage_steps}" "$@"
done < "${LOG_DIR}/stage_manifest.txt"

echo "[$(date '+%F %T')] ALL STAGES COMPLETE: total_steps=${TOTAL_STEPS} run_tag=${RUN_TAG}"
