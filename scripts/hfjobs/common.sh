# Shared helpers for jobs. The bucket is mounted at /bucket:
#   /bucket/code    snapshot of this repo (pushed by run.sh)
#   /bucket/work    pipeline data (mono.jsonl, synthetic*.jsonl, sft/, eval sets)
#   /bucket/outputs adapters, eval reports, logs
set -euo pipefail
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export PIP_BREAK_SYSTEM_PACKAGES=1   # PEP 668 images (pytorch/pytorch); container is throwaway
export PIP_ROOT_USER_ACTION=ignore
# Some images (vllm/vllm-openai) only ship `python3`.
if ! command -v python >/dev/null 2>&1; then python() { python3 "$@"; }; fi
BUCKET=${BUCKET:-/bucket}
JOBTAG=${JOBTAG:-job}

install_code() {
  # The mount is read-only for pip's purposes; build from a writable copy.
  rm -rf /tmp/code && cp -r "$BUCKET/code" /tmp/code
  cd /tmp/code
}

# merge base config with an overrides file -> stdout path
merged_config() {  # $1 base yaml, $2 overrides yaml, $3 output path
  python - "$1" "$2" "$3" <<'PY'
import sys, yaml
def merge(a, b):
    for k, v in b.items():
        a[k] = merge(a.get(k, {}), v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return a
base, over, out = sys.argv[1:]
cfg = merge(yaml.safe_load(open(base)), yaml.safe_load(open(over)) or {})
yaml.safe_dump(cfg, open(out, "w"), sort_keys=False, allow_unicode=True)
PY
}

# periodically copy $1 (dir or files glob) into $2 so progress survives a failed job
start_sync_loop() {  # $1 src dir, $2 dest dir, $3 interval seconds
  ( while sleep "${3:-300}"; do mkdir -p "$2"; cp -r "$1"/. "$2"/ 2>/dev/null || true; done ) &
  SYNC_PID=$!
}
