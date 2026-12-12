#!/usr/bin/env bash
set -euo pipefail
mode="${1:-install}"
case "$mode" in fetch|check|install) ;; *) echo "usage: bash prepare-env.sh [fetch|check|install]" >&2; exit 2;; esac
base=/workspace/moe
mkdir -p "$base/wheels" "$base/setup"
cd "$base/wheels"
exec 9>"$base/setup/.env.lock"
flock -n 9 || { echo "Another environment setup is active" >&2; exit 1; }
v=vllm-0.34.0-cp38-abi3-manylinux_2_28_x86_64.whl
t=torch-2.14.0+cu130-cp312-cp312-manylinux_2_28_x86_64.whl
download() {
  local file="$1" sha="$2" url
  shift 2
  if [[ -f "$file" ]]; then
    echo "$sha  $file" | sha256sum -c
    return
  fi
  for url in "$@"; do
    if curl -fsSL -C - --connect-timeout 10 --speed-time 45 --speed-limit 16384 \
      --retry 3 --retry-delay 2 -w 'transferred=%{size_download} seconds=%{time_total}\n' \
      -o "$file.part" "$url"; then
      if echo "$sha  $file.part" | sha256sum -c; then mv "$file.part" "$file"; return; fi
      mv "$file.part" "$file.invalid.$(date +%s)"
    fi
  done
  return 1
}
vp="packages/0b/2c/55f3b76ceadbfc6d515f16b1c17e2e69136c8e54d47be2a94b9f7326f9bb/$v"
tp="cu130/${t/+/%2B}"
download "$v" 79ca4b3cd74aec08c4bf476bdf0cb15735b605ae5368526a2faae1e30f044ca2 \
  "https://repo.huaweicloud.com/repository/pypi/$vp" "https://files.pythonhosted.org/$vp"
download "$t" 9c5693d3ca91743202034094ad3b3df20b5eb1373d5e0bc8a5d976be12c35302 \
  "https://mirror.sjtu.edu.cn/pytorch-wheels/$tp" "https://mirrors.nju.edu.cn/pytorch/whl/$tp" \
  "https://download-r2.pytorch.org/whl/$tp"
[[ "$mode" == fetch ]] && exit 0
py="$base/venv/bin/python"
if [[ ! -x "$py" ]]; then uv venv --python /venv/main/bin/python "$base/venv"; fi
export UV_CACHE_DIR="$base/.uv-cache" UV_LINK_MODE=hardlink
flags=(--python "$py" --torch-backend cu130)
if [[ "$mode" == check ]]; then flags+=(--dry-run); fi
if ! uv pip install "${flags[@]}" --default-index https://repo.huaweicloud.com/repository/pypi/simple \
  "./$t" "./$v"; then
  uv pip install "${flags[@]}" --default-index https://pypi.org/simple "./$t" "./$v"
fi
[[ "$mode" == check ]] && exit 0
uv pip check --python "$py"
uv pip freeze --python "$py" > "$base/setup/installed.txt"
"$py" - <<'PY'
import torch, triton, vllm
print("torch", torch.__version__, "CUDA", torch.version.cuda, "triton", triton.__version__, "vllm", vllm.__version__)
assert torch.cuda.device_count() == 8, torch.cuda.device_count()
for i in range(8):
    assert (torch.ones(1, device=f"cuda:{i}") + 1).item() == 2
print("PASS: eight visible GPUs executed a PyTorch operation")
PY
