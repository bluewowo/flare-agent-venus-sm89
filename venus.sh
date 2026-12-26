#!/usr/bin/env bash
# Agent-Venus on two 48 GiB SM89 cards. The work directory belongs to one user.
set -euo pipefail
umask 077
ROOT=$(cd "$(dirname "$0")" && pwd)
W=$(realpath -m "${VENUS_WORK:-$ROOT/.work}")
export SRC=$(realpath -m "${VENUS_SOURCE:-$W/source}")
[[ "$W" != / && "$W" != "$ROOT" && "$SRC" != "$W/ckpt" ]]
mkdir -p "$W"/{ckpt,work,hub,tmp,config,cores,kernel-cache,tune}
cd "$W"
unset PYTHONOPTIMIZE
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda} CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1} CUDA_DEVICE_MAX_CONNECTIONS=32 NCCL_P2P_LEVEL=SYS
export B12X_PCIE_DMA_HIER4X2=0 B12X_PCIE_DMA_FP8=0 B12X_ONESHOT_HIER4X2_QUANT=0
export B12X_SELECTED_FORWARD_FP8=0 B12X_GDN_DECODE_PDL=0
export TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS=ATEN TORCHINDUCTOR_MAX_AUTOTUNE_CONV_BACKENDS=ATEN
export Q="$W/src/recipes/hyperflare_recipes/recipes/qwen38" HF_HUB_CACHE="$W/hub"
export TMPDIR="$W/tmp" CUDA_CACHE_PATH="$W/tmp/cuda" TRITON_CACHE_DIR="$W/tmp/triton" TORCHINDUCTOR_CACHE_DIR="$W/tmp/inductor"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=12
export PATH="$W/target/release:$W/venv/bin:$CUDA_HOME/bin:$PATH"
export LIBRARY_PATH="$CUDA_HOME/lib64:${LIBRARY_PATH:-}" LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$W/src/recipes:$W/src/inference:$W/src/flashinfer:$W/src/flashinfer/flashinfer/experimental/b12x/_compat"
export PORT=${PORT:-8076} NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export CARGO_NET_GIT_FETCH_WITH_CLI=true
REV=9a2d2b8b7ced6bb795341d32ec644393eb913ff1
cfg="$W/config/ignition.toml"
build() {
    bash "$ROOT/prepare.sh" "$W/src"
    git -C src/flashinfer submodule update --init --recursive
    [[ -x venv/bin/python ]] || uv venv --python 3.12 "$W/venv"
    export BUILD_NIXL_EP=0 BUILD_NCCL_EP=0
    # Keep the upstream uv.sources main branches out of the patched local build.
    uv pip install --python "$W/venv/bin/python" --no-sources -c "$ROOT/constraints.txt" \
        --find-links https://download.pytorch.org/whl/cu132/torch/ \
        --find-links https://download.pytorch.org/whl/cu132/torchvision/ \
        "$W/src/inference/heliopause" -e "$W/src/inference[prepare]" -e "$W/src/flashinfer[b12x]" -e "$W/src/recipes"
    cargo build --locked --release --manifest-path "$W/src/runtime/flare-cli/Cargo.toml" --target-dir "$W/target" --bin flare
    python -c 'import b12x, ignition, hyperflare_recipes, flare_heliopause; print(b12x.__file__, ignition.__file__, hyperflare_recipes.__file__)'
    "$W/target/release/flare" run --help >/dev/null
}
download() {
    "$W/venv/bin/hf" download inclusionAI/Agent-Venus-125BA6B --revision "$REV" --local-dir "$SRC"
}
convert() (
    export CUDA_VISIBLE_DEVICES=-1
    [[ -x venv/bin/python && ! -e tune/raw.path ]]
    g++ -O3 -std=c++17 -fPIC -shared -fopenmp "$ROOT/src/mx.cpp" -o mx.so
    python "$ROOT/src/prepare.py"
    python "$ROOT/src/template.py"
    python -u "$ROOT/src/convert.py"
)
devices() {
    ulimit -Sn 65536
    python - <<'PY'
import torch
assert torch.cuda.device_count()==2, 'Select exactly two visible GPUs'
for i in (0,1):
    card=torch.cuda.get_device_properties(i)
    assert (card.major,card.minor)==(8,9) and card.total_memory>47*2**30, card
    assert torch.cuda.can_device_access_peer(i,1-i), 'P2P unavailable'
    print(i,card.name,torch.cuda.mem_get_info(i))
PY
}
export_core() {
    [[ -s ckpt/model.safetensors.index.json && ! -e tune/raw.path && ! -e cores/models/ckpt ]]
    devices
    python - <<'PY'
from pathlib import Path
import json
with open('config/ignition.toml','w') as f:
    print('[paths]',file=f)
    for k,v in [('hub_cache','hub'),('core_cache','cores'),('kernel_cache','kernel-cache')]:
        print(k,'=',json.dumps(str(Path(v).resolve())),file=f)
    print('[prefix_cache]\nmemory = "64G"', file=f)
PY
    HF_HUB_OFFLINE=1 python -u -m hyperflare_recipes.cli export "$W/ckpt" --config "$cfg" \
        --repo-id local/agent-venus-sm89-mxfp4 --gpus 0,1 --max-concurrency 8 --image-concurrency 1 \
        --prefill-chunk-size 4096 --autotune-effort off --mtp-draft-tokens 2 --compile-workers 4 --verbose
    local cores=("$W"/cores/models/ckpt/ad102-tp2-*/model.safetensors)
    [[ ${#cores[@]} == 1 && -s "${cores[0]}" ]]
    printf '%s\n' "${cores[0]}" >tune/raw.path
    python "$ROOT/tools/identity.py" tune/raw.path
}
verify() {
    python "$ROOT/tools/identity.py" tune/all68.path
    python "$ROOT/tools/verify.py" tune/all68.path
    python "$ROOT/tools/bits.py" tune/raw.path all68
    sha256sum "$W/target/release/flare" "$(cat tune/all68.path)" >tune/verified.sha256.tmp
    mv tune/verified.sha256.tmp tune/verified.sha256
    cp tune/all68.path tune/qualified.path
}
optimize() {
    [[ -s tune/raw.path && ! -e tune/all68.path ]]
    devices
    python "$ROOT/tools/identity.py" tune/raw.path
    python "$ROOT/tools/gate.py" tune/raw.path
    python "$ROOT/tools/widegate.py" tune/raw.path
    cmp tune/gate16w4m24.cubin tune/gate16w4m18.cubin
    cmp tune/gate16w4m24.cubin tune/gate16w4m16.cubin
    cmp tune/gate16w4m24.cubin tune/gate16w4m8.cubin
    python "$ROOT/tools/pack.py" tune/raw.path all68
    verify
}
serve() {
    local path=tune/qualified.path pub
    if [[ $1 == raw ]]; then path=tune/raw.path
    else cmp tune/qualified.path tune/all68.path; sha256sum --check tune/verified.sha256; fi
    devices
    pub=$(python "$ROOT/tools/identity.py" "$path")
    [[ "$pub" =~ ^[a-f0-9]{64}$ ]]
    exec "$W/target/release/flare" run "$(cat "$path")" --config "$cfg" \
        --publisher-keys "$W/config/development-publisher.json" --trust-store "$W/config/trust.toml" \
        --dangerously-accept-publisher local-development --dangerously-approve-key "$pub" \
        --gpus 0,1 --bypass-performance-check --embedding-table-storage ram --kv-cache-limit memory \
        --prefix-cache-memory 64G --host 127.0.0.1 --port "$PORT" --scheduler-policy throughput --no-mtp-adaptive-verification
}
case "${1:-help}" in
    prepare) bash "$ROOT/prepare.sh" "$W/src" ;;
    build|download|convert|optimize|devices) exec 9>build.lock; flock -n 9; "$1" ;;
    export) exec 9>build.lock; flock -n 9; export_core ;;
    verify) exec 9>build.lock; flock -n 9; devices; verify ;;
    all) exec 9>build.lock; flock -n 9; build; download; convert; export_core; optimize ;;
    serve|raw) exec 9>build.lock; flock -n 9; serve "$1" ;;
    test|bench|warm)
        cd "$ROOT/tests"
        case "$1" in
            warm) python prime-prefix.py ;;
            test) python smoke.py; python prime-prefix.py; python mix.py; python quality.py; python reuse.py ;;
            bench) python bench-fixed.py ;;
        esac ;;
    *) echo 'usage: ./venus.sh {all|prepare|build|devices|download|convert|export|optimize|verify|serve|raw|warm|test|bench}'; exit 2 ;;
esac
