#!/usr/bin/env bash
# Run as a normal user in a fresh checkout on an ARM64 GB10.
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=12.1 FLASHINFER_CUDA_ARCH_LIST=12.1a
export MAX_JOBS="${MAX_JOBS:-2}"
test "$(uname -m)" = aarch64 && test -x "$CUDA_HOME/bin/nvcc" || {
    echo "Expected ARM64 and a CUDA 13.0 toolkit" >&2
    exit 1
}
for cmd in uv git curl sha256sum python3.12; do command -v "$cmd" >/dev/null; done
mkdir -p work/wheels
checkout() {
    local name="$1" url="$2" revision="$3"
    if [[ ! -d "$name/.git" ]]; then
        git clone --no-checkout --filter=blob:none "$url" "$name"
        git -C "$name" checkout --detach "$revision"
    fi
    [[ "$(git -C "$name" rev-parse HEAD)" == "$revision" ]]
}
checkout work/recipe https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark.git 354e904aefd3199fabe2256cf8b43ddded04148d
checkout work/engine https://github.com/mistral/Mistral5-NemoChonk-Preview.git 16916ca8d880553d3fa46e40715654c1b6d2f2c3
sha256sum -c upstream.sha256
patchfile="$PWD/work/recipe/patches/nemochonk-sm121.diff"
if git -C work/engine apply --check "$patchfile" 2>/dev/null; then
    git -C work/engine apply "$patchfile"
else
    git -C work/engine apply --reverse --check "$patchfile"
fi
if [[ ! -e .venv ]]; then uv venv --python python3.12 .venv; fi
source .venv/bin/activate
wheel() {
    local path="work/wheels/$1" hash="$2" url="$3"
    if [[ ! -f "$path" ]]; then
        curl -fL --retry 4 -C - -o "$path.part" "$url"
        echo "$hash  $path.part" | sha256sum -c -
        mv "$path.part" "$path"
    fi
    echo "$hash  $path" | sha256sum -c -
}
torch_wheel='torch-2.14.0+cu132-cp312-cp312-manylinux_2_28_aarch64.whl'
vllm_wheel='vllm-0.35.0rc1.dev1031+g5443de9e9-cp311-abi3-manylinux_2_28_aarch64.whl'
wheel "$torch_wheel" ace5d911d05b47e8c673ade02ff1736c70c66c3fa97cf85fe3d70d28c302799c 'https://download-r2.pytorch.org/whl/cu132/torch-2.14.0%2Bcu132-cp312-cp312-manylinux_2_28_aarch64.whl'
wheel "$vllm_wheel" 580cdc7b90b56f04fa707fa7a9bd03b9415faa99655034de06d788d24af5f65a 'https://wheels.vllm.ai/5443de9e975463966b139b7d0432f074b3f0cfc2/vllm-0.35.0rc1.dev1031%2Bg5443de9e9-cp311-abi3-manylinux_2_28_aarch64.whl'
uv pip install --python .venv/bin/python --only-binary :all: \
    "work/wheels/$torch_wheel" "work/wheels/$vllm_wheel" \
    -r work/engine/requirements/cuda.txt -c constraints.txt 'mistral-common[image]==2.0.0rc1' packaging
python - <<'PY'
from pathlib import Path
import shutil, sysconfig
site = Path(sysconfig.get_path("purelib"))
if not site.resolve().is_relative_to(Path(".venv").resolve()):
    raise SystemExit("Unexpected virtual environment")
shutil.copytree("work/engine/vllm", site/"vllm", dirs_exist_ok=True)
module = site/"vllm/models/mistral/mistral_large5/nvidia/nvfp4_routed_experts.py"
tuning = Path("work/recipe/tuning").resolve()
s = module.read_text().replace('Path("/tuning/', 'Path(' + repr(str(tuning)) + ' + "/')
compile(s, str(module), "exec")
module.write_text(s)
PY
if [[ ! -f .venv/.sm121-patched ]]; then
    python work/recipe/scripts/patch-flashinfer.py
    touch .venv/.sm121-patched
fi
python - <<'PY'
from flashinfer.jit.fused_moe import gen_cutlass_fused_moe_sm120_module
gen_cutlass_fused_moe_sm120_module().build(verbose=False)
PY
