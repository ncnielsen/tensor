#!/bin/bash
# The GPU test on Linux with an NVIDIA card (CUDA backend), for rented machines (RunPod, Lambda and
# the like; roadmap 3z-a) and any other Linux machine with the NVIDIA driver: build the GPU crate and
# run its tests, every result compared with the processor's, plus the speed measurements GP2 and GP4.
#
#   git clone https://github.com/ncnielsen/tensor.git && cd tensor && gpu/test_on_cuda.sh
#
# Arguments, if any, go to `cargo test` as a filter (e.g. `gpu/test_on_cuda.sh gp4`).
# NR_NVRTC_FROM_PYPI=1 fetches NVRTC from PyPI even if one is installed (to test that path).
#
# Needs the NVIDIA driver (nvidia-smi works). Installs what is missing: build tools and Rust (rustup),
# and, if no NVRTC library is found, NVIDIA's run-time compiler (the PyPI wheel nvidia-cuda-nvrtc-cu12 12.4, checksum checked) into gpu/.nvrtc (no CUDA
# toolkit needed). Works as root in a container (no sudo) or as a user with sudo. Everything goes to
# gpu/cuda_test_<time>.log; send that file back.
set -uo pipefail
cd "$(dirname "$0")/.."
log="gpu/cuda_test_$(date +%Y%m%d_%H%M).log"
exec > >(tee "$log") 2>&1
step() { echo; echo "== $*"; }
SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"

step "System"
grep PRETTY_NAME /etc/os-release
uname -r
nproc
free -g | head -2
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv || { echo "nvidia-smi failed: no NVIDIA driver"; exit 1; }

step "NVRTC (CUDA run-time compiler)"
find_nvrtc() { ldconfig -p | grep -o "/[^ ]*libnvrtc\.so[.0-9]*" | head -1; }
nv=""
[ "${NR_NVRTC_FROM_PYPI:-0}" = 1 ] || nv=$(find_nvrtc)
if [ -z "$nv" ] && [ "${NR_NVRTC_FROM_PYPI:-0}" != 1 ]; then
    nv=$(find /usr/local/cuda* /usr/lib /opt -name "libnvrtc.so*" 2>/dev/null | grep -v stub | head -1)
fi
if [ -z "$nv" ]; then
    echo "No NVRTC found: fetching NVIDIA's nvidia-cuda-nvrtc-cu12 from PyPI into gpu/.nvrtc"
    # the wheel from PyPI's JSON interface, its SHA-256 checked, unpacked with Python's zipfile (no pip needed)
    python3 -I - <<'PY'
import hashlib, json, os, urllib.request, zipfile
info = json.load(urllib.request.urlopen("https://pypi.org/pypi/nvidia-cuda-nvrtc-cu12/12.4.127/json"))
f = next(u for u in info["urls"] if "manylinux" in u["filename"] and "x86_64" in u["filename"])
data = urllib.request.urlopen(f["url"]).read()
assert hashlib.sha256(data).hexdigest() == f["digests"]["sha256"], "checksum mismatch"
os.makedirs("gpu/.nvrtc", exist_ok=True)
path = os.path.join("gpu/.nvrtc", f["filename"])
open(path, "wb").write(data)
zipfile.ZipFile(path).extractall("gpu/.nvrtc")
print("fetched", f["filename"], "sha256 ok")
PY
    nv=$(find gpu/.nvrtc -name "libnvrtc.so*" | head -1)
fi
[ -n "$nv" ] || { echo "NVRTC still not found"; exit 1; }
echo "NVRTC: $nv"
export LD_LIBRARY_PATH="$(cd "$(dirname "$nv")" && pwd):${LD_LIBRARY_PATH:-}"
# cudarc loads libnvrtc.so; make sure the unversioned name exists next to the versioned one
d=$(dirname "$nv"); [ -e "$d/libnvrtc.so" ] || ln -s "$(basename "$nv")" "$d/libnvrtc.so" 2>/dev/null || true

step "Rust and build tools"
command -v cc >/dev/null && command -v curl >/dev/null || { $SUDO apt-get update && $SUDO apt-get install -y build-essential curl git; }
if ! command -v cargo >/dev/null; then
    [ -f "$HOME/.cargo/env" ] || curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
    . "$HOME/.cargo/env"
fi
cargo --version

step "Build and test with the CUDA backend (a missing GPU is an error, not a skip)"
start=$(date +%s)
NR_REQUIRE_GPU=1 cargo test --release -p numerical-relativity-gpu -- --nocapture --test-threads=1 "$@"
status=$?
echo "cargo test exit status $status after $(( $(date +%s) - start )) s"

step "Summary"
nvidia-smi --query-gpu=name --format=csv,noheader
grep -E "^GP|^test result|panicked" "$log" | grep -v "^== " | head -80
echo
echo "Log: $log (please send this file)"
exit $status
