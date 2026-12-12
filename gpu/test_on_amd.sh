#!/bin/bash
# The AMD GPU test (roadmap 3x-c): build the GPU crate with the HIP backend and run its tests, every
# result compared with the processor's. For Ubuntu 26.04 with a ROCm-supported Radeon or Instinct card,
# and for rented Instinct machines with ROCm in /opt/rocm (roadmap 3z-b; as root in a container too).
#
#   git clone https://github.com/ncnielsen/tensor.git && cd tensor && gpu/test_on_amd.sh
#
# It installs what is missing (ROCm from the Ubuntu archive, build tools, Rust via rustup), asks for
# the sudo password once, and writes everything to gpu/amd_test_<time>.log; send that file back.
# Run it again after a fix: installed parts are skipped. Nothing outside this folder, the package
# system and ~/.cargo is touched.
#
# Booting from a USB SSD installed on another computer: if the AMD machine does not offer the SSD in
# its boot menu (F11 on MSI boards), boot it once on the installing computer and run
#   sudo grub-install --target=x86_64-efi --efi-directory=/boot/efi --removable
# which writes the standard fallback boot file EFI/BOOT/BOOTX64.EFI that any computer finds.
set -uo pipefail
cd "$(dirname "$0")/.."
log="gpu/amd_test_$(date +%Y%m%d_%H%M).log"
exec > >(tee "$log") 2>&1
step() { echo; echo "== $*"; }

step "System"
grep PRETTY_NAME /etc/os-release
uname -r
lspci | grep -i -E "vga|display|3d" || echo "lspci: no display controller listed"

SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"

step "ROCm (HIP runtime and hipRTC)"
# rented Instinct machines usually come with ROCm in /opt/rocm, outside the linker's cache
for r in /opt/rocm/lib /opt/rocm/lib64; do [ -d "$r" ] && export LD_LIBRARY_PATH="$r:${LD_LIBRARY_PATH:-}" && export PATH="/opt/rocm/bin:$PATH"; done
have() { ldconfig -p | grep -q "$1" || ls /opt/rocm/lib*/"$1"* >/dev/null 2>&1; }
if ! have libamdhip64 || ! have libhiprtc; then
    $SUDO apt-get update
    # the ROCm meta package of the Ubuntu archive (26.04 and later); rocminfo for the checks below
    $SUDO apt-get install -y rocm rocminfo || {
        echo "Could not install the 'rocm' package. What the archive offers:"
        apt-cache search --names-only "rocm|hip" | head -40
        exit 1
    }
fi
have libamdhip64 && have libhiprtc || { echo "HIP runtime or hipRTC library still not found"; exit 1; }

step "Access to the GPU (groups render and video)"
if [ -z "$SUDO" ]; then
    echo "running as root (a container): access given"
elif ! id -nG | grep -qw render || ! id -nG | grep -qw video; then
    $SUDO usermod -aG render,video "$USER"
    echo "Added $USER to the groups render and video. Log out and in (or reboot), then run this script again."
    exit 0
fi
if command -v rocminfo >/dev/null; then
    rocminfo | grep -E "Marketing Name|^ *Name: +gfx" | head -6
    arch=$(rocminfo | grep -o -m1 "gfx[0-9a-f]*" || true)
    [ -n "$arch" ] && export NR_HIP_ARCH="${NR_HIP_ARCH:-$arch}"
fi
echo "target architecture: ${NR_HIP_ARCH:-default of the current device}"

step "Rust"
if ! command -v cargo >/dev/null; then
    [ -f "$HOME/.cargo/env" ] || {
        $SUDO apt-get install -y build-essential curl
        curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
    }
    . "$HOME/.cargo/env"
fi
cargo --version
command -v cc >/dev/null || $SUDO apt-get install -y build-essential

step "Build and test with the HIP backend (a missing GPU is an error, not a skip)"
start=$(date +%s)
NR_REQUIRE_GPU=1 cargo test --release -p numerical-relativity-gpu --features hip -- --nocapture --test-threads=1
status=$?
echo "cargo test exit status $status after $(( $(date +%s) - start )) s"

step "Summary"
grep -E "^GP|^test result|panicked|HIP:" "$log" | grep -v "^== " | head -80
echo
echo "Log: $log (please send this file)"
exit $status
