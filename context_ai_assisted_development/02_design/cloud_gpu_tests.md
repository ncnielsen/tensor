# Rented data-centre GPUs: the test plan (roadmap 3z)

Decided by the user 12 Dec 2026: **RunPod** for NVIDIA and AMD Instinct on Linux (one account, both
vendors), **Azure** only for NVIDIA under Windows, **no AWS**. AMD Instinct under Windows is not
tested: AMD's HIP SDK for Windows supports Radeon cards, not Instinct (the RX 9070 XT covers AMD on
Windows in principle). Claude asks before each rental; no account names, keys or IDs in the repository.

Each test: the GPU crate's suite in strict mode (every GPU result against the processor's, a missing
GPU is an error) plus the speed tests GP2 (wave) and GP4 (Z4c right-hand side, n = 149), with one
script per platform that installs what is missing and writes one log:

| Platform | Script |
|---|---|
| NVIDIA, Linux | `gpu/test_on_cuda.sh` (NVRTC from PyPI, checksum checked, if no CUDA libraries are installed; checked on the GPU machine 12 Dec: GP1 equal, 0 difference) |
| AMD, Linux | `gpu/test_on_amd.sh` (finds ROCm in /opt/rocm; root in a container needs no sudo) |
| NVIDIA, Windows | `gpu/test_on_windows.ps1` (winget, NVRTC 12.4; checked on the RTX 4090 under Windows 11) |

## Step 0: accounts and limits (free, the user; can start today)

1. **RunPod:** account, prepaid credit (about $25 covers steps 1–2 with margin; prepaid also caps the
   cost), the user's SSH public key in the account settings.
2. **Azure:** account with a budget alert (e.g. $50) on the subscription. Request GPU quota: Quotas →
   Compute → the family **Standard NCADS_A100_v4** → 24 vCPUs, in a region that offers it (e.g. Sweden
   Central, West Europe or East US). New subscriptions start with zero GPU quota; approval can take days,
   so this goes first. Pay-as-you-go may be required (free-trial subscriptions get no GPU quota).

## Step 1: NVIDIA on Linux (RunPod, about 2 h, about $5–8)

1. Pod: **1× A100 80 GB** (Secure Cloud), a CUDA 12 image (e.g. RunPod's PyTorch template), container disk
   ≥ 30 GB, SSH enabled.
2. In the pod: `git clone https://github.com/ncnielsen/tensor.git && cd tensor && gpu/test_on_cuda.sh`
   (≈ 10 min build, ≈ 10–20 min tests).
3. Copy `gpu/cuda_test_*.log` back (scp, or paste); **terminate** the pod (a stopped pod still bills its disk).
4. Repeat with **1× H100** (SXM or PCIe, whichever is available): the second NVIDIA data-centre generation.
5. Expect: all tests pass with 0 differences (fmad off, as on the RTX 4090). Speed: data-centre cards have
   full f64 (A100 ≈ 9.7, H100 ≈ 25–34 TFLOP/s against ≈ 1.3 on the RTX 4090); the Z4c kernel is mostly
   memory-bound, so expect 2–4× the RTX 4090 in GP4, not 30×. The measured ratio goes into the device table.

## Step 2: AMD Instinct on Linux (RunPod, about 1–2 h, about $3–6)

Whenever it is convenient: it does not have to wait for the RX 9070 XT (an MI300X is a real AMD card for
the HIP backend, and probably the quicker first test).

1. Pod: **1× MI300X**, a ROCm image (RunPod's ROCm/PyTorch template). If RunPod has none free: AMD Developer
   Cloud (DigitalOcean) or Hot Aisle, same script.
2. `git clone … && cd tensor && gpu/test_on_amd.sh`; send `gpu/amd_test_*.log`; terminate the pod.
3. Expect: this is the HIP backend's first run on hardware, so failures are possible (it was written
   blind). A failure is debugged from the log; a second rental after the fix (another ~$3).

## Step 3: NVIDIA on Windows (Azure, about 2–3 h, about $10–15)

After the quota is granted.

1. VM: size **Standard_NC24ads_A100_v4**, image **Windows Server 2025 Datacenter** (it has winget, which the
   script needs; Server 2022 does not), the extension **NVIDIA GPU Driver Extension** (installs the
   data-centre driver), RDP allowed from the user's IP only.
2. RDP in, PowerShell, the one-line command at the top of `gpu/test_on_windows.ps1`; send
   `%USERPROFILE%\nr-test\windows_test_*.log`.
3. **Delete the resource group** afterwards (a stopped but not deallocated VM keeps billing; the disk bills
   until deleted). Optionally the same with **NCads H100 v5** if quota allows (about $7/h).
4. Expect: the card runs in TCC mode under Windows Server; CUDA works the same; 0 differences.

## Step 4: recording (Claude, after each step)

- `gpu/devices.json`: the card's row from "expected" to "tested" with OS, driver, date and GP4 speed;
  the website's device table follows on the next deploy.
- Roadmap 3z-a/b/c ticked with the result and the actual cost; CHANGELOG (Unreleased).
- If HIP passes on the MI300X: the HIP backend can go into 0.3 (the user's condition was "tested on
  hardware").
