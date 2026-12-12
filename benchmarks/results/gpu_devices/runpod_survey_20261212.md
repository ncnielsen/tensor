# GPU survey on RunPod, 12 Dec 2026 (commit 7126b56, release 0.4.0)

`gpu/test_on_cuda.sh` with NR_NVRTC_FROM_PYPI=1 (NVRTC 12.4.127 from PyPI) in the image
runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04, one card per pod. 16 tests: the GP suite (every result
against the processor; the two GP8 comparisons through transcendental functions within their tolerance, 881 and
2516 values within 9.9e-16 and 1.2e-14, identical on every card), the fluid tests GF1/GF2 and the run-file test
GF3. "0 differ" means bit for bit. Speeds: GP2 wave equation (ns per point per right-hand side), GP4 Z4c
right-hand side at n = 149 (ns per point).

| Card | Arch (sm) | Driver | Memory | Result | GP2 ns | GP4 ns | Test time |
|---|---|---|---|---|---|---|---|
| GeForce RTX 3090 | Ampere (8.6) | 580.65.06 | 24 GB | 16/16, bit for bit | 0.60 | 30.8 | 836 s |
| GeForce RTX 4080 SUPER | Ada (8.9) | 570.211.01 | 16 GB | 16/16, bit for bit | 0.49 | 21.6 | 859 s |
| RTX A4500 | Ampere (8.6) | 570.211.01 | 20 GB | 16/16, bit for bit | 0.89 | 46.0 | 787 s |
| RTX 6000 Ada | Ada (8.9) | 550.78 | 48 GB | 16/16, bit for bit | 0.31 | 12.5 | 1215 s |
| GeForce RTX 3070 | Ampere (8.6) | 580.65.06 | 8 GB | 16/16, bit for bit | 1.06 | 52.4 | 1734 s |
| RTX 5000 Ada | Ada (8.9) | 590.48.01 | 32 GB | 16/16, bit for bit | 0.49 | 17.5 | 1523 s |
| A40 | Ampere (8.6) | 595.112.07 | 48 GB | 16/16, bit for bit | 0.68 | 32.9 | 1109 s |
| RTX A2000 | Ampere (8.6) | 550.127.05 | 6 GB | 16/16, bit for bit | 2.04 | 104.6 | 2150 s |
| RTX PRO 4000 Blackwell | Blackwell (12.0) | 595.112.13 | 24 GB | 16/16, bit for bit (NVRTC 12.4: fallback to sm_90, translated by the driver) | 0.60 | 27.7 | 943 s |
| H100 NVL | Hopper (9.0) | 570.133.20 | 94 GB | 16/16, bit for bit | 0.08 | 4.8 | 913 s |
| B200 | Blackwell (10.0) | 595.112.13 | 180 GB | 16/16, bit for bit (NVRTC 12.4: fallback to sm_90, translated by the driver) | 0.05 | 3.4 | 913 s |
| L40S | Ada (8.9) | 595.112.07 | 48 GB | 16/16, bit for bit | 0.35 | 13.4 | 735 s |
| Tesla V100 SXM2 | Volta (7.0) | 550.127.08 | 16 GB | 16/16, bit for bit | 0.26 | 15.2 | 1570 s |
| H200 SXM | Hopper (9.0) | 595.112.07 | 141 GB | 16/16, bit for bit | 0.06 | 4.2 | 1031 s |
| A100 80GB PCIe | Ampere (8.0) | 595.112.07 | 80 GB | 16/16, bit for bit | 0.15 | 8.2 | 1255 s |
| RTX PRO 6000 Blackwell Server | Blackwell (12.0) | 595.112.07 | 96 GB | 16/16, bit for bit (NVRTC 12.4: fallback to sm_90) | 0.23 | 10.9 | 673 s |
| L4 | Ada (8.9) | 595.112.07 | 24 GB | 16/16, bit for bit | 1.03 | 43.0 | 1470 s |
| RTX A4000 | Ampere (8.6) | 595.112.13 | 16 GB | 16/16, bit for bit | 1.16 | 56.4 | 1831 s |
| L40 | Ada (8.9) | 550.144.03 | 48 GB | 19/19, bit for bit (incl. GR1–GR3) | 0.35 | 13.6 | 1588 s |
| RTX A5000 | Ampere (8.6) | 550.144.03 | 24 GB | 19/19, bit for bit (incl. GR1–GR3) | 0.75 | 39.0 | 1670 s |
| GeForce RTX 5080 | Blackwell (12.0) | 580.65.06 | 16 GB | 19/19, bit for bit (incl. GR1–GR3; NVRTC 12.4: fallback to sm_90) | 0.41 | 19.3 | 1225 s |
| GeForce RTX 3080 | Ampere (8.6) | 580.95.05 | 10 GB | 19/19, bit for bit (incl. GR1–GR3) | 0.71 | 36.2 | 1252 s |
| RTX 4000 Ada | Ada (8.9) | 595.112.07 | 20 GB | 19/19, bit for bit (incl. GR1–GR3) | 0.96 | 41.8 | 1728 s |

Together with the cards tested earlier the same day (RTX 4090 at home, RTX 5090, A100 SXM, H100 SXM, MI300X,
RX 9070 XT): 24 GPU models, five NVIDIA architectures from Volta (sm_70, 2017) to Blackwell (sm_100, sm_120) and two
AMD architectures (CDNA3, RDNA4), every one equal to the processor bit for bit.

Later the same evening (commit with the mesh-refinement tests GR1–GR3, 19 tests): L40, RTX A5000, RTX 5080, and the
cards below as they came into stock. Still missing at the time of writing: see the device table. Rubin is not offered.
Cost of the survey: about $10 (RunPod balance 18.45 → 8.89 including the last minutes of the earlier MI300X pod).
