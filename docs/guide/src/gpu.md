# GPU and out-of-core

## In-core

The whole state lives in GPU memory. Only the sample steps copy it back, for the
measurements that need the full field. The Weyl fields and their values on the extraction
spheres are computed on the card every step.

- **Classical RK4:** about 1 kB per grid point.
- **Low-storage RK** (`integrator = "lsrk"`): the 5-stage 4th-order scheme of Carpenter and
  Kennedy, using half the memory.

On an RTX 4090 (24 GB) that is up to about 38 million points (a 335³ grid) with the
low-storage integrator.

## Out-of-core

`out_of_core = "auto"` keeps the state in pinned host memory and streams it through the GPU
in slabs of x-planes:
- each slab carries a halo of 3 planes for the stencils;
- a slab's new state goes back only after the next slab has read its halo;
- uploads, kernels and downloads run on separate CUDA streams, so copies overlap with
  computation.

The results equal the in-core results bit for bit.

The limit is host memory, about 770 bytes per point: 128 GB of RAM allows roughly 150
million points. Speed is set by the PCIe link. On PCIe Gen 3 the transfers reach about
18.5 GB/s, and a step takes about 2.7 times the in-core time (measured at n = 201).

## Choosing

| Grid | Use |
|---|---|
| Fits the GPU with RK4 | `gpu = true` |
| Fits only with half the memory | `gpu = true`, `integrator = "lsrk"` |
| Larger than the GPU | `gpu = true`, `integrator = "lsrk"`, `out_of_core = "auto"` |

`nr-run check` prints the grid size, so you can estimate the memory before running.
