# Arithmetic-intensity

Standalone versions of the MPI-CCOB compute-bound and memory-bound workloads, used to measure their arithmetic intensity (AI = flops / bytes moved to and from main memory). They do not use MPI and are not part of the CMake build.

| Source | Runs on | Precision | Argument |
|---|---|---|---|
| `cpu-compute-bound.c` | CPU, 1 thread | double | none |
| `cpu-memory-bound.c` | CPU, 1 thread | double | `triad`, `copy`, `scale` or `add` |
| `gpu-compute-bound.cu` | NVIDIA or AMD GPU (device 0) | float | none |
| `gpu-memory-bound.cu` | NVIDIA or AMD GPU (device 0) | float | `triad`, `copy`, `scale` or `add` |

## Compile

From this directory:

```sh
mkdir -p bin

# CPU
gcc -O3 -march=native -g cpu-compute-bound.c -o bin/cpu-compute-bound
gcc -O3 -march=native -g cpu-memory-bound.c  -o bin/cpu-memory-bound

# NVIDIA (add -arch=sm_80, sm_90, ... for your GPU)
nvcc -O3 -lineinfo -DHAVE_CUDA=1 -I../../include gpu-compute-bound.cu -o bin/gpu-compute-bound
nvcc -O3 -lineinfo -DHAVE_CUDA=1 -I../../include gpu-memory-bound.cu  -o bin/gpu-memory-bound

# AMD (gfx90a = MI200, gfx942 = MI300; older ROCm: add -DCCOB_LEGACY_ROCTX=1)
hipcc -O3 --offload-arch=gfx942 -DHAVE_HIP=1 -I../../include -x hip gpu-compute-bound.cu -o bin/gpu-compute-bound
hipcc -O3 --offload-arch=gfx942 -DHAVE_HIP=1 -I../../include -x hip gpu-memory-bound.cu  -o bin/gpu-memory-bound
```

`HAVE_CUDA=1` or `HAVE_HIP=1` selects the backend in `include/gpu_api.h`.

## Compute-bound or memory-bound?

The ridge point is where the roofline changes from the bandwidth limit to the compute limit:

$$\text{ridge} = \frac{\text{peak flops/s}}{\text{peak memory bandwidth (bytes/s)}}$$

- **AI below the ridge:** memory-bound. Performance is limited by bandwidth, so the program should reach close to peak bandwidth but not peak flops.
- **AI above the ridge:** compute-bound. The program should reach close to peak flops.

Example: an H100 SXM has about 67 TFLOP/s FP32 (without tensor cores) and 3.35 TB/s, so its ridge is about 20 flops/byte. `gpu-memory-bound triad` (0.17) is far below it, `gpu-compute-bound` (about 25,000) far above.

Use peaks that match the measurement:

- **Precision:** FP32 for the GPU programs, FP64 for the CPU programs.
- **One core for the CPU programs:** they are single-threaded, so use the peak flops of one core and the bandwidth one core can reach, not the full socket.
- **Measured rather than datasheet bandwidth:** use `likwid-bench -t triad -w S0:1GB:1` (one core) or STREAM on CPUs, `gpu-memory-bound triad` itself on GPUs.

`ncu` and `rocprof-compute` draw the roofline and place the kernel on it (see below), which does this comparison for you.

## Expected AI

Use these to check a measurement:

| Program | GPU (float) | CPU (double) |
|---|---|---|
| memory-bound `triad` | 0.17 | 0.083 |
| memory-bound `add` | 0.083 | 0.042 |
| memory-bound `scale` | 0.125 | 0.063 |
| memory-bound `copy` | 0 | 0 |
| compute-bound | about 25,000 | very large: the data stays in the L1 cache |

On CPUs, write-allocate can add one read per store, which lowers the memory-bound values by about a quarter to a third.

## Profile on NVIDIA GPUs: `ncu`

Roofline chart in the Nsight Compute GUI:

```sh
ncu --set full -o triad ./bin/gpu-memory-bound triad
ncu-ui triad.ncu-rep
```

Raw values for AI:

```sh
ncu --metrics smsp__sass_thread_inst_executed_op_fadd_pred_on.sum,smsp__sass_thread_inst_executed_op_fmul_pred_on.sum,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum,dram__bytes_read.sum,dram__bytes_write.sum \
    ./bin/gpu-memory-bound triad
```

AI = (fadd + fmul + 2 x ffma) / (DRAM bytes read + written). Metric names vary by GPU: check `ncu --query-metrics`. `ERR_NVGPUCTRPERM` means counter access is disabled for your user.

## Profile on AMD GPUs: `rocprof-compute`, `rocprofv3`

Roofline and full analysis (`omniperf` in older ROCm):

```sh
rocprof-compute profile --name triad -- ./bin/gpu-memory-bound triad
rocprof-compute analyze -p workloads/triad/<gpu-model>
```

Raw values for AI. `FETCH_SIZE` and `WRITE_SIZE` must be collected in separate runs:

```sh
rocprofv3 --pmc SQ_INSTS_VALU_ADD_F32 SQ_INSTS_VALU_MUL_F32 SQ_INSTS_VALU_FMA_F32 -d out/flops -- ./bin/gpu-memory-bound triad
rocprofv3 --pmc FETCH_SIZE -d out/read  -- ./bin/gpu-memory-bound triad
rocprofv3 --pmc WRITE_SIZE -d out/write -- ./bin/gpu-memory-bound triad
```

AI = 64 x (ADD + MUL + 2 x FMA) / (1024 x (FETCH_SIZE + WRITE_SIZE)). The instruction counters count per 64-thread wavefront; the sizes are in KiB.

## Profile on CPUs: `likwid-perfctr`

```sh
likwid-perfctr -a                                          # groups available on this CPU
likwid-perfctr -C 0 -g MEM_DP ./bin/cpu-memory-bound triad
```

`MEM_DP` (Intel Xeon, NVIDIA Grace) reports flops and memory traffic together. On AMD Zen 4/5 run `FLOPS_DP` and `MEM` separately (Zen 3: `MEM1` and `MEM2`). Memory counters cover the whole socket, so use an idle machine.

## Profile on CPUs: `perf`

Hot spots:

```sh
perf record ./bin/cpu-memory-bound triad
perf annotate cpu_memory_bound_triad
```

Floating-point operations:

```sh
perf stat -e fp_arith_inst_retired.scalar_double,fp_arith_inst_retired.128b_packed_double,fp_arith_inst_retired.256b_packed_double,fp_arith_inst_retired.512b_packed_double ./bin/cpu-compute-bound   # Intel
perf stat -e fp_ret_sse_avx_ops.all ./bin/cpu-compute-bound                                         # AMD Zen
perf stat -e fp_fixed_ops_spec,fp_scale_ops_spec ./bin/cpu-compute-bound                            # Arm Neoverse (Grace, Graviton)
```

- **Intel:** flops = scalar + 2 x 128b + 4 x 256b + 8 x 512b.
- **AMD:** the event counts flops directly.
- **Arm with 128-bit SVE (Grace):** flops = fixed + scale.

Memory traffic on Intel servers (root or low `perf_event_paranoid`):

```sh
sudo perf stat -a -e uncore_imc/cas_count_read/,uncore_imc/cas_count_write/ ./bin/cpu-memory-bound triad
```

On other CPUs, look for memory-controller events in `perf list`, or use LIKWID.
