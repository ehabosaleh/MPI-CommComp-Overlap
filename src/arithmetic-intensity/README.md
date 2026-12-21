# Arithmetic intensity

Small standalone programs that run the compute-bound and memory-bound workloads of MPI-CCOB on their own, so that their arithmetic intensity (AI) can be measured with a profiler:

$$\mathrm{AI} = \frac{\text{floating-point operations}}{\text{bytes moved to and from main memory}}$$


The programs print nothing on success; the results come from the profiler. The GPU programs always use device 0. Select another one with `CUDA_VISIBLE_DEVICES` or `HIP_VISIBLE_DEVICES`.

## Compile

Run all commands in this README from this directory (`src/arithmetic-intensity`).

```sh
mkdir -p bin
```

### CPU

```sh
gcc -O3 -march=native -g cpu-compute-bound.c -o bin/cpu-compute-bound
gcc -O3 -march=native -g cpu-memory-bound.c  -o bin/cpu-memory-bound
```

`-g` lets `perf` show source lines. Avoid `-ffast-math`, since it allows the compiler to rewrite the arithmetic you want to count.

### GPU: NVIDIA (CUDA)

```sh
nvcc -O3 -lineinfo -DHAVE_CUDA=1 -I../../include gpu-compute-bound.cu -o bin/gpu-compute-bound
nvcc -O3 -lineinfo -DHAVE_CUDA=1 -I../../include gpu-memory-bound.cu  -o bin/gpu-memory-bound
```

Add `-arch=sm_80` (A100), `-arch=sm_90` (H100) and so on to build for your GPU. `-lineinfo` lets `ncu` link its results to source lines.

### GPU: AMD (HIP)

```sh
hipcc -O3 --offload-arch=gfx942 -DHAVE_HIP=1 -I../../include -x hip gpu-compute-bound.cu -o bin/gpu-compute-bound
hipcc -O3 --offload-arch=gfx942 -DHAVE_HIP=1 -I../../include -x hip gpu-memory-bound.cu  -o bin/gpu-memory-bound
```

Use `gfx90a` for the MI200 series and `gfx942` for the MI300 series. If `rocprofiler-sdk-roctx/roctx.h` is not found (older ROCm), add `-DCCOB_LEGACY_ROCTX=1`.

`HAVE_CUDA=1` or `HAVE_HIP=1` is required: it selects the backend in `include/gpu_api.h`.

## Expected values

Use these values, derived from the source code, to check your measurements. An FMA counts as 2 operations.

**Memory-bound**, per array element:

| Mode | Operation | Flops | GPU bytes (float) | GPU AI | CPU bytes (double) | CPU AI |
|---|---|---|---|---|---|---|
| `triad` | GPU: `c = a + s*b`, CPU: `c = s*a + b` | 2 | 12 | 0.167 | 24 (32) | 0.083 (0.063) |
| `add` | `c = a + b` | 1 | 12 | 0.083 | 24 (32) | 0.042 (0.031) |
| `scale` | `c = s*a` | 1 | 8 | 0.125 | 16 (24) | 0.063 (0.042) |
| `copy` | `c = a` | 0 | 8 | 0 | 16 (24) | 0 |

The CPU values in parentheses include write-allocate: on many CPUs a store first reads the cache line of `c` from memory, which adds 8 bytes per element.

**Compute-bound:**

- **GPU:** 200,000 flops per element, 2 x 10^11 in total. Each element is read and written once (8 bytes), so AI is about 25,000 flops/byte. The array is only 4 MB and may stay in the L2 cache, so the measured value can be higher.
- **CPU:** about 2,065 flops per call and 2.1 x 10^10 in total. The data fits in the L1 cache, so there is almost no memory traffic. AI is then very large and dominated by background traffic; report it as "compute-bound" rather than as an exact number.

## Profile on NVIDIA GPUs: `ncu`

Roofline chart and memory summary, saved to a report for the Nsight Compute GUI:

```sh
ncu --set full -o triad ./bin/gpu-memory-bound triad
ncu-ui triad.ncu-rep
```

Only the raw values needed for AI:

```sh
ncu --metrics smsp__sass_thread_inst_executed_op_fadd_pred_on.sum,smsp__sass_thread_inst_executed_op_fmul_pred_on.sum,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum,dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum \
    ./bin/gpu-memory-bound triad
```

$$\mathrm{AI} = \frac{\text{fadd} + \text{fmul} + 2\,\text{ffma}}{\text{dram bytes read} + \text{dram bytes written}}$$

Take the units printed by `ncu` (KB, MB, GB) into account. Use `./bin/gpu-compute-bound` in the same way.

- Metric names depend on the GPU. List them with `ncu --query-metrics`.
- `ERR_NVGPUCTRPERM` means that your user may not read the performance counters. Ask the administrator to enable access.

## Profile on AMD GPUs: `rocprof-compute` or `rocprofv3`

Roofline and full analysis (MI200 series or newer):

```sh
rocprof-compute profile --name triad -- ./bin/gpu-memory-bound triad
rocprof-compute analyze -p workloads/triad/<gpu-model>
```

`<gpu-model>` is the directory created by the first command, for example `MI300X_A1`. In older ROCm releases the tool is called `omniperf`.

Only the raw values needed for AI. `FETCH_SIZE` and `WRITE_SIZE` cannot be collected together, so use separate runs:

```sh
rocprofv3 --pmc SQ_INSTS_VALU_ADD_F32 SQ_INSTS_VALU_MUL_F32 SQ_INSTS_VALU_FMA_F32 -d out/flops -- ./bin/gpu-memory-bound triad
rocprofv3 --pmc FETCH_SIZE -d out/read  -- ./bin/gpu-memory-bound triad
rocprofv3 --pmc WRITE_SIZE -d out/write -- ./bin/gpu-memory-bound triad
```

$$\mathrm{AI} \approx \frac{64\,(\text{ADD} + \text{MUL} + 2\,\text{FMA})}{1024\,(\text{FETCH SIZE} + \text{WRITE SIZE})}$$

The instruction counters count once per wavefront of 64 threads, hence the factor 64. This slightly overestimates the flops when some threads of a wavefront are idle. `FETCH_SIZE` and `WRITE_SIZE` are in KiB. List the available counters with `rocprofv3-avail list --pmc`.

## Profile on CPUs: `likwid-perfctr`

LIKWID is the easiest way to get flops and memory traffic together. List the groups your CPU supports, then measure on one pinned core:

```sh
likwid-perfctr -a
likwid-perfctr -C 0 -g MEM_DP ./bin/cpu-memory-bound triad
likwid-perfctr -C 0 -g MEM_DP ./bin/cpu-compute-bound
```

| CPU | Groups |
|---|---|
| Intel Xeon (Cascade Lake, Ice Lake, Sapphire Rapids), NVIDIA Grace | `MEM_DP` |
| AMD Zen 4, Zen 5 | `FLOPS_DP` and `MEM`, in two runs |
| AMD Zen 3 | `FLOPS_DP`, `MEM1` and `MEM2`, in three runs (add both memory volumes) |

If the group does not print the operational intensity directly, divide the DP flop rate by the memory bandwidth. With separate runs, multiply the flop rate by its runtime and divide by the memory data volume.

Memory counters cover the whole socket, so use an otherwise idle machine. The numbers also include the initialization of the arrays, which is a small part of the total for the memory-bound program.

## Profile on CPUs: `perf`

Hot spots, by function and by instruction:

```sh
perf record ./bin/cpu-memory-bound triad
perf report
perf annotate cpu_memory_bound_triad
```

Floating-point operations. The events depend on the CPU:

```sh
# Intel
perf stat -e fp_arith_inst_retired.scalar_double,fp_arith_inst_retired.128b_packed_double,fp_arith_inst_retired.256b_packed_double,fp_arith_inst_retired.512b_packed_double ./bin/cpu-compute-bound

# AMD Zen
perf stat -e fp_ret_sse_avx_ops.all ./bin/cpu-compute-bound

# Arm Neoverse V1/V2/N2 (NVIDIA Grace, AWS Graviton3/4)
perf stat -e fp_fixed_ops_spec,fp_scale_ops_spec ./bin/cpu-compute-bound
```

- **Intel:** flops = scalar + 2 x 128b + 4 x 256b + 8 x 512b. FMAs are already counted twice. Leave out the 512b event if the CPU has no AVX-512.
- **AMD:** the event counts flops directly.
- **Arm:** flops = fixed + scale x (SVE vector length / 128). On Grace the vector length is 128 bits, so just add the two values.

Memory traffic on Intel servers, for the whole system (needs root or a low `perf_event_paranoid` setting):

```sh
sudo perf stat -a -e uncore_imc/cas_count_read/,uncore_imc/cas_count_write/ ./bin/cpu-memory-bound triad
```

`perf` normally prints these in MiB. Divide the flops by the sum of both in bytes to get AI. On other CPUs, look for memory-controller events in `perf list` or use LIKWID.
