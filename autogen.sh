#!/bin/sh
set -e

rm -rf build
cmake -S . -B build "$@"
cmake --build build -j
rm -rf build

echo "=========================================================================="
echo "Build completed successfully."
printf "Run the benchmark: ./bin/overlapX  (use --help for options)\n"
printf "To profile the last overlap iteration with Nsight Systems:\n"
printf "mpirun -np <num_processes> nsys profile --trace=cuda,nvtx,mpi --capture-range=nvtx --capture-range-end=stop-shutdown --nvtx-capture=OVERLAP_MEASUREMENT --env-var=NSYS_NVTX_PROFILER_REGISTER_ONLY=0 --output=profiles/rank%%q{OMPI_COMM_WORLD_RANK} ./bin/overlapX [options]\n"
printf "(add ,ucx to --trace if your MPI uses UCX)\n"
echo "=========================================================================="