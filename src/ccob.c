#include"ccob.h"

static int portable_isend(void*buf, u_int64_t count, MPI_Datatype datatype, int dest, int tag, MPI_Comm comm, MPI_Request *request) {
	#if MPI_VERSION >= 4
		return MPI_Isend_c(buf, count, datatype, dest, tag, comm, request);
	#else
		if(count > INT_MAX) {
			fprintf(stderr, "Error: count exceeds INT_MAX for MPI_Isend\n");
			return MPI_ERR_COUNT;
		}
		return MPI_Isend(buf, count, datatype, dest, tag, comm, request);
	#endif
}
static int portable_irecv(void*buf, u_int64_t count, MPI_Datatype datatype, int source, int tag, MPI_Comm comm, MPI_Request *request) {
	#if MPI_VERSION >= 4
		return MPI_Irecv_c(buf, count, datatype, source, tag, comm, request);
	#else
		if(count > INT_MAX) {
			fprintf(stderr, "Error: count exceeds INT_MAX for MPI_Irecv\n");
			return MPI_ERR_COUNT;
		}
		return MPI_Irecv(buf, count, datatype, source, tag, comm, request);
	#endif
}

void usage(char *prog_name) {
	fprintf(stderr,"Usage: %s [--dim=N] [--ratio=P] [--dev=cpu/gpu] [--with-progress=0/1] [--progress-thread=0/1] [--min-bytes=N] [--max-bytes=N] [--compute-bound=0/1] [--memory-mode=MODE]\n\n", prog_name);
	fprintf(stderr,"--dim: 1 for 1D grid, 2 for 2D grid, 3 for 3D grid\n\n");
	fprintf(stderr,"--ratio: Desired computation to pure communication time ratio (e.g., 50 for 50%%)\n\n");
	fprintf(stderr,"--dev: cpu to run the benchmark on the CPU or gpu to run the benchmark on the GPU\n\n");
	fprintf(stderr,"--with-progress: 0 to disable progress thread, 1 to fork progress thread for each CPU rank. When using GPUs, it enables CPU Polling without forking a thread\n\n");
	fprintf(stderr,"--progress-thread (GPU only): 1 for launching one thread per rank dedicated solely to progress, 0 to use the default CPU Polling if --with-progress was enabled \n\n");
	fprintf(stderr,"--min-bytes: Desired minimum number of bytes\n\n");
	fprintf(stderr,"--max-bytes: Desired maximum number of bytes\n\n");
	fprintf(stderr,"--compute-bound: Flag to indicate compute-bound benchmark\n\n");
	fprintf(stderr,"--memory-mode: Mode for memory-bound operations (triad, copy, scale, add)\n\n");
	fprintf(stderr,"Example:\n mpirun -np 36 ./overlapX --dim=2 --ratio=100 --dev=cpu --with-progress=1 --min-bytes=1048576 --max-bytes=67108864 --compute-bound=0 --memory-mode=triad\n\n");
}
size_t parse_size(const char* s){
	char*end=NULL;
    errno=0;
    unsigned long long v=strtoull(s,&end,10);
    if (errno!=0 || end==s){
		fprintf(stderr, "Invalid size: %s\n", s);
        exit(EXIT_FAILURE);
    }
    unsigned long long mul=1;
    if(*end){
        if(strcasecmp(end,"k")==0) mul=1000ULL;
        else if(strcasecmp(end,"m")==0) mul=1000ULL*1000ULL;
        else if(strcasecmp(end,"g")==0) mul=1000ULL*1000ULL*1000ULL;
        else if(strcasecmp(end,"kib")==0) mul=1024ULL;
        else if(strcasecmp(end,"mib")==0) mul=1024ULL*1024ULL;
        else if(strcasecmp(end,"gib")==0) mul=1024ULL*1024ULL*1024ULL;
        else {
			fprintf(stderr, "Unknown size suffix: %s\n", end);
            exit(EXIT_FAILURE);
        }
    }
    //if(mul!=0&&v>(unsigned long)SIZE_MAX/mul){
	//	fprintf(stderr,"Passed size is too large\n");
    //    exit(EXIT_FAILURE);
    //}

    return (size_t)v*mul;
 }


static int get_local_rank(){
	MPI_Comm local_comm;
	int local_rank=0;
	MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local_comm);
	MPI_Comm_rank(local_comm,&local_rank);
	MPI_Comm_free(&local_comm);
	return local_rank;
}
static int coordinates(int*dims,int*coords, int rank,int size, int dim){ 
	if(dim==3){
		dims[0] = dims[1] = dims[2] = (int)cbrt((double)size);
		int cbrt_size = (int)cbrt((double)dims[0]*dims[1]*dims[2]);
		if (cbrt_size * cbrt_size * cbrt_size != size) {
				if (rank == 0) {
					fprintf(stderr, "Number of processes must be a perfect cube for 3D grid\n");
				}
				MPI_Finalize();
				return -1;
			}
		coords[0] = rank / (cbrt_size * cbrt_size);
		coords[1] = (rank % (cbrt_size * cbrt_size)) / cbrt_size;
		coords[2] = rank % cbrt_size;
	}
	else if(dim==2){
		dims[0]=dims[1]=(int)sqrt((double)size);
		int sqrt_size=(int)sqrt((double)dims[0]*dims[1]);
		if(sqrt_size * sqrt_size != size) {
				if (rank == 0) {
					fprintf(stderr, "Number of processes must be a perfect square for 2D grid\n");
				}
				MPI_Finalize();
				return -1;
			}
		coords[0] = rank / sqrt_size;
		coords[1] = rank % sqrt_size;
		coords[2] = 0;
	}
	else if(dim==1){
		dims[0] = size;
		coords[0] = rank;
		coords[1] = 0;
		coords[2] = 0;
	}
	return 0;

}
static void find_neighbors(int*left,int*right,int*front,int*back,int*bottom,int*top, int *dims, int*coords, int rank, int dim){
	if(dim==3){
		*left = (coords[2]==0) ? MPI_PROC_NULL : rank - 1;
		*right = (coords[2]==dims[2]-1) ? MPI_PROC_NULL : rank + 1;
		*front = (coords[1]==0) ? MPI_PROC_NULL : rank - dims[2];
		*back = (coords[1]==dims[1]-1) ? MPI_PROC_NULL : rank + dims[2];
		*bottom = (coords[0]==dims[0]-1) ? MPI_PROC_NULL : rank + dims[2]*dims[1];
		*top = (coords[0]==0) ? MPI_PROC_NULL : rank - dims[2]*dims[1];
	}
	else if(dim==2){
		*left = (coords[1]==0) ? MPI_PROC_NULL : rank - 1;
		*right = (coords[1]==dims[1]-1) ? MPI_PROC_NULL : rank + 1;
		*top = (coords[0]==0) ? MPI_PROC_NULL : rank - dims[1];
		*bottom = (coords[0]==dims[0]-1) ? MPI_PROC_NULL : rank + dims[1];
	}
	else if(dim==1){
		*left = (coords[0]==0) ? MPI_PROC_NULL : rank - 1;
		*right = (coords[0]==dims[0]-1) ? MPI_PROC_NULL : rank + 1;
	}

}
static void post_sendrecv(int left,int right, int front, int back, int bottom, int top, int dim,char**send_buffers,char**recv_buffers, MPI_Request *reqs, int *req_count,size_t local_N){
	if (dim==3) {
		if(left != MPI_PROC_NULL) {
			
			portable_isend(send_buffers[0], local_N, MPI_CHAR, left, 0, MPI_COMM_WORLD, &reqs[(*req_count)++]);
			portable_irecv(recv_buffers[0], local_N, MPI_CHAR, left, 0, MPI_COMM_WORLD, &reqs[(*req_count)++]);
		}
		if(right != MPI_PROC_NULL) {
			portable_isend(send_buffers[1], local_N, MPI_CHAR, right, 0, MPI_COMM_WORLD, &reqs[(*req_count)++]);
			portable_irecv(recv_buffers[1], local_N, MPI_CHAR, right, 0, MPI_COMM_WORLD, &reqs[(*req_count)++]);
		}
		if(front != MPI_PROC_NULL) {
			portable_isend(send_buffers[2], local_N, MPI_CHAR, front, 0, MPI_COMM_WORLD, &reqs[(*req_count)++]);
			portable_irecv(recv_buffers[2], local_N, MPI_CHAR, front, 0, MPI_COMM_WORLD, &reqs[(*req_count)++]);
		}
		if(back != MPI_PROC_NULL) {
			portable_isend(send_buffers[3], local_N, MPI_CHAR, back, 0, MPI_COMM_WORLD, &reqs[(*req_count)++]);
			portable_irecv(recv_buffers[3], local_N, MPI_CHAR, back, 0, MPI_COMM_WORLD, &reqs[(*req_count)++]);
		}
		if(top != MPI_PROC_NULL) {
			portable_isend(send_buffers[4], local_N, MPI_CHAR, top, 0, MPI_COMM_WORLD, &reqs[(*req_count)++]);
			portable_irecv(recv_buffers[4], local_N, MPI_CHAR, top, 0, MPI_COMM_WORLD, &reqs[(*req_count)++]);
		}
		if(bottom != MPI_PROC_NULL) {
			portable_isend(send_buffers[5], local_N, MPI_CHAR, bottom, 0, MPI_COMM_WORLD, &reqs[(*req_count)++]);
			portable_irecv(recv_buffers[5], local_N, MPI_CHAR, bottom, 0, MPI_COMM_WORLD, &reqs[(*req_count)++]);
		}
    } else if(dim==2){ 

		if(left != MPI_PROC_NULL) {
			portable_isend(send_buffers[0], local_N, MPI_CHAR, left, 0, MPI_COMM_WORLD, &reqs[(*req_count)++]);
			portable_irecv(recv_buffers[0], local_N, MPI_CHAR, left, 0, MPI_COMM_WORLD, &reqs[(*req_count)++]);
		}
		if(right != MPI_PROC_NULL) {
			portable_isend(send_buffers[1], local_N, MPI_CHAR, right, 0, MPI_COMM_WORLD, &reqs[(*req_count)++]);
			portable_irecv(recv_buffers[1], local_N, MPI_CHAR, right, 0, MPI_COMM_WORLD, &reqs[(*req_count)++]);
		}
		if(top != MPI_PROC_NULL) {
			portable_isend(send_buffers[2], local_N, MPI_CHAR, top, 0, MPI_COMM_WORLD, &reqs[(*req_count)++]);
			portable_irecv(recv_buffers[2], local_N, MPI_CHAR, top, 0, MPI_COMM_WORLD, &reqs[(*req_count)++]);
		}
		if(bottom != MPI_PROC_NULL) {
			portable_isend(send_buffers[3], local_N, MPI_CHAR, bottom, 0, MPI_COMM_WORLD, &reqs[(*req_count)++]);
			portable_irecv(recv_buffers[3], local_N, MPI_CHAR, bottom, 0, MPI_COMM_WORLD, &reqs[(*req_count)++]);
		}
    }
	else if(dim==1){
		if(left != MPI_PROC_NULL) {
			portable_isend(send_buffers[0], local_N, MPI_CHAR, left, 0, MPI_COMM_WORLD, &reqs[(*req_count)++]);
			portable_irecv(recv_buffers[0], local_N, MPI_CHAR, left, 0, MPI_COMM_WORLD, &reqs[(*req_count)++]);
		}
		if(right != MPI_PROC_NULL) {
			portable_isend(send_buffers[1], local_N, MPI_CHAR, right, 0, MPI_COMM_WORLD, &reqs[(*req_count)++]);
			portable_irecv(recv_buffers[1], local_N, MPI_CHAR, right, 0, MPI_COMM_WORLD, &reqs[(*req_count)++]);
		}
	}

}

int run_overlap_benchmark(int rank, int size, int dim, int compToPureCommRatio, size_t min_bytes,size_t max_bytes, int compute_bound,memory_mode_t memory_mode, int do_progress) { 
	int iter;
    double t_pure_total=0.0, t_comp_total=0.0, t_ovrl_total=0.0;
    double overlap=0.0,overlap_local=0.0,overlap_global=0.0,overlap_sq=0.0,overlap_sq_global=0.0;
    //double  t_pure_global=0.0, t_compute_global=0.0, t_ovrl_global=0.0;
	double t_comp=0.0,t_ovrl=0.0;
	int dims[3], coords[3];
	int num_neighbors = 0;
	int left=MPI_PROC_NULL, right=MPI_PROC_NULL, front=MPI_PROC_NULL, back=MPI_PROC_NULL, bottom=MPI_PROC_NULL, top=MPI_PROC_NULL;
	struct {
    	double value;
    	int rank;
	}local_maxloc,global_maxloc;

	MPI_Comm_rank(MPI_COMM_WORLD,&rank);
	MPI_Comm_size(MPI_COMM_WORLD,&size);
		
	if(dim==3){
		coordinates(dims,coords,rank,size,3);
		num_neighbors=6;
		find_neighbors(&left,&right,&front,&back,&bottom,&top,dims,coords,rank,3);
	}
	else if(dim==2){
		coordinates(dims,coords,rank,size,2);
		num_neighbors=4;
		find_neighbors(&left,&right,&front,&back,&bottom,&top,dims,coords,rank,2);
	}
	else if(dim==1){
		coordinates(dims,coords,rank,size,1);
		num_neighbors=2;
		find_neighbors(&left,&right,&front,&back,&bottom,&top,dims,coords,rank,1);
	}

	init_memory_bound_buffers(256UL*1024UL*1024UL);
    if (rank==0) {
		printf("=========================================================================\n");
		if (dim==3) {
			printf("\nRunning 3D benchmark on CPU with ranks grid %dx%dx%d\n", dims[0], dims[1], dims[2]);
		} else if(dim==2){
			printf("\nRunning 2D benchmark on CPU with ranks grid %dx%d\n", dims[0], dims[1]);
		} else if(dim==1){
			printf("\nRunning 1D benchmark on CPU with ranks grid %d\n", dims[0]);
		}
		printf("With custom progress thread: %s\n", do_progress ? "Yes" : "No");
		printf("Compute-bound benchmark: %s\n", compute_bound ? "Yes" : "No");
		if (!compute_bound) {
			printf("Memory-bound mode: %s\n", memory_mode == MEMORY_MODE_TRIAD ? "Triad" : memory_mode == MEMORY_MODE_COPY ? "Copy" : memory_mode == MEMORY_MODE_SCALE ? "Scale" : "Add");
		}
		printf("=========================================================================\n");
		printf("%-20s%-20s%-20s%-20s%-20s%-20s%-20s%-20s\n","Size (Bytes)","Pure Comm(us)","Comp CPU(us)","Actual Ratio %","Requested Ratio %","Overlap Max(us)","Overlap Ratio%","Local mean ± SD");
    }

    MPI_Request *reqs=(MPI_Request*)malloc(2*num_neighbors*sizeof(MPI_Request));
	progress_thread_data_t progress_data;
	progress_data.is_gpu=0;

	if(do_progress)
		start_progress_thread(&progress_data);

    for (size_t local_N=min_bytes;local_N <= max_bytes; local_N *= 2) {

        char *send_buffers[6];
        char *recv_buffers[6];
		size_t avil_mem=get_free_memory();
		size_t usable = avil_mem*8/10;
		if(local_N>usable/12) {
        	fprintf(stderr,"Rank %d: insufficient host memory for 12 buffers of %.2f GiB each. Available: %.2f GiB\n",rank,(double)local_N / (1024.0 * 1024.0 * 1024.0),(double)avil_mem / (1024.0 * 1024.0 * 1024.0));
        	break;
    	}
		for (int i = 0; i < 6; i++) {
        	send_buffers[i] = (char *)malloc(local_N);
        	recv_buffers[i] = (char *)malloc(local_N);
        	for (size_t j = 0; j < local_N; j++) {
            	send_buffers[i][j] = 'a' + i;
            	recv_buffers[i][j] = 'a' + i;
        	}
        }
        for (iter =0; iter< MAX_ITER; iter++){
            int req_count=0;
			MPI_Barrier(MPI_COMM_WORLD);
            double init_time=MPI_Wtime();
            post_sendrecv(left,right,front,back,bottom,top,dim,send_buffers,recv_buffers,reqs,&req_count,local_N);
            if(do_progress){
				post_progress_thread_requests(&progress_data, reqs, req_count);
				wait_progress_thread(&progress_data);
			}
			else{
				MPI_Waitall(req_count,reqs,MPI_STATUSES_IGNORE);
			}
            if(iter>=SKIP) {
                t_pure_total += MPI_Wtime()-init_time;
            }
            		
    	}
        t_pure_total = 1e6 * t_pure_total/(MAX_ITER-SKIP);
        for (iter = 0; iter < MAX_ITER; iter++) {
            int req_count = 0;
			MPI_Barrier(MPI_COMM_WORLD);

            double init_time = MPI_Wtime();
            post_sendrecv(left,right,front,back,bottom,top,dim,send_buffers,recv_buffers,reqs,&req_count,local_N);	
            if(do_progress){
				post_progress_thread_requests(&progress_data, reqs, req_count);
			}
			double targetComputeTime = (compToPureCommRatio/100.0)*t_pure_total;
            double tcomp_start = MPI_Wtime();
            compute_on_host((targetComputeTime/1e6),compute_bound,memory_mode);
            t_comp = MPI_Wtime()-tcomp_start;
			
			if(do_progress){
				wait_progress_thread(&progress_data);
			}
			else{
            	MPI_Waitall(req_count,reqs,MPI_STATUSES_IGNORE);
			}
            t_ovrl=MPI_Wtime()-init_time;

            if(iter>=SKIP){
                t_comp_total += t_comp;
                t_ovrl_total += t_ovrl;
            }
        }

        t_comp_total = (t_comp_total*1e6)/(MAX_ITER-SKIP);
        t_ovrl_total= (t_ovrl_total*1e6)/(MAX_ITER-SKIP);
		overlap_local= 100.0 * fmax(0.0,fmin(1.0,(t_pure_total+t_comp_total-t_ovrl_total)/fmin(t_pure_total, t_comp_total)));
		overlap_sq=overlap_local*overlap_local;
		
		MPI_Allreduce(&overlap_local,&overlap_global,1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
		MPI_Allreduce(&overlap_sq, &overlap_sq_global,1, MPI_DOUBLE, MPI_SUM,MPI_COMM_WORLD);

		local_maxloc.value=t_ovrl_total;
		local_maxloc.rank =rank;
		MPI_Allreduce(&local_maxloc,&global_maxloc,1,MPI_DOUBLE_INT,MPI_MAXLOC,MPI_COMM_WORLD);
		int critical_rank=global_maxloc.rank;
		double critical_times[3];
		if(rank==critical_rank) {
    		critical_times[0]=t_pure_total;
   			critical_times[1]=t_comp_total;
    		critical_times[2]=t_ovrl_total;
		}

		MPI_Bcast(critical_times,3,MPI_DOUBLE,critical_rank,MPI_COMM_WORLD);

		double t_pure_reported=critical_times[0];
		double t_comp_reported=critical_times[1];
		double t_ovrl_reported=critical_times[2];

		
		/*
		MPI_Allreduce(&t_comp_total, &t_compute_global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
		MPI_Allreduce(&t_ovrl_total, &t_ovrl_global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
		MPI_Allreduce(&t_pure_total, &t_pure_global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
		*/

        if(rank == 0) {
			double actualRatio=100.0*(t_comp_reported/t_pure_reported);
			overlap= 100.0 * fmax(0.0,fmin(1.0,(t_pure_reported+t_comp_reported-t_ovrl_reported)/fmin(t_pure_reported, t_comp_reported)));
            double overlap_avr=overlap_global/size;
			double overlap_std = sqrt(fmax(0.0,overlap_sq_global/size-overlap_avr*overlap_avr));
			printf("%-20zu%-20.3f%-20.3f%-20.3f%-20d%-20.3f%-20.3f%-10.3f ± %-8.3f\n",local_N, t_pure_reported, t_comp_reported,actualRatio,compToPureCommRatio, t_ovrl_reported, overlap,overlap_avr,overlap_std);
        }
		t_comp_total=0;
		t_ovrl_total=0;
		t_pure_total=0;
		//t_pure_global=0;
		//t_compute_global=0;
		//t_ovrl_global=0;
	
        for (int i = 0; i < 6; i++) {
        	free(send_buffers[i]);
        	free(recv_buffers[i]);
        }
    }
	if(do_progress)
		terminate_progress_thread(&progress_data);
    free(reqs);
	return 0;
}

#if HAVE_GPU

int run_overlap_benchmark_gpu(int rank, int size, int dim, int compToPureCommRatio, size_t min_bytes, size_t max_bytes,int do_progress, int enable_thread, int compute_bound, memory_mode_t memory_mode) {
	int iter;
	int gpu_inner_iters;
	int hostname_len;
	char hostname[MPI_MAX_PROCESSOR_NAME];
	MPI_Get_processor_name(hostname, &hostname_len);

	gpu_memory_calibration_t mem_cal={0,0,0,0};
	size_t elems_per_pass = ELEMS_PER_PASS;
	size_t max_elems = VECTOR_DIM_MEM;
	size_t N = max_elems;
	double measured_unit_us=0.0;

    double t_pure_total=0.0, t_comp_total=0.0, t_ovrl_total=0.0;
    double overlap=0.0,overlap_local=0.0,overlap_global=0.0,overlap_sq=0.0,overlap_sq_global=0.0;
    //double  t_pure_global=0.0, t_compute_global=0.0, t_ovrl_global=0.0;
	double t_comp=0.0,t_ovrl=0.0;
	struct {
    	double value;
    	int rank;
	}local_maxloc,global_maxloc;

	int dims[3], coords[3];
	int num_neighbors;
	int left=MPI_PROC_NULL, right=MPI_PROC_NULL, front=MPI_PROC_NULL, back=MPI_PROC_NULL, bottom=MPI_PROC_NULL, top=MPI_PROC_NULL;

	MPI_Comm_rank(MPI_COMM_WORLD,&rank);
	MPI_Comm_size(MPI_COMM_WORLD,&size);
	int local_rank=get_local_rank();
	int device_count=0;
	CHECK_GPU_ERROR(gpuGetDeviceCount(&device_count));
	CHECK_GPU_ERROR(gpuSetDevice(local_rank%device_count));
	gpuDeviceProp prop;
	CHECK_GPU_ERROR(gpuGetDeviceProperties(&prop,local_rank%device_count));
	
	gpuStream_t stream;
	CHECK_GPU_ERROR(gpuStreamCreate(&stream));
	int grid=prop.multiProcessorCount*6;
	int block=TPB_256;
	
	init_vector(N);
	/*
	int device=local_rank%device_count;
	
	printf( "Rank %d: host=%s device=%d GPU=%s SMs=%d nominal_clock=%d kHz " "grid=%d block=%d n=%zu\n", rank,hostname,device,prop.name,prop.multiProcessorCount,prop.clockRate,grid,block,N);

	fflush(stdout);
	*/

	MPI_Barrier(MPI_COMM_WORLD);
	if(compute_bound==1){
		gpu_inner_iters=calibrate_inner_iter(d_a,stream,grid,block,VECTOR_DIM_COMP,5,&measured_unit_us);
	}
	else{
		mem_cal=calibrate_memory_bound_kernel(d_c,d_a,d_b,stream,grid,block,elems_per_pass,max_elems,400,memory_mode);
		/*
		if (rank == 0) {
    		printf("elems_per_pass = %zu\n", elems_per_pass);
    		printf("max_elems      = %zu\n", max_elems);
    		printf("max passes     = %zu\n", max_elems / elems_per_pass);
    		printf("per vector     = %.3f MB\n",(double)(max_elems * sizeof(float)) / (1024.0 * 1024.0));
    		printf("3 vectors      = %.3f MB\n",(double)(3.0 * max_elems * sizeof(float)) / (1024.0 * 1024.0));
		}
		*/
	}
	if(dim==3){
		coordinates(dims,coords,rank,size,3);
		num_neighbors=6;
		find_neighbors(&left,&right,&front,&back,&bottom,&top,dims,coords,rank,3);
	}
	else if(dim==2){
		coordinates(dims,coords,rank,size,2);
		num_neighbors=4;
		find_neighbors(&left,&right,&front,&back,&bottom,&top,dims,coords,rank,2);
	}
	else if(dim==1){
		coordinates(dims,coords,rank,size,1);
		num_neighbors=2;
		find_neighbors(&left,&right,&front,&back,&bottom,&top,dims,coords,rank,1);
	}

	MPI_Barrier(MPI_COMM_WORLD);
	if (rank==0) {
			printf("=========================================================================\n");
			if (dim==3) {
				printf("\nRunning 3D benchmark on GPU with ranks grid %dx%dx%d\n", dims[0], dims[1], dims[2]);
			} else if(dim==2){
				printf("\nRunning 2D benchmark on GPU with ranks grid %dx%d\n", dims[0], dims[1]);
			} else if(dim==1){
				printf("\nRunning 1D benchmark on GPU with ranks grid %d\n", dims[0]);
			}
			printf("With manual progress (CPU Polling): %s\n", do_progress ? "Yes" : "No");
			if(do_progress)
				printf("Enable progress thread: %s\n", enable_thread ? "Yes" : "No");
			printf("Compute-bound: %s\n", compute_bound ? "Yes" : "No");
			if(!compute_bound) {
				printf("Memory-bound mode: %s\n", memory_mode == MEMORY_MODE_TRIAD ? "Triad" : memory_mode == MEMORY_MODE_COPY ? "Copy" : memory_mode == MEMORY_MODE_SCALE ? "Scale" : "Add");
			}
			printf("============================================================================\n");
			printf("%-20s%-20s%-20s%-20s%-20s%-20s%-20s%-20s\n","Size (Bytes)","Pure Comm(us)","Comp GPU(us)","Actual Ratio %","Requested Ratio %","Overlap Max(us)","Overlap Ratio%","Local mean ± SD");
			fflush(stdout);
		}
	
	MPI_Request *reqs=(MPI_Request*)malloc(2*num_neighbors*sizeof(MPI_Request));
	progress_thread_data_t progress_data;
	if(do_progress&&enable_thread){
			progress_data.do_progress=1;
			progress_data.is_thread=1;
			progress_data.is_gpu=1;
			progress_data.gpu_device=local_rank%device_count;
			start_progress_thread(&progress_data);
	}
	else if(do_progress&&!enable_thread){
		progress_data.do_progress=1;
		progress_data.is_thread=0;
	}
	else if(!do_progress&&!enable_thread){
		progress_data.do_progress=0;
		progress_data.is_thread=0;
	}
    for (size_t local_N=min_bytes;local_N <= max_bytes; local_N *= 2){
        char *send_buffers[6];
        char *recv_buffers[6];
		size_t free_bytes, total_bytes;
		CHECK_GPU_ERROR(gpuMemGetInfo(&free_bytes,&total_bytes));
		if (local_N>free_bytes/12){
			fprintf(stderr,"Rank %d: cannot allocate 12 × %.2f GiB; only %.2f GiB is free\n",rank,(double)local_N / (1024.0 * 1024.0 * 1024.0),(double)free_bytes / (1024.0 * 1024.0 * 1024.0));
        	break;
    	}
		for (int i = 0; i < 6; i++) {
			CHECK_GPU_ERROR(gpuMalloc((void**)&send_buffers[i],local_N));
			CHECK_GPU_ERROR(gpuMalloc((void**)&recv_buffers[i],local_N));
        	CHECK_GPU_ERROR(gpuMemset(send_buffers[i],1,local_N));
			CHECK_GPU_ERROR(gpuMemset(recv_buffers[i],0,local_N));
        }
		for( iter=0;iter<MAX_ITER;iter++){
			CHECK_GPU_ERROR(gpuDeviceSynchronize());
			MPI_Barrier(MPI_COMM_WORLD);
			int req_count=0;

			double init_time=MPI_Wtime();
			post_sendrecv(left,right,front,back,bottom,top,dim,send_buffers,recv_buffers,reqs,&req_count,local_N);	
            if(do_progress&&enable_thread){
				post_progress_thread_requests(&progress_data, reqs, req_count);
				wait_progress_thread(&progress_data);
			}
			else{
				MPI_Waitall(req_count,reqs,MPI_STATUSES_IGNORE);
			}	

            if(iter>=SKIP) {
                t_pure_total += MPI_Wtime()-init_time;
            }
            		
        }
        t_pure_total = 1e6 * t_pure_total/(MAX_ITER-SKIP);		
		for (iter = 0; iter < MAX_ITER; iter++) {
			CHECK_GPU_ERROR(gpuDeviceSynchronize());
            int req_count=0;
			MPI_Barrier(MPI_COMM_WORLD);

			if (iter<MAX_ITER-1){
				gpuRangePush("OVERLAP_MEASUREMENT");
			}
            double init_time = MPI_Wtime();
            post_sendrecv(left,right,front,back,bottom,top,dim,send_buffers,recv_buffers,reqs,&req_count,local_N);
            if(do_progress&&enable_thread){
				post_progress_thread_requests(&progress_data, reqs, req_count);
			}
			else{
				progress_data.requests = reqs;
    			progress_data.num_requests = req_count;
			}
            double targetComputeTime = (compToPureCommRatio/100.0)*t_pure_total;
            t_comp = compute_on_gpu(d_a,stream,grid,block,VECTOR_DIM_COMP,targetComputeTime,measured_unit_us,gpu_inner_iters,max_elems,mem_cal,compute_bound,memory_mode,&progress_data);
			if(do_progress&&enable_thread){
				wait_progress_thread(&progress_data);
			}
			else{
            	MPI_Waitall(req_count,reqs,MPI_STATUSES_IGNORE);
			}
            t_ovrl=MPI_Wtime()-init_time;
			
			if (iter<MAX_ITER-1){
				gpuRangePop();
			}
        	if(iter>=SKIP){
                t_comp_total += t_comp;
                t_ovrl_total += t_ovrl;
            }
        }

        t_comp_total = (t_comp_total)/(MAX_ITER-SKIP);
        t_ovrl_total= (1e6*t_ovrl_total)/(MAX_ITER-SKIP);
		
		overlap_local= 100.0 * fmax(0.0,fmin(1.0,(t_pure_total+t_comp_total-t_ovrl_total)/fmin(t_pure_total, t_comp_total)));
		overlap_sq=overlap_local*overlap_local;
		
		MPI_Allreduce(&overlap_local,&overlap_global,1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
		MPI_Allreduce(&overlap_sq, &overlap_sq_global,1, MPI_DOUBLE, MPI_SUM,MPI_COMM_WORLD);

		local_maxloc.value=t_ovrl_total;
		local_maxloc.rank =rank;
		MPI_Allreduce(&local_maxloc,&global_maxloc,1,MPI_DOUBLE_INT,MPI_MAXLOC,MPI_COMM_WORLD);
		int critical_rank=global_maxloc.rank;
		double critical_times[3];
		if(rank==critical_rank) {
    		critical_times[0]=t_pure_total;
   			critical_times[1]=t_comp_total;
    		critical_times[2]=t_ovrl_total;
		}

		MPI_Bcast(critical_times,3,MPI_DOUBLE,critical_rank,MPI_COMM_WORLD);

		double t_pure_reported=critical_times[0];
		double t_comp_reported=critical_times[1];
		double t_ovrl_reported=critical_times[2];

		//MPI_Allreduce(&t_comp_total, &t_compute_global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
		//MPI_Allreduce(&t_ovrl_total, &t_ovrl_global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
		//MPI_Allreduce(&t_pure_total, &t_pure_global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

        if(rank == 0) {
			double actualRatio=100.0*(t_comp_reported/t_pure_reported);
			overlap= 100.0 * fmax(0.0,fmin(1.0,(t_pure_reported+t_comp_reported-t_ovrl_reported)/fmin(t_pure_reported, t_comp_reported)));
            double overlap_avr=overlap_global/size;
			double overlap_std = sqrt(fmax(0.0,overlap_sq_global/size-overlap_avr*overlap_avr));
			printf("%-20zu%-20.3f%-20.3f%-20.3f%-20d%-20.3f%-20.3f%-10.3f ± %-8.3f\n",local_N, t_pure_reported, t_comp_reported,actualRatio,compToPureCommRatio, t_ovrl_reported, overlap,overlap_avr,overlap_std);
        }
		t_comp_total=0;
		t_ovrl_total=0;
		t_pure_total=0;
		//t_pure_global=0;
		//t_compute_global=0;
		//t_ovrl_global=0;

        for (int i = 0; i < 6; i++) {
        	CHECK_GPU_ERROR(gpuFree(send_buffers[i]));
        	CHECK_GPU_ERROR(gpuFree(recv_buffers[i]));
        }
	}
	CHECK_GPU_ERROR(gpuStreamDestroy(stream));
	if(do_progress&&enable_thread)
		terminate_progress_thread(&progress_data);

    free(reqs);
	free_vector();
	return 0;
}

#endif
