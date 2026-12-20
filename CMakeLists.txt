cmake_minimum_required(VERSION 3.21)
cmake_policy(SET CMP0104 NEW)

project(MPI-COMMUNICATION-COMPUTATION-BENCHMARK LANGUAGES C CXX)

option(ENABLE_CUDA "Enable CUDA support" ON)
option(ENABLE_HIP "Enable AMD HIP support (takes precedence over CUDA)" OFF)

find_package(MPI REQUIRED)
find_package(Threads REQUIRED)

set(HAVE_CUDA 0)
set(HAVE_HIP 0)
set(CCOB_LEGACY_ROCTX 0)
set(PROJECT_ROOT ${CMAKE_CURRENT_SOURCE_DIR})

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_ROOT}/bin)

set(CCOB_SOURCES src/ccob.c src/compute_cpu.c)

if(ENABLE_HIP)
    if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
        set(CMAKE_HIP_ARCHITECTURES gfx90a gfx942)
    endif()

    enable_language(HIP)
    find_package(hip REQUIRED)
    set(HAVE_HIP 1)

    # roctx ranges: rocprofiler-sdk on current ROCm, roctracer on older releases
    find_package(rocprofiler-sdk-roctx QUIET)
    if(rocprofiler-sdk-roctx_FOUND)
        set(ROCTX_LIBRARY rocprofiler-sdk-roctx::rocprofiler-sdk-roctx)
    else()
        find_library(ROCTX_LIBRARY roctx64 HINTS ${hip_LIB_INSTALL_DIR} /opt/rocm/lib REQUIRED)
        set(CCOB_LEGACY_ROCTX 1)
    endif()

    message(STATUS "HIP found: ${hip_VERSION}")
    message(STATUS "HIP compiler: ${CMAKE_HIP_COMPILER}")
    message(STATUS "HIP architectures: ${CMAKE_HIP_ARCHITECTURES}")

    list(APPEND CCOB_SOURCES src/compute_gpu.cu)
    set_source_files_properties(src/ccob.c src/compute_gpu.cu PROPERTIES LANGUAGE HIP)
elseif(ENABLE_CUDA)
    find_package(CUDAToolkit QUIET)

    if(CUDAToolkit_FOUND)
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES 75 80 90)
        endif()
        
        enable_language(CUDA)
        set(HAVE_CUDA 1)

        add_library(cuda_memcpy_trace SHARED src/cuda_memcpy_trace.cpp)
        target_include_directories(cuda_memcpy_trace PRIVATE ${CUDAToolkit_INCLUDE_DIRS})

        target_link_libraries(cuda_memcpy_trace PRIVATE dl)

        set_target_properties(cuda_memcpy_trace PROPERTIES
            POSITION_INDEPENDENT_CODE ON
            LIBRARY_OUTPUT_DIRECTORY ${PROJECT_ROOT}/lib
            RUNTIME_OUTPUT_DIRECTORY ${PROJECT_ROOT}/lib
            ARCHIVE_OUTPUT_DIRECTORY ${PROJECT_ROOT}/lib
        )

        set(CMAKE_CUDA_HOST_COMPILER /usr/bin/g++ CACHE FILEPATH "CUDA host compiler")
	    
	
	    #set(CMAKE_CUDA_ARCHITECTURES 80)

	    #set(CMAKE_CUDA_ARCHITECTURES 90)
        

        message(STATUS "CUDA found: ${CUDAToolkit_VERSION}")
        message(STATUS "CUDA compiler: ${CMAKE_CUDA_COMPILER}")

	list(APPEND CCOB_SOURCES src/compute_gpu.cu)

        set_source_files_properties(src/ccob.c PROPERTIES LANGUAGE CUDA)
    else()
        message(STATUS "CUDA not found, GPU support disabled")
    endif()
else()
    message(STATUS "GPU support disabled (-DENABLE_CUDA=OFF)")
endif()

add_library(ccob STATIC ${CCOB_SOURCES})

target_include_directories(ccob PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

target_compile_definitions(ccob PUBLIC
    HAVE_CUDA=${HAVE_CUDA}
    HAVE_HIP=${HAVE_HIP}
    CCOB_LEGACY_ROCTX=${CCOB_LEGACY_ROCTX}
)

target_link_libraries(ccob PUBLIC
    MPI::MPI_C
    Threads::Threads
    m
)

target_compile_options(ccob PRIVATE
    $<$<COMPILE_LANGUAGE:C>:-O3 -Wall -Wextra -Wno-unused-parameter -fPIC>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:--compiler-options=-fPIC>
    $<$<COMPILE_LANGUAGE:HIP>:-O3 -fPIC>
)

if(HAVE_CUDA)
    target_link_libraries(ccob PUBLIC CUDA::cudart)

    set_target_properties(ccob PROPERTIES
        CUDA_STANDARD 11
        CUDA_STANDARD_REQUIRED ON
        CUDA_SEPARABLE_COMPILATION ON
        POSITION_INDEPENDENT_CODE ON
    )
else()
    target_compile_features(ccob PUBLIC c_std_11)
endif()

if(HAVE_HIP)
    # hip::host, not hip::device: the latter adds HIP flags to the plain C files
    target_link_libraries(ccob PUBLIC hip::host ${ROCTX_LIBRARY})
endif()

add_executable(overlapX src/main/main.c )

target_link_libraries(overlapX PRIVATE ccob )
if(HAVE_CUDA)
    set_target_properties(overlapX PROPERTIES
        LINKER_LANGUAGE CUDA
    )
elseif(HAVE_HIP)
    set_target_properties(overlapX PROPERTIES
        LINKER_LANGUAGE HIP
    )
endif()



#install(TARGETS ccob    ARCHIVE DESTINATION lib)

#install(TARGETS test    RUNTIME DESTINATION bin)
