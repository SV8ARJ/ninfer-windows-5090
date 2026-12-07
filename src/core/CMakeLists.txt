add_library(ninfer_cpu SHARED
  cpu/system.cpp
  cpu/task_pool.cpp
)
ninfer_internal_includes(ninfer_cpu)
target_link_libraries(ninfer_cpu PRIVATE ninfer::hwloc Threads::Threads)

if(NINFER_TARGET STREQUAL "rtx5090")
  target_sources(ninfer_cpu PRIVATE cpu/x86.cpp)
  add_library(ninfer_cpu_executor SHARED cpu/executor.cpp)
  ninfer_internal_includes(ninfer_cpu_executor)
  target_link_libraries(ninfer_cpu_executor PUBLIC ninfer_cpu)
endif()

if(WIN32)
  set(ninfer_read_queue io/read_queue_windows.cpp)
else()
  set(ninfer_read_queue io/read_queue.cpp)
endif()

add_library(ninfer_core SHARED
  arena.cpp
  buffer.cpp
  buffer.cu
  memory.cpp
  transfer.cpp
  transfer.cu
  device.cu
  device_memory.cpp
  dtype.cpp
  nf4.cpp
  io/file.cpp
  ${ninfer_read_queue}
  gdn_replay_records.cpp
  kda_replay_records.cpp
  cyclic_kv_cache.cpp
  context_pool.cpp
  paged_kv_cache.cpp
  paged_kv_geometry.cpp
  linear_attention_state.cpp
  state_image.cpp
  layout.cpp
  tensor.cpp
  weight_view.cpp
  weight_bank.cpp
  expert_cache.cpp
  decode_graph.cpp
  decode_graph.cu
)
ninfer_internal_includes(ninfer_core)
ninfer_cuda_library(ninfer_core)
target_link_libraries(ninfer_core PUBLIC ninfer_cpu CUDA::cudart CUDA::nvtx3 Threads::Threads)
if(NOT WIN32)
  target_link_libraries(ninfer_core PRIVATE PkgConfig::URING)
endif()
