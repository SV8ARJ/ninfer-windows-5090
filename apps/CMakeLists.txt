add_executable(ninfer cli/main.cpp)
ninfer_internal_includes(ninfer)
target_link_libraries(ninfer PRIVATE
  ninfer_engine
  ninfer_product_config
  ninfer_product_logging
  ninfer_product_prompt_input)

if(NINFER_ENABLE_DISTRIBUTED)
  add_executable(ninfer-worker worker/main.cpp)
  ninfer_internal_includes(ninfer-worker)
  target_link_libraries(ninfer-worker PRIVATE ninfer_engine ninfer_runtime_distributed)
endif()

add_executable(ninfer-serve serve/main.cpp)
ninfer_internal_includes(ninfer-serve)
target_link_libraries(ninfer-serve PRIVATE ninfer_serve ninfer_product_logging)

add_executable(ninfer-perplexity
  perplexity/main.cpp
  perplexity/options.cpp
  perplexity/report.cpp
  perplexity/corpus.cpp
  perplexity/evaluation.cpp)
ninfer_internal_includes(ninfer-perplexity)
target_link_libraries(ninfer-perplexity PRIVATE
  ninfer_engine ninfer_product_config ninfer_product_logging ninfer::json)

if(WIN32)
  enable_language(RC)
  set(NINFER_DEPLOYMENT_VERSION "NINF-Q4-ARJ-001" CACHE STRING "Windows deployment version")
  if(NOT NINFER_DEPLOYMENT_VERSION MATCHES "^NINF-Q4-ARJ-([0-9][0-9][0-9])$")
    message(FATAL_ERROR "NINFER_DEPLOYMENT_VERSION must have the form NINF-Q4-ARJ-NNN")
  endif()
  string(REGEX REPLACE "^0+" "" ninfer_deployment_revision "${CMAKE_MATCH_1}")
  if(ninfer_deployment_revision STREQUAL "")
    set(ninfer_deployment_revision 0)
  endif()
  configure_file(deployment_version.rc.in deployment_version.rc @ONLY)
  foreach(app IN ITEMS ninfer ninfer-serve ninfer-perplexity)
    target_sources(${app} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/deployment_version.rc")
    target_compile_definitions(${app} PRIVATE
      "NINFER_DEPLOYMENT_VERSION=\"${NINFER_DEPLOYMENT_VERSION}\"")
  endforeach()
endif()
