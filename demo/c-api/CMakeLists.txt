cmake_minimum_required(VERSION 3.18)
project(xgboost-c-examples)

# Check that the array interface preserves pointer and shape widths on each platform.
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC)
  add_compile_options(-Wformat -Werror=format)
endif()

add_subdirectory(basic)
add_subdirectory(external-memory)
add_subdirectory(inference)

enable_testing()
add_test(
  NAME test_xgboost_demo_c_basic
  COMMAND api-demo
  WORKING_DIRECTORY ${xgboost-c-examples_BINARY_DIR}
)
add_test(
  NAME test_xgboost_demo_c_external_memory
  COMMAND external-memory-demo
  WORKING_DIRECTORY ${xgboost-c-examples_BINARY_DIR}
)
add_test(
  NAME test_xgboost_demo_c_inference
  COMMAND inference-demo
  WORKING_DIRECTORY ${xgboost-c-examples_BINARY_DIR}
)
