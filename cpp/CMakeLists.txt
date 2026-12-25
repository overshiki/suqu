cmake_minimum_required(VERSION 3.14)
project(suqu_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(Threads REQUIRED)

add_library(suqu_numerics STATIC src/engine.cpp)
target_include_directories(suqu_numerics PUBLIC include)
target_link_libraries(suqu_numerics PUBLIC Eigen3::Eigen Threads::Threads)

add_executable(suqu_engine src/main.cpp)
target_link_libraries(suqu_engine PRIVATE suqu_numerics)
target_link_options(suqu_engine PRIVATE -static-libstdc++)

option(SUQU_ENABLE_CUDA "Build the CUDA engine backend (suqu_engine_cuda)" OFF)
if(SUQU_ENABLE_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
      set(CMAKE_CUDA_ARCHITECTURES native)
    else()
      set(CMAKE_CUDA_ARCHITECTURES 75)
    endif()
  endif()

  add_library(suqu_cuda_numerics STATIC
    cuda/engine_cuda.cpp
    cuda/kernels.cu)
  target_include_directories(suqu_cuda_numerics PUBLIC include cuda)
  target_link_libraries(suqu_cuda_numerics PUBLIC
    suqu_numerics
    CUDA::cudart
    CUDA::cublas
    CUDA::cusolver)

  add_executable(suqu_engine_cuda cuda/main_cuda.cpp)
  target_link_libraries(suqu_engine_cuda PRIVATE suqu_cuda_numerics)
  target_link_options(suqu_engine_cuda PRIVATE -static-libstdc++)
endif()

include(CTest)
if(BUILD_TESTING)
  add_executable(suqu_test_eigensolver tests/test_eigensolver.cpp)
  target_link_libraries(suqu_test_eigensolver PRIVATE suqu_numerics)
  target_link_options(suqu_test_eigensolver PRIVATE -static-libstdc++)
  set(SUQU_P2_FIXTURE ${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures/p2_spectrum.json
      CACHE FILEPATH "Independent SciPy spectrum fixtures")
  if(NOT EXISTS ${SUQU_P2_FIXTURE})
    message(FATAL_ERROR "Missing complex spectrum fixture: ${SUQU_P2_FIXTURE}")
  endif()
  configure_file(${SUQU_P2_FIXTURE} ${CMAKE_CURRENT_BINARY_DIR}/p2_spectrum.json COPYONLY)
  add_test(
    NAME complex_hermitian_eigensolver
    COMMAND suqu_test_eigensolver ${CMAKE_CURRENT_BINARY_DIR}/p2_spectrum.json
  )

  add_executable(suqu_test_static_operations tests/test_static_operations.cpp)
  target_link_libraries(suqu_test_static_operations PRIVATE suqu_numerics)
  target_link_options(suqu_test_static_operations PRIVATE -static-libstdc++)
  set(SUQU_P2_STATIC_FIXTURE ${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures/p2_static.json
      CACHE FILEPATH "Independent NumPy static-operation fixtures")
  if(NOT EXISTS ${SUQU_P2_STATIC_FIXTURE})
    message(FATAL_ERROR "Missing static-operation fixture: ${SUQU_P2_STATIC_FIXTURE}")
  endif()
  configure_file(${SUQU_P2_STATIC_FIXTURE} ${CMAKE_CURRENT_BINARY_DIR}/p2_static.json COPYONLY)
  add_test(
    NAME static_ir_operations
    COMMAND suqu_test_static_operations ${CMAKE_CURRENT_BINARY_DIR}/p2_static.json
  )

  add_executable(suqu_test_program tests/test_program.cpp)
  target_link_libraries(suqu_test_program PRIVATE suqu_numerics)
  target_link_options(suqu_test_program PRIVATE -static-libstdc++)
  add_test(NAME store_result_and_program_validation COMMAND suqu_test_program)

  add_executable(suqu_test_performance tests/test_performance.cpp)
  target_link_libraries(suqu_test_performance PRIVATE suqu_numerics)
  target_link_options(suqu_test_performance PRIVATE -static-libstdc++)
  add_test(NAME sparse_operator_performance COMMAND suqu_test_performance)
  set_tests_properties(sparse_operator_performance PROPERTIES TIMEOUT 120)

  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    add_test(
      NAME spectrum_json_cli
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_spectrum_cli.py
              $<TARGET_FILE:suqu_engine> ${CMAKE_CURRENT_BINARY_DIR}/p2_spectrum.json
    )
    add_test(
      NAME static_operations_json_cli
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_static_cli.py
              $<TARGET_FILE:suqu_engine> ${CMAKE_CURRENT_BINARY_DIR}/p2_static.json
    )
    find_program(SUQU_COMPILER_EXECUTABLE NAMES suquc suquc.exe
      HINTS ${CMAKE_CURRENT_SOURCE_DIR}/../_build/default/suqu/bin)
    if(SUQU_COMPILER_EXECUTABLE)
      set(SUQU_P1_FIXTURE ${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures/p1_circuit.json
          CACHE FILEPATH "Independent NumPy/SciPy circuit fixtures")
      configure_file(${SUQU_P1_FIXTURE} ${CMAKE_CURRENT_BINARY_DIR}/p1_circuit.json COPYONLY)
      add_test(
        NAME compiler_to_engine_integration
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_compiler_integration.py
                ${SUQU_COMPILER_EXECUTABLE} $<TARGET_FILE:suqu_engine>
                ${CMAKE_CURRENT_BINARY_DIR}/p1_circuit.json
      )
      find_program(DUNE_EXECUTABLE dune)
      if(DUNE_EXECUTABLE)
        set(SUQU_DIRECT_HAMILTONIAN_IR ${CMAKE_CURRENT_BINARY_DIR}/p3_direct_hamiltonian.ir.json)
        add_custom_command(
          OUTPUT ${SUQU_DIRECT_HAMILTONIAN_IR}
          COMMAND ${DUNE_EXECUTABLE} build --root ${CMAKE_CURRENT_SOURCE_DIR}/..
                  tests/emit_hamiltonian_fixture.exe
          COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/../_build/default/tests/emit_hamiltonian_fixture.exe
                  ${SUQU_DIRECT_HAMILTONIAN_IR}
          DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/../tests/emit_hamiltonian_fixture.ml
                  ${CMAKE_CURRENT_SOURCE_DIR}/../suqu/lib/hamiltonian.ml
          COMMENT "Emitting direct Eigen-Hamiltonian IR fixture"
        )
        add_custom_target(suqu_direct_hamiltonian_fixture ALL DEPENDS ${SUQU_DIRECT_HAMILTONIAN_IR})
        add_test(
          NAME eigen_hamiltonian_matrices
          COMMAND ${Python3_EXECUTABLE}
                  ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_hamiltonian_integration.py
                  ${SUQU_COMPILER_EXECUTABLE} $<TARGET_FILE:suqu_engine>
                  ${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures/p3_hamiltonian.json
                  --direct-ir ${SUQU_DIRECT_HAMILTONIAN_IR}
        )
      endif()
      add_test(
        NAME parameterized_rebuild_parity
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_parameterized_rebuild.py
                ${SUQU_COMPILER_EXECUTABLE} $<TARGET_FILE:suqu_engine>
                ${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures/p3_parameterized.json
      )
      add_test(
        NAME multi_qubit_coupler_parity
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_multi_qubit.py
                ${SUQU_COMPILER_EXECUTABLE} $<TARGET_FILE:suqu_engine>
                ${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures/p4_multi.json
      )
      add_test(
        NAME closed_system_dynamics
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_dynamics.py
                $<TARGET_FILE:suqu_engine>
                ${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures/p5_dynamics.json
      )
      set_tests_properties(closed_system_dynamics PROPERTIES TIMEOUT 120)
      set_tests_properties(closed_system_dynamics PROPERTIES
        ENVIRONMENT "SUQU_CPU_THREADS=4")
      add_test(
        NAME fixture_provenance_audit
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/audit_fixtures.py --selftest
      )
      add_test(
        NAME trusted_fixture_reproducibility
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/audit_fixtures.py
      )
      set_tests_properties(fixture_provenance_audit trusted_fixture_reproducibility
        PROPERTIES TIMEOUT 300)
      add_test(
        NAME performance_regression
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_performance_regression.py
                ${SUQU_COMPILER_EXECUTABLE} $<TARGET_FILE:suqu_engine>
      )
      set_tests_properties(performance_regression PROPERTIES TIMEOUT 180)
      add_test(
        NAME public_workflow_sweep
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_p7_workflow.py
                ${SUQU_COMPILER_EXECUTABLE} $<TARGET_FILE:suqu_engine>
      )
      set_tests_properties(public_workflow_sweep PROPERTIES TIMEOUT 300)
      add_test(
        NAME lindblad_open_system
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_lindblad.py
                $<TARGET_FILE:suqu_engine>
                ${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures/p6_lindblad.json
      )
      set_tests_properties(lindblad_open_system PROPERTIES TIMEOUT 120)
      set_tests_properties(lindblad_open_system PROPERTIES
        ENVIRONMENT "SUQU_CPU_THREADS=4")
      add_test(
        NAME gate_fidelity_parity
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gate_fidelity.py
                $<TARGET_FILE:suqu_engine>
                ${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures/p5_gate.json
      )
      set_tests_properties(gate_fidelity_parity PROPERTIES TIMEOUT 120)
      set_tests_properties(gate_fidelity_parity PROPERTIES
        ENVIRONMENT "SUQU_CPU_THREADS=4")
      add_test(
        NAME driven_evolution_loop
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_driven_evolution.py
                ${SUQU_COMPILER_EXECUTABLE} $<TARGET_FILE:suqu_engine>
      )
      set_tests_properties(driven_evolution_loop PROPERTIES TIMEOUT 120)
      add_test(
        NAME cpu_threads_determinism
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cpu_threads_determinism.py
                ${SUQU_COMPILER_EXECUTABLE} $<TARGET_FILE:suqu_engine>
      )
      set_tests_properties(cpu_threads_determinism PROPERTIES TIMEOUT 120)
      add_test(
        NAME carrier_validation
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_carrier_validation.py
                ${SUQU_COMPILER_EXECUTABLE} $<TARGET_FILE:suqu_engine>
                ${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures/p87_carrier_validation.json
      )
      set_tests_properties(carrier_validation PROPERTIES TIMEOUT 240)
      add_test(
        NAME qcis_validation
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_qcis_validation.py
                ${SUQU_COMPILER_EXECUTABLE} $<TARGET_FILE:suqu_engine>
                ${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures/qcis_v1.json
      )
      set_tests_properties(qcis_validation PROPERTIES TIMEOUT 300)
      add_test(
        NAME ashn_lowering_validation
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ashn_validation.py
                ${SUQU_COMPILER_EXECUTABLE} $<TARGET_FILE:suqu_engine>
                ${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures/p110_ashn_lowering.json
      )
      set_tests_properties(ashn_lowering_validation PROPERTIES TIMEOUT 300)
      add_test(
        NAME multi_qubit_coupler_flux_sweep
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_multi_flux_sweep.py
                ${SUQU_COMPILER_EXECUTABLE} $<TARGET_FILE:suqu_engine>
                ${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures/p4_multi_flux_sweep.json
      )
      # Dense 1331x1331 workspace matrices make each rebuild O(10^2)s; allow a
      # generous timeout. Sparse/scalable representations are the P4 follow-up.
      set_tests_properties(multi_qubit_coupler_flux_sweep PROPERTIES TIMEOUT 900)
      add_test(
        NAME transmon_spectrum_parity
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_transmon_spectrum.py
                ${SUQU_COMPILER_EXECUTABLE} $<TARGET_FILE:suqu_engine>
                ${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures/p3_spectrum.json
      )
      add_test(
        NAME compiler_static_regression
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_compiler_static_regression.py
                ${SUQU_COMPILER_EXECUTABLE} $<TARGET_FILE:suqu_engine>
                ${CMAKE_CURRENT_SOURCE_DIR}/../glue/run_suqu.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures/p2_regression.json
      )
      add_test(
        NAME structured_glue_pipeline
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../glue/test_run_suqu.py
                ${SUQU_COMPILER_EXECUTABLE} $<TARGET_FILE:suqu_engine>
                ${CMAKE_CURRENT_SOURCE_DIR}/../examples/single_qubit.json
                --glue ${CMAKE_CURRENT_SOURCE_DIR}/../glue/run_suqu.py
      )
      if(SUQU_ENABLE_CUDA)
        add_test(
          NAME cuda_engine_parity
          COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/cuda/test_cuda_engine.py
                  $<TARGET_FILE:suqu_engine_cuda>
                  ${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures/p6_lindblad.json
          )
        set_tests_properties(cuda_engine_parity PROPERTIES TIMEOUT 300)
        add_test(
          NAME cuda_parallel_batch
          COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/cuda/test_cuda_batch.py
                  $<TARGET_FILE:suqu_engine_cuda> ${SUQU_COMPILER_EXECUTABLE}
          )
        set_tests_properties(cuda_parallel_batch PROPERTIES TIMEOUT 300)
        add_test(
          NAME cuda_multi_device_determinism
          COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/cuda/test_cuda_multi_device.py
                  $<TARGET_FILE:suqu_engine_cuda>
        )
        set_tests_properties(cuda_multi_device_determinism PROPERTIES TIMEOUT 300)
        add_test(
          NAME cuda_closed_system_dynamics
          COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_dynamics.py
                  $<TARGET_FILE:suqu_engine_cuda>
                  ${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures/p5_dynamics.json
        )
        set_tests_properties(cuda_closed_system_dynamics PROPERTIES TIMEOUT 120)
        add_test(
          NAME cuda_lindblad_open_system
          COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_lindblad.py
                  $<TARGET_FILE:suqu_engine_cuda>
                  ${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures/p6_lindblad.json
        )
        set_tests_properties(cuda_lindblad_open_system PROPERTIES TIMEOUT 120)
        add_test(
          NAME cuda_gate_fidelity_parity
          COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gate_fidelity.py
                  $<TARGET_FILE:suqu_engine_cuda>
                  ${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures/p5_gate.json
        )
        set_tests_properties(cuda_gate_fidelity_parity PROPERTIES TIMEOUT 120)
        add_test(
          NAME cuda_transmon_spectrum_parity
          COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_transmon_spectrum.py
                  ${SUQU_COMPILER_EXECUTABLE} $<TARGET_FILE:suqu_engine_cuda>
                  ${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures/p3_spectrum.json
        )
        add_test(
          NAME cuda_multi_qubit_coupler_parity
          COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_multi_qubit.py
                  ${SUQU_COMPILER_EXECUTABLE} $<TARGET_FILE:suqu_engine_cuda>
                  ${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures/p4_multi.json
        )
        set_tests_properties(cuda_multi_qubit_coupler_parity PROPERTIES TIMEOUT 120)
        add_test(
          NAME cuda_driven_evolution_loop
          COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_driven_evolution.py
                  ${SUQU_COMPILER_EXECUTABLE} $<TARGET_FILE:suqu_engine_cuda>
        )
        set_tests_properties(cuda_driven_evolution_loop PROPERTIES TIMEOUT 120)
        add_test(
          NAME cuda_carrier_validation
          COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_carrier_validation.py
                  ${SUQU_COMPILER_EXECUTABLE} $<TARGET_FILE:suqu_engine_cuda>
                  ${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures/p87_carrier_validation.json
        )
        set_tests_properties(cuda_carrier_validation PROPERTIES TIMEOUT 240)
        add_test(
          NAME cuda_qcis_validation
          COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_qcis_validation.py
                  ${SUQU_COMPILER_EXECUTABLE} $<TARGET_FILE:suqu_engine_cuda>
                  ${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures/qcis_v1.json
        )
        set_tests_properties(cuda_qcis_validation PROPERTIES TIMEOUT 300)
        add_test(
          NAME cuda_ashn_lowering_validation
          COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ashn_validation.py
                  ${SUQU_COMPILER_EXECUTABLE} $<TARGET_FILE:suqu_engine_cuda>
                  ${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures/p110_ashn_lowering.json
        )
        set_tests_properties(cuda_ashn_lowering_validation PROPERTIES TIMEOUT 600)
        add_test(
          NAME cuda_public_workflow_sweep
          COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_p7_workflow.py
                  ${SUQU_COMPILER_EXECUTABLE} $<TARGET_FILE:suqu_engine_cuda>
        )
        set_tests_properties(cuda_public_workflow_sweep PROPERTIES TIMEOUT 300)
      endif()
    else()
      message(STATUS "suquc not found: compiler integration test is available through dune test")
    endif()
  else()
    message(STATUS "Python3 not found: optional JSON CLI integration tests are disabled")
  endif()
endif()
