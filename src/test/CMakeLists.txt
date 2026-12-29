# Copyright (c) 1998 Lawrence Livermore National Security, LLC and other
# HYPRE Project Developers. See the top-level COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

# Run regression scripts beside their fixtures in the build tree so independent
# builds never write test output into the source tree.
function(hypre_copy_test_files dst_dir)
  set(src_dir "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
  if(src_dir STREQUAL dst_dir)
    return()
  endif()

  set(test_files runtest.sh runcheck.sh checktest.sh cleantest.sh)
  foreach(dir TEST_ij TEST_struct TEST_sstruct TEST_unit)
    file(GLOB_RECURSE files RELATIVE "${src_dir}" "${src_dir}/${dir}/*")
    list(FILTER files EXCLUDE REGEX "\\.(err|out)[^/]*$")
    list(APPEND test_files ${files})
  endforeach()

  foreach(file IN LISTS test_files)
    get_filename_component(parent "${dst_dir}/${file}" DIRECTORY)
    file(MAKE_DIRECTORY "${parent}")
    file(COPY_FILE "${src_dir}/${file}" "${dst_dir}/${file}" ONLY_IF_DIFFERENT)
  endforeach()
endfunction()

# CTest and the test targets rerun this file in script mode to pick up edits
# without reconfiguring, including changes that preserve timestamps.
if(CMAKE_SCRIPT_MODE_FILE)
  if(NOT DST_DIR)
    message(FATAL_ERROR "Test file refresh requires DST_DIR")
  endif()
  hypre_copy_test_files("${DST_DIR}")
  return()
endif()

hypre_copy_test_files("${CMAKE_CURRENT_BINARY_DIR}")
set(HYPRE_COPY_TEST_FILES
  ${CMAKE_COMMAND} "-DDST_DIR=${CMAKE_CURRENT_BINARY_DIR}" -P "${CMAKE_CURRENT_LIST_FILE}"
)

add_definitions (-DHYPRE_TIMING)

if (MSVC)
  add_definitions(-D_CRT_SECURE_NO_WARNINGS)
endif ()

# Set default tolerance if not defined
if(NOT DEFINED HYPRE_CHECK_TOL)
  set(HYPRE_CHECK_TOL 1.0e-6)
endif()

# Define list of executables
set(TEST_SRCS
  ij.c
  ij_mm.c
  sstruct.c
  struct.c
  structmat.c
  ams_driver.c
  struct_migrate.c
  ij_assembly.c
  unit/test_csr_overlap.c
  unit/test_matrix_stats.c
)

# Collect targets derived from source file names
set(HYPRE_TEST_DRIVER_TARGETS)
foreach(src_file ${TEST_SRCS})
  get_filename_component(exec_name ${src_file} NAME_WE)
  list(APPEND HYPRE_TEST_DRIVER_TARGETS ${exec_name})
endforeach()
list(APPEND HYPRE_TEST_DRIVER_TARGETS sstructmat)

# Mixed precision test executables (only built when mixed precision is enabled)
if(HYPRE_ENABLE_MIXED_PRECISION)
  set(MP_TEST_SRCS
    ij_mp.c
    struct_mp.c
  )
  add_hypre_executables("${MP_TEST_SRCS}")

  foreach(src_file ${MP_TEST_SRCS})
    get_filename_component(exec_name ${src_file} NAME_WE)
    list(APPEND HYPRE_TEST_DRIVER_TARGETS ${exec_name})
  endforeach()
endif()

# Build each executable
add_hypre_executables("${TEST_SRCS}")

# Special treatment for sstructmat as it depends on sstruct_helpers (not an executable)
add_hypre_executable("sstructmat.c" "sstruct_helpers.c")

# Ensure test executables land in hypre's build test directory
set_target_properties(${HYPRE_TEST_DRIVER_TARGETS} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/test)

# Install test drivers in ${CMAKE_INSTALL_PREFIX}/bin when tests are enabled
install(TARGETS ${HYPRE_TEST_DRIVER_TARGETS} RUNTIME DESTINATION bin)

# Copy test input files
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/TEST_sstruct/sstruct.in.default
               ${CMAKE_CURRENT_BINARY_DIR}/sstruct.in.default COPYONLY)

# Add check target
find_program(BASH_PROGRAM bash)

# Allow duplicate custom targets to handle collision with dependencies (e.g., Umpire)
set_property(GLOBAL PROPERTY ALLOW_DUPLICATE_CUSTOM_TARGETS TRUE)

# Define HYPRE's check target (this will override any existing check target)
if (HYPRE_ENABLE_MPI)
  add_custom_target(check
    COMMAND ${CMAKE_COMMAND} -E echo "Checking the library..."
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1 $<TARGET_FILE:ij> 2> ij.err
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1 $<TARGET_FILE:struct> 2> struct.err
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1 $<TARGET_FILE:sstruct> 2> sstruct.err
    COMMAND ${CMAKE_COMMAND} -E echo "Test error files:"
    COMMAND ${CMAKE_COMMAND} -E cat ij.err struct.err sstruct.err
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ij struct sstruct
    COMMENT "Running basic library check"
    VERBATIM
  )
else ()
  add_custom_target(check
    COMMAND ${CMAKE_COMMAND} -E echo "Checking the library..."
    COMMAND $<TARGET_FILE:ij> 2> ij.err
    COMMAND $<TARGET_FILE:struct> 2> struct.err
    COMMAND $<TARGET_FILE:sstruct> 2> sstruct.err
    COMMAND ${CMAKE_COMMAND} -E echo "Test error files:"
    COMMAND ${CMAKE_COMMAND} -E cat ij.err struct.err sstruct.err
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ij struct sstruct
    COMMENT "Running basic library check"
    VERBATIM
  )
endif ()

# Add checkpar target for parallel testing
add_custom_target(checkpar
  COMMAND ${HYPRE_COPY_TEST_FILES}
  COMMAND ${CMAKE_COMMAND} -E echo "Checking the library..."

  COMMAND ${CMAKE_COMMAND} -E echo_append "Testing IJ... "
  COMMAND ${BASH_PROGRAM} ${CMAKE_CURRENT_BINARY_DIR}/runtest.sh
          -atol ${HYPRE_CHECK_TOL}
          -mpi "${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG}"
          ${CMAKE_CURRENT_BINARY_DIR}/TEST_ij/solvers.sh
  COMMAND ${BASH_PROGRAM} ${CMAKE_CURRENT_BINARY_DIR}/checktest.sh
  COMMAND ${BASH_PROGRAM} ${CMAKE_CURRENT_BINARY_DIR}/cleantest.sh
  COMMAND echo ""

  COMMAND ${CMAKE_COMMAND} -E echo_append "Testing Struct... "
  COMMAND ${BASH_PROGRAM} ${CMAKE_CURRENT_BINARY_DIR}/runtest.sh
          -atol ${HYPRE_CHECK_TOL}
          -mpi "${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG}"
          ${CMAKE_CURRENT_BINARY_DIR}/TEST_struct/solvers.sh
  COMMAND ${BASH_PROGRAM} ${CMAKE_CURRENT_BINARY_DIR}/checktest.sh
  COMMAND ${BASH_PROGRAM} ${CMAKE_CURRENT_BINARY_DIR}/cleantest.sh
  COMMAND echo ""

  COMMAND ${CMAKE_COMMAND} -E echo_append "Testing SStruct... "
  COMMAND ${BASH_PROGRAM} ${CMAKE_CURRENT_BINARY_DIR}/runtest.sh
          -atol ${HYPRE_CHECK_TOL}
          -mpi "${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG}"
          ${CMAKE_CURRENT_BINARY_DIR}/TEST_sstruct/solvers.sh
  COMMAND ${BASH_PROGRAM} ${CMAKE_CURRENT_BINARY_DIR}/checktest.sh
  COMMAND ${BASH_PROGRAM} ${CMAKE_CURRENT_BINARY_DIR}/cleantest.sh
  COMMAND echo ""

  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ij struct sstruct
  COMMENT "Running parallel tests"
  VERBATIM
)

# Add CTest support
if(BUILD_TESTING)
  message(STATUS "Building tests with CTest support")

  # Refresh the copied test files before the regression tests below, since
  # ctest does not run a build.
  add_test(NAME test_copy_files COMMAND ${HYPRE_COPY_TEST_FILES})
  set_tests_properties(test_copy_files PROPERTIES FIXTURES_SETUP hypre_test_files)

  # Legacy checktest/cleantest scan every suite in this workspace. Serialize
  # these four tests so one suite cannot clean another suite's active outputs.
  # IJ tests
  add_test(NAME test_ij_solvers
    COMMAND ${BASH_PROGRAM} -c "\
      ${BASH_PROGRAM} ${CMAKE_CURRENT_BINARY_DIR}/runtest.sh \
        -atol ${HYPRE_CHECK_TOL} \
        -mpi \"${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG}\" \
        ${CMAKE_CURRENT_BINARY_DIR}/TEST_ij/solvers.sh && \
      ${BASH_PROGRAM} ${CMAKE_CURRENT_BINARY_DIR}/checktest.sh && \
      ${BASH_PROGRAM} ${CMAKE_CURRENT_BINARY_DIR}/cleantest.sh"
  )
  set_tests_properties(test_ij_solvers PROPERTIES
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ij
    FAIL_REGULAR_EXPRESSION "Failed"
    RUN_SERIAL TRUE
  )

  # Struct tests
  add_test(NAME test_struct_solvers
    COMMAND ${BASH_PROGRAM} -c "\
      ${BASH_PROGRAM} ${CMAKE_CURRENT_BINARY_DIR}/runtest.sh \
        -atol ${HYPRE_CHECK_TOL} \
        -mpi \"${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG}\" \
        ${CMAKE_CURRENT_BINARY_DIR}/TEST_struct/solvers.sh && \
      ${BASH_PROGRAM} ${CMAKE_CURRENT_BINARY_DIR}/checktest.sh && \
      ${BASH_PROGRAM} ${CMAKE_CURRENT_BINARY_DIR}/cleantest.sh"
  )
  set_tests_properties(test_struct_solvers PROPERTIES
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS struct
    FAIL_REGULAR_EXPRESSION "Failed"
    RUN_SERIAL TRUE
  )

  # SStruct tests
  add_test(NAME test_sstruct_solvers
    COMMAND ${BASH_PROGRAM} -c "\
      ${BASH_PROGRAM} ${CMAKE_CURRENT_BINARY_DIR}/runtest.sh \
        -atol ${HYPRE_CHECK_TOL} \
        -mpi \"${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG}\" \
        ${CMAKE_CURRENT_BINARY_DIR}/TEST_sstruct/solvers.sh && \
      ${BASH_PROGRAM} ${CMAKE_CURRENT_BINARY_DIR}/checktest.sh && \
      ${BASH_PROGRAM} ${CMAKE_CURRENT_BINARY_DIR}/cleantest.sh"
  )
  set_tests_properties(test_sstruct_solvers PROPERTIES
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS sstruct
    FAIL_REGULAR_EXPRESSION "Failed"
    RUN_SERIAL TRUE
  )

  # Unit tests
  add_test(NAME test_unit
    COMMAND ${BASH_PROGRAM} -c "\
      ${BASH_PROGRAM} ${CMAKE_CURRENT_BINARY_DIR}/runtest.sh \
        -atol ${HYPRE_CHECK_TOL} \
        -mpi \"${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG}\" \
        ${CMAKE_CURRENT_BINARY_DIR}/TEST_unit/unit.sh && \
      ${BASH_PROGRAM} ${CMAKE_CURRENT_BINARY_DIR}/checktest.sh && \
      ${BASH_PROGRAM} ${CMAKE_CURRENT_BINARY_DIR}/cleantest.sh"
  )
  set_tests_properties(test_unit PROPERTIES
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS "test_csr_overlap;test_matrix_stats"
    FAIL_REGULAR_EXPRESSION "Failed"
    RUN_SERIAL TRUE
  )
  set_tests_properties(test_ij_solvers test_struct_solvers test_sstruct_solvers test_unit
    PROPERTIES FIXTURES_REQUIRED hypre_test_files)

  # Mixed precision tests
  if(HYPRE_ENABLE_MIXED_PRECISION)
    set(mp_launcher)
    if(HYPRE_ENABLE_MPI)
      set(mp_launcher ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1)
    endif()

    # Long-double solver with a single-precision preconditioner. Exponents with
    # three digits only show up when values are printed with the wrong precision.
    foreach(driver ij_mp struct_mp)
      add_test(NAME test_mixed_precision_${driver}
        COMMAND ${mp_launcher} $<TARGET_FILE:${driver}>
                -n 8 8 8 -solver 1 -solver_precision 2 -pc_precision 0)
      set_tests_properties(test_mixed_precision_${driver} PROPERTIES
        ENVIRONMENT "OMP_NUM_THREADS=1"
        FAIL_REGULAR_EXPRESSION
          "Final Relative Residual Norm = [-+]?(nan|inf);[0-9]e[-+][0-9][0-9][0-9]"
      )
    endforeach()
  endif()
endif()

# Add unit_tests make target for convenience
add_custom_target(unit_tests
  COMMAND ${HYPRE_COPY_TEST_FILES}
  COMMAND ${CMAKE_COMMAND} -E echo "Running unit tests..."
  COMMAND ${BASH_PROGRAM} ${CMAKE_CURRENT_BINARY_DIR}/runtest.sh
          -atol ${HYPRE_CHECK_TOL}
          -mpi "${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG}"
          ${CMAKE_CURRENT_BINARY_DIR}/TEST_unit/unit.sh
  COMMAND ${BASH_PROGRAM} ${CMAKE_CURRENT_BINARY_DIR}/checktest.sh
  COMMAND ${BASH_PROGRAM} ${CMAKE_CURRENT_BINARY_DIR}/cleantest.sh
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS test_csr_overlap test_matrix_stats
  COMMENT "Running unit tests"
  VERBATIM
)

# Optional Fortran-based drivers
if(HYPRE_ENABLE_FORTRAN)
  # Build Fortran wrapper object libraries to be linked into C drivers
  add_library(hypre_fstruct_wrappers OBJECT fstruct_mv.f fstruct_ls.f)
  add_library(hypre_fsstruct_wrappers OBJECT fsstruct_mv.f fsstruct_ls.f)
  add_library(hypre_fparcsr_wrappers OBJECT fparcsr_mv.f fparcsr_ls.f)
  add_library(hypre_fij_wrappers OBJECT fij_mv.f)

  # Common include dirs for mixed-language linking
  foreach(wlib IN ITEMS hypre_fstruct_wrappers hypre_fsstruct_wrappers hypre_fparcsr_wrappers hypre_fij_wrappers)
    target_include_directories(${wlib} PRIVATE
      ${PROJECT_SOURCE_DIR}
      ${PROJECT_BINARY_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}
    )
    if(HYPRE_ENABLE_MPI)
      target_link_libraries(${wlib} PRIVATE MPI::MPI_Fortran)
    endif()
  endforeach()

  # Pure Fortran test drivers
  add_executable(f77_ij f77_ij.f)
  target_link_libraries(f77_ij PUBLIC HYPRE)
  if(HYPRE_ENABLE_MPI)
    target_link_libraries(f77_ij PUBLIC MPI::MPI_Fortran)
  endif()

  add_executable(f77_struct f77_struct.f)
  target_link_libraries(f77_struct PUBLIC HYPRE)
  if(HYPRE_ENABLE_MPI)
    target_link_libraries(f77_struct PUBLIC MPI::MPI_Fortran)
  endif()
endif()
