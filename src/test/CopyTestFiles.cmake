# Copyright (c) 1998 Lawrence Livermore National Security, LLC and other
# HYPRE Project Developers. See the top-level COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

# Refresh only changed scripts and fixtures, even when timestamps match.
if(NOT DST_DIR)
  message(FATAL_ERROR "CopyTestFiles.cmake requires DST_DIR")
endif()
set(SRC_DIR "${CMAKE_CURRENT_LIST_DIR}")
if(SRC_DIR STREQUAL DST_DIR)
  return()
endif()

set(_hypre_test_files runtest.sh runcheck.sh checktest.sh cleantest.sh)
foreach(_dir TEST_ij TEST_struct TEST_sstruct TEST_unit)
  file(GLOB_RECURSE _files RELATIVE "${SRC_DIR}" "${SRC_DIR}/${_dir}/*")
  list(FILTER _files EXCLUDE REGEX "\\.(err|out)[^/]*$")
  list(APPEND _hypre_test_files ${_files})
endforeach()

foreach(_file IN LISTS _hypre_test_files)
  get_filename_component(_dst_dir "${DST_DIR}/${_file}" DIRECTORY)
  file(MAKE_DIRECTORY "${_dst_dir}")
  file(COPY_FILE "${SRC_DIR}/${_file}" "${DST_DIR}/${_file}" ONLY_IF_DIFFERENT)
endforeach()
