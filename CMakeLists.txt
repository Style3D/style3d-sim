cmake_minimum_required(VERSION 3.20)

# Only an explicit native build needs C++ and CUDA.
project(PySynrealSolver LANGUAGES NONE)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/synreal-solver/CMakeLists.txt")
    # An extension bundled in the editable install would shadow the developer's copy in src/style3d_sim.
    if(SKBUILD_STATE STREQUAL "editable")
        message(STATUS "Skipping native build. Install _core manually in src/style3d_sim.")
        return()
    endif()
    set(_SYNREAL_SOLVER_PREBUILT_DEFAULT OFF)
else()
    set(_SYNREAL_SOLVER_PREBUILT_DEFAULT ON)
endif()

option(
    SYNREAL_SOLVER_USE_PREBUILT
    "Install the extension from style3d-sim-bin instead of building it from source"
    ${_SYNREAL_SOLVER_PREBUILT_DEFAULT}
)

if(SYNREAL_SOLVER_USE_PREBUILT)
    set(_bin_dir "${CMAKE_CURRENT_SOURCE_DIR}/style3d-sim-bin")
    # Initialize only the public submodule in a fresh clone. Leave existing checkouts untouched.
    if(SKBUILD_STATE STREQUAL "editable" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.git"
       AND NOT EXISTS "${_bin_dir}/.git" AND NOT EXISTS "${_bin_dir}/CMakeLists.txt")
        find_package(Git REQUIRED)
        execute_process(
            COMMAND "${GIT_EXECUTABLE}" submodule update --init -- style3d-sim-bin
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            COMMAND_ERROR_IS_FATAL ANY
        )
    endif()
    if(NOT EXISTS "${_bin_dir}/CMakeLists.txt")
        message(FATAL_ERROR "Missing style3d-sim-bin/CMakeLists.txt. Run 'git submodule update --init -- style3d-sim-bin'.")
    endif()
    add_subdirectory(style3d-sim-bin)
else()
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/synreal-solver/CMakeLists.txt")
        message(FATAL_ERROR "SYNREAL_SOLVER_USE_PREBUILT=OFF, but synreal-solver is not initialized.")
    endif()
    # Only standalone developer builds install directly into the editable Python package.
    if(NOT SKBUILD AND CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
        set(CMAKE_INSTALL_PREFIX "${CMAKE_CURRENT_SOURCE_DIR}/src" CACHE PATH "Installation prefix" FORCE)
    endif()
    set(SYNREAL_SOLVER_PYTHON_INSTALL_DIR style3d_sim)
    add_subdirectory(synreal-solver)
endif()
