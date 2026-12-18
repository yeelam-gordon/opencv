set(the_description "All OpenCV modules")
set(OPENCV_MODULE_IS_PART_OF_WORLD FALSE)
set(BUILD_opencv_world_INIT OFF)

option(OPENCV_WORLD_DNN_PCH
  "Use a separate DNN PCH for native MSVC ARM64 Release opencv_world (experimental)" OFF)

ocv_option(OPENCV_WORLD_PCH_INCLUDE_CORE
  "Include public core.hpp in the native MSVC world PCH (experimental)" OFF
  VISIBLE_IF BUILD_opencv_world)

if(NOT BUILD_SHARED_LIBS)
  set(OPENCV_MODULE_TYPE STATIC)
  set(OPENCV_WORLD_FLAGS_PROPERTY STATIC_LIBRARY_FLAGS)
else()
  set(OPENCV_WORLD_FLAGS_PROPERTY LINK_FLAGS)
endif()

function(include_one_module m)
  include("${OPENCV_MODULE_${m}_LOCATION}/CMakeLists.txt")
  foreach(var
      CMAKE_CXX_FLAGS CMAKE_C_FLAGS # Propagate warnings settings
  )
    set(${var} "${${var}}" PARENT_SCOPE)
  endforeach()
endfunction()

if(NOT OPENCV_INITIAL_PASS)
  # World combines modules with different private precomp.hpp files. Do not
  # force one module's headers or feature macros into another module's sources.
  set(world_msvc_pch OFF)
  if(MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "MSVC"
      AND CMAKE_GENERATOR MATCHES "^Visual Studio" AND CMAKE_VERSION VERSION_GREATER_EQUAL "3.16"
      AND NOT OPENCV_SKIP_CMAKE_BUILTIN_PCH)
    if(ENABLE_PRECOMPILED_HEADERS AND NOT CMAKE_DISABLE_PRECOMPILE_HEADERS)
      set(world_msvc_pch ON)
    endif()
    # Keep module-specific PCHs off here and in the remaining sibling modules
    # without overwriting the user's setting on the next configure.
    set(ENABLE_PRECOMPILED_HEADERS OFF)
    set(ENABLE_PRECOMPILED_HEADERS OFF PARENT_SCOPE)
  else()
    set(ENABLE_PRECOMPILED_HEADERS OFF CACHE INTERNAL "" FORCE)
  endif()
  project(opencv_world)

  # MSVS 2014 (vc14): LINK : fatal error LNK1210: exceeded internal ILK size limit; link with /INCREMENTAL:NO
  if(MSVC AND MSVC_VERSION EQUAL 1900)
    foreach(flag_var
            CMAKE_EXE_LINKER_FLAGS_DEBUG
            CMAKE_EXE_LINKER_FLAGS_RELWITHDEBINFO
            CMAKE_MODULE_LINKER_FLAGS_DEBUG
            CMAKE_MODULE_LINKER_FLAGS_RELWITHDEBINFO
            CMAKE_SHARED_LINKER_FLAGS_DEBUG
            CMAKE_SHARED_LINKER_FLAGS_RELWITHDEBINFO
    )
      if(${flag_var} MATCHES "/INCREMENTAL")
        string(REGEX REPLACE "/INCREMENTAL[^ ]*" "/INCREMENTAL:NO" ${flag_var} "${${flag_var}}")
      else()
        set(${flag_var} "${${flag_var}} /INCREMENTAL:NO*")
      endif()
    endforeach(flag_var)
  endif()

  message(STATUS "Processing WORLD modules...")
  foreach(m ${OPENCV_MODULES_BUILD})
    set(the_module ${m})
    if(OPENCV_MODULE_${m}_IS_PART_OF_WORLD)
      message(STATUS "    module ${m}...")
      set(CMAKE_CURRENT_SOURCE_DIR "${OPENCV_MODULE_${m}_LOCATION}")
      #add_subdirectory("${OPENCV_MODULE_${m}_LOCATION}" ${CMAKE_CURRENT_BINARY_DIR}/${m})
      include_one_module(${m})
    endif()
  endforeach()
  message(STATUS "Processing WORLD modules... DONE")
  set(CMAKE_CURRENT_SOURCE_DIR "${OPENCV_MODULE_opencv_world_LOCATION}")
endif()

ocv_add_module(world opencv_core)

set(headers_list)
set(sources_list)
set(link_deps "")
foreach(m ${OPENCV_MODULE_${the_module}_DEPS} opencv_world)
  if(OPENCV_MODULE_${m}_IS_PART_OF_WORLD)
    list(APPEND headers_list ${OPENCV_MODULE_${m}_HEADERS})
    list(APPEND sources_list ${OPENCV_MODULE_${m}_SOURCES})
  endif()
  if(NOT " ${OPENCV_MODULE_${m}_LINK_DEPS}" STREQUAL " ")
    list(APPEND link_deps ${OPENCV_MODULE_${m}_LINK_DEPS})
  endif()
endforeach()

# MLAS_OBJECTS (set with PARENT_SCOPE inside 3rdparty/mlas) doesn't
# survive back to this scope. Pull the OBJECT library objects
# in directly using the globally-visible target and cache flag.
if(OPENCV_DNN_MLAS_ENABLED AND TARGET opencv_dnn_mlas)
  list(APPEND sources_list $<TARGET_OBJECTS:opencv_dnn_mlas>)
  if(OPENCV_DNN_MLAS_EXTERNAL_OBJECTS)
    list(APPEND sources_list ${OPENCV_DNN_MLAS_EXTERNAL_OBJECTS})
  endif()
endif()

ocv_glob_module_sources(HEADERS ${headers_list} SOURCES ${sources_list})

ocv_module_include_directories()

#message(STATUS "${OPENCV_MODULE_${the_module}_HEADERS}")
#message(STATUS "${OPENCV_MODULE_${the_module}_SOURCES}")
ocv_create_module(${link_deps})

if(world_msvc_pch)
  target_precompile_headers(${the_module} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CMAKE_CURRENT_SOURCE_DIR}/src/stl_pch.hpp>")
  if(OPENCV_WORLD_PCH_INCLUDE_CORE)
    # Public core headers are opt-in: unlike STL headers, they can be affected
    # by source-local feature macros. Keep dispatch and custom compiler
    # contexts outside this PCH.
    foreach(m ${OPENCV_MODULE_${the_module}_DEPS})
      foreach(src ${OPENCV_MODULE_${m}_SOURCES_DISPATCHED})
        set_source_files_properties("${src}" PROPERTIES SKIP_PRECOMPILE_HEADERS ON)
      endforeach()
    endforeach()
    get_target_property(world_sources ${the_module} SOURCES)
    foreach(src ${world_sources})
      get_source_file_property(src_flags "${src}" COMPILE_FLAGS)
      get_source_file_property(src_options "${src}" COMPILE_OPTIONS)
      get_source_file_property(src_definitions "${src}" COMPILE_DEFINITIONS)
      if(src_flags OR src_options OR src_definitions)
        set_source_files_properties("${src}" PROPERTIES SKIP_PRECOMPILE_HEADERS ON)
      endif()
    endforeach()
    target_precompile_headers(${the_module} PRIVATE
      "$<$<COMPILE_LANGUAGE:CXX>:${OpenCV_SOURCE_DIR}/modules/core/include/opencv2/core.hpp>")
  endif()
  set(OPENCV_WORLD_PCH_ENABLED ON PARENT_SCOPE)
endif()

if(OPENCV_WORLD_DNN_PCH)
  if(NOT world_msvc_pch OR OPENCV_WORLD_PCH_INCLUDE_CORE OR NOT BUILD_SHARED_LIBS
      OR NOT "opencv_dnn" IN_LIST OPENCV_MODULE_${the_module}_DEPS
      OR NOT CMAKE_GENERATOR STREQUAL "Visual Studio 18 2026"
      OR NOT CMAKE_HOST_SYSTEM_PROCESSOR STREQUAL "ARM64"
      OR NOT CMAKE_VS_PLATFORM_NAME STREQUAL "ARM64"
      OR NOT CMAKE_VS_PLATFORM_TOOLSET STREQUAL "v143"
      OR NOT CMAKE_GENERATOR_TOOLSET MATCHES "(^|,)version=14[.]44[.]35207(,|$)")
    message(FATAL_ERROR "OPENCV_WORLD_DNN_PCH requires shared WORLD with DNN and the STL-only WORLD PCH, Visual Studio 18 ARM64, and v143 version 14.44.35207")
  endif()
  get_target_property(world_imports ${the_module} VS_PROJECT_IMPORT)
  get_target_property(world_after_import ${the_module} VS_GLOBAL_ForceImportAfterCppTargets)
  if(world_imports OR world_after_import)
    message(FATAL_ERROR "OPENCV_WORLD_DNN_PCH cannot combine with an existing WORLD project import")
  endif()
  set_property(TARGET ${the_module} PROPERTY VS_PROJECT_IMPORT
    "${CMAKE_CURRENT_SOURCE_DIR}/dnn_pch.targets")
endif()

if(";${OPENCV_MODULES_BUILD};" MATCHES ";opencv_viz;" AND OPENCV_MODULE_opencv_viz_IS_PART_OF_WORLD AND NOT (VTK_VERSION VERSION_LESS "8.90.0"))
  vtk_module_autoinit(TARGETS opencv_world MODULES ${VTK_LIBRARIES})
endif()

ocv_target_compile_definitions(${the_module} PRIVATE OPENCV_MODULE_IS_PART_OF_WORLD=1)

# NOTE: https://github.com/opencv/opencv/issues/25543
if (WITH_QT AND QT_VERSION_MAJOR GREATER 5)
  qt_disable_unicode_defines(${the_module})
endif()

if(BUILD_opencv_imgcodecs AND OPENCV_MODULE_opencv_imgcodecs_IS_PART_OF_WORLD)
  ocv_imgcodecs_configure_target()
endif()
if(BUILD_opencv_highgui AND OPENCV_MODULE_opencv_highgui_IS_PART_OF_WORLD)
  ocv_highgui_configure_target()
endif()
