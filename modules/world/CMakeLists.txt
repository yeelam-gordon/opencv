set(the_description "All OpenCV modules")
set(OPENCV_MODULE_IS_PART_OF_WORLD FALSE)
set(BUILD_opencv_world_INIT OFF)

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
  # Skip OpenCV's automatic PCH setup when configuring opencv_world.
  set(saved_enable_pch "${ENABLE_PRECOMPILED_HEADERS}")
  set(ENABLE_PRECOMPILED_HEADERS OFF)
  set(ENABLE_PRECOMPILED_HEADERS OFF PARENT_SCOPE)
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

if(OPENCV_WORLD_MSVC_LEAN)
  if(NOT MSVC_IDE OR NOT OPENCV_WORLD_MSVC_BATCH OR NOT saved_enable_pch OR NOT PCHSupport_FOUND
      OR OPENCV_SKIP_CMAKE_BUILTIN_PCH OR CMAKE_DISABLE_PRECOMPILE_HEADERS OR HAVE_CUDA OR HAVE_OPENCL
      OR NOT OPENCV_MODULE_opencv_dnn_IS_PART_OF_WORLD OR NOT OPENCV_MODULE_opencv_imgproc_IS_PART_OF_WORLD)
    message(FATAL_ERROR "The lean WORLD experiment requires the ARM64 MSBuild CPU recipe with DNN, imgproc, batching and PCH")
  endif()
  target_compile_definitions(${the_module} PRIVATE OPENCV_WORLD_LEAN_INCLUDES)
  set_property(TARGET ${the_module} APPEND PROPERTY VS_PROJECT_IMPORT
      "${CMAKE_CURRENT_SOURCE_DIR}/msvc/WorldOwners.targets")
endif()

if(OPENCV_WORLD_MSVC_BATCH AND NOT HAVE_CUDA)
  # Amortize repeated dllexport code generation without mixing private module headers.
  function(ocv_world_batch_sources)
    set_target_properties(${the_module} PROPERTIES UNITY_BUILD ON UNITY_BUILD_MODE GROUP)
    get_target_property(world_sources ${the_module} SOURCES)
    foreach(src IN LISTS world_sources)
      string(FIND "${src}" "${OpenCV_SOURCE_DIR}/modules/" module_prefix)
      if(NOT module_prefix EQUAL 0)
        continue()
      endif()
      if(src MATCHES "/modules/(dnn|stitching|geometry|ptcloud|photo|objdetect|features)/src/([a-z0-9_]+/)?[^/]+\\.cpp$")
        set(family "${CMAKE_MATCH_1}_${CMAKE_MATCH_2}")
        string(REPLACE "/" "" family "${family}")
      elseif(src MATCHES "/modules/(video/src/tracking/detail|ptcloud/src/slam/odometry|objdetect/src/barcode_decoder/common)/[^/]+\\.cpp$")
        string(REPLACE "/" "_" family "${CMAKE_MATCH_1}")
      elseif(NOT HAVE_VULKAN AND src MATCHES "/modules/dnn/src/vkcom/(shader|src|vulkan)/[^/]+\\.cpp$")
        set(family "dnn_vkcom_${CMAKE_MATCH_1}")
      elseif(src MATCHES "/modules/video/src/(camshift|kalman|optical_flow_io|bgfg_KNN)\\.cpp$")
        set(family "video_motion")
      elseif(src MATCHES "/modules/video/src/(bgfg_gaussmix2|dis_flow|optflowgf|variational_refinement)\\.cpp$")
        set(family "video_flow")
      else()
        continue()
      endif()
      if(NOT DEFINED count_${family})
        set(count_${family} 0)
      endif()
      math(EXPR batch "${count_${family}} / 6")
      # Keep conflicting file-local helpers and SIMD dispatch macros isolated.
      if(NOT src MATCHES "/(mapped_file_win32|recurrent2?_layers|topk2?_layer|is_nan_layer|clip_layer|gridsample_layer|[^/]+\\.dispatch)\\.cpp$")
        set_source_files_properties("${src}" PROPERTIES UNITY_GROUP "${family}_${batch}")
        # MSBuild checks the original items for duplicate outputs even when batched.
        set_property(SOURCE "${src}" APPEND PROPERTY VS_SETTINGS
            "ObjectFileName=$(IntDir)${family}_%(Filename).obj")
      endif()
      math(EXPR count_${family} "${count_${family}} + 1")
    endforeach()
  endfunction()
  ocv_world_batch_sources()
endif()

if(saved_enable_pch
    AND (PCHSupport_FOUND OR (OPENCV_WORLD_MSVC_BATCH AND CMAKE_GENERATOR STREQUAL "Ninja"))
    AND CMAKE_CXX_COMPILER_ID STREQUAL "MSVC"
    AND NOT CMAKE_VERSION VERSION_LESS "3.16"
    AND NOT OPENCV_SKIP_CMAKE_BUILTIN_PCH)
  # Skip the shared PCH for files with their own compiler settings.
  get_target_property(world_sources ${the_module} SOURCES)
  foreach(src ${world_sources})
    if(src MATCHES "^\\$<")
      continue()
    endif()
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
if(HAVE_HIP AND OPENCV_MODULE_opencv_core_IS_PART_OF_WORLD AND hip_LIB_INSTALL_DIR)
  set_property(TARGET ${the_module} APPEND PROPERTY BUILD_RPATH "${hip_LIB_INSTALL_DIR}")
endif()
