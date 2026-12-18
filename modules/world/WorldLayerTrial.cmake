option(OPENCV_WORLD_LAYER_PCH_TRIAL "Scratch native WORLD CPU layers OBJECT PCH trial" OFF)

macro(world_layer_trial_split)
  if(OPENCV_WORLD_LAYER_PCH_TRIAL)
    if(NOT world_msvc_pch OR NOT CMAKE_VS_PLATFORM_NAME STREQUAL "ARM64"
        OR NOT CMAKE_CONFIGURATION_TYPES STREQUAL "Release"
        OR NOT BUILD_SHARED_LIBS OR OPENCV_WORLD_PCH_INCLUDE_CORE
        OR NOT OPENCV_MODULE_opencv_dnn_IS_PART_OF_WORLD
        OR WITH_OPENCL OR HAVE_OPENCL OR OPENCV_DNN_OPENCL
        OR WITH_CUDA OR HAVE_CUDA OR OPENCV_DNN_CUDA
        OR WITH_VULKAN OR HAVE_VULKAN OR WITH_OPENVINO OR HAVE_OPENVINO OR OPENCV_DNN_OPENVINO
        OR WITH_WEBNN OR HAVE_WEBNN OR WITH_CANN OR HAVE_CANN OR WITH_TIMVX OR HAVE_TIMVX
        OR DNN_PLUGIN_LIST)
      message(FATAL_ERROR "Layer OBJECT trial supports only the pinned built-in CPU native Release ARM64 shared WORLD context")
    endif()
    set(_layer_dir "${OPENCV_MODULE_opencv_dnn_LOCATION}/src/layers")
    set(_layer_sources "")
    foreach(_source IN LISTS sources_list)
      get_filename_component(_parent "${_source}" DIRECTORY)
      get_filename_component(_name "${_source}" NAME)
      if(_parent STREQUAL _layer_dir AND _name MATCHES "\\.cpp$")
        # These two include shape_utils.hpp before the DNN prefix; leave their ordering untouched.
        if(_name STREQUAL "einsum_layer.cpp" OR _name STREQUAL "hardmax.cpp")
          continue()
        endif()
        if(_source MATCHES "\\.dispatch\\.cpp$" OR _source IN_LIST OPENCV_MODULE_opencv_dnn_SOURCES_DISPATCHED)
          message(FATAL_ERROR "A dispatched item entered the stock layer group: ${_source}")
        endif()
        foreach(_property COMPILE_FLAGS COMPILE_OPTIONS COMPILE_DEFINITIONS INCLUDE_DIRECTORIES SKIP_PRECOMPILE_HEADERS)
          get_source_file_property(_override "${_source}" ${_property})
          if(_override)
            message(FATAL_ERROR "A layer item has a per-source ${_property}: ${_source}")
          endif()
        endforeach()
        list(APPEND _layer_sources "${_source}")
      endif()
    endforeach()
    if(NOT _layer_sources)
      message(FATAL_ERROR "No built-in immediate layers in the registered WORLD inventory")
    endif()
    add_library(opencv_world_layers_trial OBJECT ${_layer_sources})
    ocv_append_dependant_targets(opencv_world opencv_world_layers_trial)
    list(REMOVE_ITEM sources_list ${_layer_sources})
    list(APPEND sources_list "$<TARGET_OBJECTS:opencv_world_layers_trial>")
    list(LENGTH _layer_sources _layer_trial_count)
    message(STATUS "Built-in CPU layer OBJECT trial: ${_layer_trial_count} sources")
  endif()
endmacro()

function(world_layer_trial_finish)
  if(NOT TARGET opencv_world_layers_trial)
    return()
  endif()
  get_target_property(_export opencv_world DEFINE_SYMBOL)
  if(NOT _export STREQUAL "CVAPI_EXPORTS")
    message(FATAL_ERROR "Unexpected WORLD DLL export policy: ${_export}")
  endif()
  foreach(_property COMPILE_DEFINITIONS COMPILE_OPTIONS COMPILE_FLAGS
                    CXX_STANDARD CXX_STANDARD_REQUIRED CXX_EXTENSIONS
                    MSVC_RUNTIME_LIBRARY MSVC_DEBUG_INFORMATION_FORMAT)
    get_target_property(_value opencv_world ${_property})
    if(NOT _value MATCHES "-NOTFOUND$")
      set_property(TARGET opencv_world_layers_trial PROPERTY ${_property} "${_value}")
    endif()
  endforeach()
  target_compile_definitions(opencv_world_layers_trial PRIVATE CVAPI_EXPORTS _WINDLL OPENCV_DNN_CPU_LAYER_PCH=1)
  get_target_property(_world_deps opencv_world LINK_LIBRARIES)
  if(_world_deps)
    target_link_libraries(opencv_world_layers_trial PRIVATE ${_world_deps})
  endif()

  target_precompile_headers(opencv_world_layers_trial PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/stl_pch.hpp"
    "${OPENCV_MODULE_opencv_dnn_LOCATION}/src/precomp.hpp")
endfunction()
