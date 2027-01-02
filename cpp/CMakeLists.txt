cmake_minimum_required(VERSION 3.16)
project(GestureLighting LANGUAGES CXX)

# Use the same language standard on the Mac and Raspberry Pi.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Share the same pointing calculation between the demo and the tests.
add_library(pointing src/pointing.cpp src/lamp.cpp src/lamp_selection.cpp)
target_include_directories(pointing PUBLIC include)

add_library(gesture_tracker src/gesture_tracker.cpp)
target_include_directories(gesture_tracker PUBLIC include)

add_library(simulated_lights src/simulated_lights.cpp)
target_include_directories(simulated_lights PUBLIC include)

add_executable(gesture_lighting src/main.cpp)
target_link_libraries(gesture_lighting PRIVATE pointing gesture_tracker simulated_lights)

enable_testing()
add_executable(pointing_test tests/pointing_test.cpp)
target_link_libraries(pointing_test PRIVATE pointing)
add_test(NAME pointing_direction COMMAND pointing_test)

add_executable(lamp_test tests/lamp_test.cpp)
target_link_libraries(lamp_test PRIVATE pointing)
add_test(NAME lamp_angles COMMAND lamp_test)

add_executable(lamp_selection_test tests/lamp_selection_test.cpp)
target_link_libraries(lamp_selection_test PRIVATE pointing)
add_test(NAME lamp_selection COMMAND lamp_selection_test)

add_executable(gesture_tracker_test tests/gesture_tracker_test.cpp)
target_link_libraries(gesture_tracker_test PRIVATE gesture_tracker)
add_test(NAME gesture_tracker COMMAND gesture_tracker_test)

add_executable(simulated_lights_test tests/simulated_lights_test.cpp)
target_link_libraries(simulated_lights_test PRIVATE simulated_lights)
add_test(NAME simulated_lights COMMAND simulated_lights_test)

# Keep the gesture demo and its tests usable on machines without OpenCV.
find_package(OpenCV QUIET COMPONENTS core imgproc videoio
             OPTIONAL_COMPONENTS highgui dnn
             HINTS "${CMAKE_CURRENT_SOURCE_DIR}/.opencv-env")

if(OpenCV_FOUND)
    message(STATUS "Found OpenCV ${OpenCV_VERSION}")
    add_executable(opencv_check tests/opencv_check.cpp)
    target_link_libraries(opencv_check PRIVATE opencv_core opencv_imgproc opencv_videoio)
    add_test(NAME opencv_check COMMAND opencv_check)

    if(OpenCV_dnn_FOUND)
        add_library(pose_models src/pose_models.cpp src/pose_input.cpp src/pose.cpp)
        target_include_directories(pose_models PUBLIC include)
        target_link_libraries(pose_models PUBLIC opencv_dnn PRIVATE opencv_imgproc)

        add_executable(pose_input_test tests/pose_input_test.cpp)
        target_link_libraries(pose_input_test PRIVATE pose_models)
        add_test(NAME pose_input COMMAND pose_input_test)

        add_executable(pose_test tests/pose_test.cpp)
        target_link_libraries(pose_test PRIVATE pose_models)
        add_test(NAME pose COMMAND pose_test)

        add_library(pose_overlay src/pose_overlay.cpp)
        target_link_libraries(pose_overlay PUBLIC pose_models PRIVATE opencv_imgproc)

        add_executable(pose_overlay_test tests/pose_overlay_test.cpp)
        target_link_libraries(pose_overlay_test PRIVATE pose_overlay)
        add_test(NAME pose_overlay COMMAND pose_overlay_test)

        # Keep ordinary builds offline. Fetch the models once when needed.
        set(model_dir "${CMAKE_CURRENT_BINARY_DIR}/models")
        add_custom_target(fetch_pose_models
            COMMAND "${CMAKE_COMMAND}" "-DMODEL_DIR=${model_dir}"
                    -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/download_pose_models.cmake"
            VERBATIM)

        add_executable(pose_check tests/pose_check.cpp)
        target_link_libraries(pose_check PRIVATE pose_models)
        add_test(NAME pose_check COMMAND pose_check "${model_dir}")
        set_tests_properties(pose_check PROPERTIES SKIP_RETURN_CODE 77)
    else()
        message(STATUS "Skipping pose_check because OpenCV DNN is missing.")
    endif()

    find_package(Threads REQUIRED)
    add_library(camera_stream src/camera_stream.cpp src/frame_pair.cpp)
    target_include_directories(camera_stream PUBLIC include)
    target_link_libraries(camera_stream PUBLIC opencv_videoio Threads::Threads)

    add_executable(frame_pair_test tests/frame_pair_test.cpp)
    target_link_libraries(frame_pair_test PRIVATE camera_stream)
    add_test(NAME frame_pair COMMAND frame_pair_test)

    add_library(image_quality src/image_quality.cpp)
    target_include_directories(image_quality PUBLIC include)
    target_link_libraries(image_quality PUBLIC opencv_core PRIVATE opencv_imgproc)

    add_executable(image_quality_test tests/image_quality_test.cpp)
    target_link_libraries(image_quality_test PRIVATE image_quality)
    add_test(NAME image_quality COMMAND image_quality_test)

    add_library(gain_controller src/gain_controller.cpp)
    target_link_libraries(gain_controller PUBLIC image_quality)

    add_executable(gain_controller_test tests/gain_controller_test.cpp)
    target_link_libraries(gain_controller_test PRIVATE gain_controller)
    add_test(NAME gain_controller COMMAND gain_controller_test)

    add_library(gain_session src/gain_session.cpp)
    target_link_libraries(gain_session PUBLIC gain_controller)

    add_executable(gain_session_test tests/gain_session_test.cpp)
    target_link_libraries(gain_session_test PRIVATE gain_session)
    add_test(NAME gain_session COMMAND gain_session_test)

    add_library(camera_stats src/camera_stats.cpp)
    target_link_libraries(camera_stats PUBLIC camera_stream PRIVATE image_quality)

    add_executable(camera_diagnostics src/camera_diagnostics.cpp)
    target_link_libraries(camera_diagnostics PRIVATE camera_stats)

    add_executable(camera_stats_test tests/camera_stats_test.cpp)
    target_link_libraries(camera_stats_test PRIVATE camera_stats)
    add_test(NAME camera_stats COMMAND camera_stats_test)

    if(OpenCV_highgui_FOUND)
        add_executable(camera_viewer src/camera_viewer.cpp)
        target_link_libraries(camera_viewer PRIVATE camera_stream gain_session opencv_imgproc opencv_highgui)

        if(TARGET pose_overlay)
            target_link_libraries(camera_viewer PRIVATE pose_overlay)
            target_compile_definitions(camera_viewer PRIVATE HAVE_POSE)
        endif()

        if(APPLE)
            enable_language(OBJCXX)
            target_sources(camera_viewer PRIVATE src/mac_camera_gain.mm)
            set_target_properties(camera_viewer PROPERTIES OBJCXX_STANDARD 17)
            target_compile_options(camera_viewer PRIVATE
                $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>
                $<$<COMPILE_LANGUAGE:OBJCXX>:-Wno-deprecated-declarations>)
            target_link_libraries(camera_viewer PRIVATE "-framework AVFoundation"
                "-framework Foundation" "-framework IOKit" "-framework CoreFoundation")
        endif()
    else()
        message(STATUS "Skipping camera_viewer because OpenCV HighGUI is missing.")
    endif()
else()
    message(STATUS "Skipping opencv_check and camera_viewer. See cpp/README.md for OpenCV setup.")
endif()
