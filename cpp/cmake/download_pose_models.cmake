# Pin both networks to the same OpenCV Zoo revision.
set(revision "48b10fa505aeb51fbd127fc60a5c660040e823b7")
set(base_url "https://media.githubusercontent.com/media/opencv/opencv_zoo/${revision}/models")
file(MAKE_DIRECTORY "${MODEL_DIR}")

function(download_model name checksum)
    set(filename "${name}_2023mar.onnx")
    set(destination "${MODEL_DIR}/${filename}")

    # Only replace the local model once the full download passes verification.
    if(EXISTS "${destination}")
        file(SHA256 "${destination}" local_checksum)
        if(local_checksum STREQUAL checksum)
            return()
        endif()
    endif()

    message(STATUS "Downloading ${filename}")
    file(DOWNLOAD "${base_url}/${name}/${filename}" "${destination}.part"
         EXPECTED_HASH "SHA256=${checksum}" TLS_VERIFY ON TIMEOUT 120)
    file(RENAME "${destination}.part" "${destination}")
endfunction()

download_model(person_detection_mediapipe
    "47fd5599d6fa17608f03e0eb0ae230baa6e597d7e8a2c8199fe00abea55a701f")
download_model(pose_estimation_mediapipe
    "9d89c599319a18fb7d2e28451a883476164543182bafca5f09eb2cf767ed2f3f")
