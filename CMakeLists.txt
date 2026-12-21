cmake_minimum_required(VERSION 3.24)

project(BRO_AI VERSION 0.12.3 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTOUIC ON)
set(CMAKE_AUTORCC ON)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")

if(MSVC)
    add_compile_options(/bigobj /EHsc /permissive-)
endif()

find_package(Torch REQUIRED)
find_package(Qt6 REQUIRED COMPONENTS Core Widgets Network)

add_library(bro_core STATIC
    src/model.cpp
    include/bro/model.hpp
)

target_include_directories(bro_core PUBLIC include)
target_link_libraries(bro_core PUBLIC Qt6::Core ${TORCH_LIBRARIES})
target_compile_options(bro_core PUBLIC ${TORCH_CXX_FLAGS})

# The user-facing BRO_AI.exe is a tiny bootstrapper. The actual Qt/LibTorch
# application is BRO_AI_Core.exe so the bootstrapper can prepare the AMD
# compatibility runtime before the CUDA-facing LibTorch DLLs are loaded.
add_executable(BRO_AI WIN32
    src/launcher_main.cpp
)

add_executable(BRO_AI_Core WIN32
    src/main.cpp
    src/main_window.cpp
    src/web_training.cpp
    include/bro/main_window.hpp
    include/bro/web_training.hpp
    include/bro/version.hpp
    config/web_sources.qrc
)

target_include_directories(BRO_AI_Core PRIVATE include)
target_link_libraries(BRO_AI_Core PRIVATE
    bro_core
    Qt6::Widgets
    Qt6::Network
)

add_executable(BRO_AI_Updater WIN32
    src/updater_main.cpp
)
target_link_libraries(BRO_AI_Updater PRIVATE
    Qt6::Core
    Qt6::Gui
    Qt6::Widgets
    Qt6::Network
)

add_custom_command(TARGET BRO_AI_Core POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/config"
        "$<TARGET_FILE_DIR:BRO_AI_Core>/config"
    COMMENT "Copying BRO AI configuration"
)

include(CTest)
if(BUILD_TESTING)
    add_executable(bro_ai_native_test tests/native_smoke_test.cpp)
    target_link_libraries(bro_ai_native_test PRIVATE bro_core)
    add_test(NAME native_model_smoke COMMAND bro_ai_native_test)

    add_executable(BRO_AI_GPU_Smoke tests/gpu_training_test.cpp)
    target_link_libraries(BRO_AI_GPU_Smoke PRIVATE bro_core Qt6::Core)
    add_test(NAME gpu_training_smoke COMMAND BRO_AI_GPU_Smoke)
    set_tests_properties(gpu_training_smoke PROPERTIES
        SKIP_RETURN_CODE 77
        TIMEOUT 180
    )

    add_executable(bro_ai_web_policy_test
        tests/web_source_policy_test.cpp
        src/web_training.cpp
        include/bro/web_training.hpp
        config/web_sources.qrc
    )
    target_link_libraries(bro_ai_web_policy_test PRIVATE
        Qt6::Core
        Qt6::Gui
        Qt6::Network
    )
    target_include_directories(bro_ai_web_policy_test PRIVATE include)
    add_test(NAME web_source_policy COMMAND bro_ai_web_policy_test)
endif()

install(TARGETS BRO_AI BRO_AI_Core BRO_AI_Updater RUNTIME DESTINATION .)
