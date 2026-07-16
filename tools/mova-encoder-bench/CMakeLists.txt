set(TARGET llama-mova-encoder-bench)

find_package(CUDAToolkit REQUIRED)

add_executable(${TARGET} mova-encoder-bench.cpp)
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(${TARGET} PRIVATE llama-common llama CUDA::cudart ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
