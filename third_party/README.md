# Third-Party Dependencies

The chat build uses llama.cpp `v1.2.0` (`7b923e60af99239b876f33c192b736623ab573cf`) and cpp-httplib `v0.18.3`. CMake downloads missing dependencies. To build offline, point CMake at previously extracted source trees:

```bash
cmake -S . -B build -DPCORE_ENABLE_VULKAN=OFF \
  -DFETCHCONTENT_SOURCE_DIR_LLAMA_CPP=/path/to/llama.cpp-v1.2.0 \
  -DFETCHCONTENT_SOURCE_DIR_HTTPLIB=/path/to/cpp-httplib-0.18.3
cmake --build build --config Release --target pcore-infer
```

Note: `pcore-core` has zero external dependencies and builds without `llama.cpp`.
