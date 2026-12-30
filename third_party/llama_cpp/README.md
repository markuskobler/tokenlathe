# llama.cpp

Builds llama.cpp and GGML as static libraries from the unmodified
upstream archive. The server, tools and common utilities are left out.

Depend on `@llama_cpp//:llama`. In a `rust_library`, use `link_deps`. Rust code can call the C API
through `//crates/llama:llama_sys`: declarations for `llama.h` that [crates/xtask](../../crates/xtask) generates with
the bindgen CLI and checks in as [bindings.rs](generated/bindings.rs). Bindgen never runs in a build.

| Flag | Default | Effect |
|---|---|---|
| `--//third_party/llama_cpp:metal` | on | Metal backend. Ignored outside macOS |
| `--//third_party/llama_cpp:cuda` | off | CUDA backend. Linux only |
| `--@rules_cuda//cuda:archs` | set by rules_cuda | GPUs to compile for |

ARM64 macOS, ARM64 Linux and x86-64 Linux are supported. x86-64 macOS is untested and CUDA
has never been built. rules_cuda looks for a local CUDA toolkit.

On an Apple Silicon Mac, `bazelisk build --config=linux_x86_64 @llama_cpp//:llama`
cross-compiles for x86-64 Linux with glibc 2.28 or later.

llama.cpp is always compiled at `-O3`, because inference at `-O0` is many times slower.
GGML picks CPU kernels at compile time. On x86-64 they need AVX2, FMA, F16C and BMI2, like
upstream's portable builds. On ARM Linux they need ARMv8.2 with dotprod and fp16, which
rules out the Raspberry Pi 4 but doubled prefill speed in a container on an M3 Max.
Edit `FA_PAIRS` in [llama_cpp.BUILD.bazel](llama_cpp.BUILD.bazel) to change which KV cache
formats get CUDA FlashAttention kernels.

## Updating llama.cpp

Normal builds use the checked-in files in [generated](generated), which only
`update-llama` in [crates/xtask](../../crates/xtask) writes. To upgrade, use a Mac with the Apple
SDK, CMake, Ninja and bindgen. All but the SDK come from the Nix shell. The task only configures
CMake in a temporary directory and reads its File API; it builds nothing.

1. Update `LLAMA_COMMIT`, the archive SHA-256 and the release comment in the root
   `MODULE.bazel`.
2. Run the task and check that it reproduces its output.

   ```sh
   bazelisk run //crates/xtask -- update-llama
   bazelisk run //crates/xtask -- update-llama --check
   ```

   The first command exits with an error if upstream's compile settings changed. Match
   the diff of [cmake_flags.txt](generated/cmake_flags.txt) in `llama_cpp.BUILD.bazel` where
   it matters. It covers ARM64, x86-64 and Metal, not CUDA.
3. Review the generated diff. Compare the Metal includes and shader symbols, and the
   CUDA flags, globs and FlashAttention pairs, with
   `ggml/src/ggml-{metal,cuda}/CMakeLists.txt` and `ggml/cmake/common.cmake`.
4. Run the tests with and without Metal, then format and lint.

   ```sh
   bazelisk build --config=lint //...
   bazelisk run @rules_rust//:rustfmt
   buildifier -mode=check -lint=warn -r .
   bash -n third_party/llama_cpp/embed_metal.sh
   ```
