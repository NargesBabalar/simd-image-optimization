# SIMD Image and Numerical Optimization

This repository collects the complete second Parallel Programming assignment: scalar and SIMD implementations of numerical kernels, image-processing workloads, and a small dense neural-network forward pass. The programs compare equivalent serial and vectorized paths using x86 intrinsics.

## Workloads

### Population variance

- A standalone SSE3 implementation processes four aligned `float` values per vector.
- A second AVX implementation processes eight values per vector and uses the shared cycle-based benchmark helper.
- Both compare scalar and SIMD population-variance calculations.

### Spatially varying watermark

The watermark workload blends a resized RGBA watermark into a base image. Its opacity increases with pixel position using `alpha = (x + y) / (width + height)`. The vectorized path uses AVX/AVX2 operations and checks its output against the scalar implementation.

![Watermark result from the submitted experiment](docs/images/watermark-output.png)

### Gaussian, Sobel, and magnitude pipeline

Two implementations explore vectorized image filtering:

- an SSE-oriented pipeline with grayscale conversion, a separable 3x3 Gaussian blur, Sobel X/Y gradients, and gradient magnitude;
- an AVX2/FMA variant that compares complete scalar and SIMD pipelines and checks pixel mismatches.

![Edge result from the submitted experiment](docs/images/edge-output.png)

### Dense neural-network forward pass

The final workload evaluates a simplified `8 -> 16 -> 8` fully connected network for batches of 32 samples. It transposes weights for contiguous access, applies ReLU after the hidden layer, and uses AVX2/FMA in the vectorized path.

## Performance evidence

The original report records hardware-specific results, including approximately 2.05x for the first SSE variance experiment, 1.67x average speedup for the AVX variance experiment, 2.48x for the SSE image pipeline, about 3.4x for the AVX image pipeline, and 3.63x average speedup for the dense-network experiment. These are historical submitted measurements, not results reproduced on the current machine. Runtime results will vary with CPU, compiler, libraries, image dimensions, and system load.

The serial and SIMD output images shipped for the watermark and AVX edge workloads were byte-identical within each pair. Only one canonical image from each pair is retained here.

## Build

Requirements:

- x86-64 CPU with the instruction set required by the chosen target;
- GCC or Clang and CMake 3.16+;
- OpenCV 4 for image targets;
- Intel Integrated Performance Primitives (`ippcore`) for the shared benchmark timer and Timer-based AVX targets.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

CMake always defines `variance_sse`. It adds the standalone SSE image pipeline when OpenCV is found, and adds the Timer-based AVX targets only when Intel IPP is also available. Create the runtime output directory before launching an image target:

```bash
mkdir -p output
```

Run executables from the repository root so the relative `assets/` and `output/` paths resolve correctly. The image applications open OpenCV display windows and wait for keyboard input.

## Project structure

```text
.
├── assets/                    # Canonical input image and watermark
├── docs/                      # Sanitized report excerpt and selected outputs
├── src/
│   ├── common/                # Shared IPP cycle timer
│   ├── variance-sse/
│   ├── variance-avx/
│   ├── watermark/
│   ├── edge-pipeline-sse/
│   ├── edge-pipeline-avx/
│   └── neural-network-avx/
└── CMakeLists.txt
```

## Limitations

- Benchmarks use cycle counters and are sensitive to CPU frequency changes, scheduling, cache state, and compiler optimization.
- Some workloads run 1,000 or 100,000 repetitions and can take substantial time.
- SIMD targets require different ISA levels; running an unsupported target can raise an illegal-instruction fault.
- The OpenCV programs use GUI windows and are not headless by default.
- The shared timer depends on Intel IPP solely for its CPU clock counter.
- The current environment has no local C++ compiler, CMake, OpenCV development package, or Intel IPP toolchain, so these sources were statically inspected but not rebuilt here.

