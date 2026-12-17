@covered-by jolt.rocm
Feature: jolt-rocm device buffers and kernels

  The ROCm path keeps device memory behind jolt.ffi pointers and compiles
  kernels through hiprtc. Each binding's argtypes must match the C signature
  so a marshalled argument never lands in the wrong slot.

  @covered-by jolt.rocm/alloc!
  Scenario: alloc! answers a device pointer
    Given the ROCm libraries are loaded
    Then alloc! returns a non-null device pointer

  @covered-by jolt.rocm/copy-h2d!
  @covered-by jolt.rocm/copy-d2h!
  Scenario: host to device and back round-trips
    Given a host float buffer
    Then copy-h2d! then copy-d2h! returns the same floats

  @covered-by jolt.rocm/kernel!
  Scenario: kernel! compiles a source to a function pointer
    Given a trivial HIP kernel source
    Then kernel! answers a non-null function pointer

  @covered-by jolt.rocm/vadd!
  Scenario: vadd! adds two device buffers
    Given two device float buffers
    Then vadd! writes the elementwise sum

  @covered-by jolt.rocm/rsum!
  Scenario: rsum! reduces a device buffer
    Given a device float buffer
    Then rsum! writes the element sum

  @covered-by jolt.rocm/gemm!
  Scenario: gemm! multiplies device matrices
    Given device float matrices A and B
    Then gemm! writes A*B
