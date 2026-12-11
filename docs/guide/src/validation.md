# What the tests guarantee

The evidence that the code is right (the kinds of tests, CPU and GPU agreeing bit for bit, the
standard benchmarks compared with published results, the known failures) is collected on the
website's [Verification](https://numericalsolution.com/verification.html) page.

Running the tests yourself:

```sh
cargo test --release                       # the whole suite; GPU tests run where a CUDA device is found
cargo test --release -p numerical-relativity z4c_grid   # one module
cargo test --release -- --ignored          # also the longer tests
```

The longer benchmarks (1000 crossing times) are run with `nr-run testbed`; see
[Standard benchmarks](benchmarks.md).
