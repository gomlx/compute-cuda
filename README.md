# compute-cuda

> [!NOTE]
> **Work in Progress:** This repository is currently under early development and is not yet ready for use.

`github.com/gomlx/compute-cuda` is a Pure-Go (`CGO_ENABLED=0`) direct CUDA compute backend for [GoMLX](https://github.com/gomlx/gomlx) / [`github.com/gomlx/compute`](https://github.com/gomlx/compute).

See [`docs/Plan.md`](./docs/Plan.md) for the architecture plan.

## Acknowledgments

This backend builds upon CUDA kernels adapted from:
- [llama.cpp (`ggml-cuda`)](https://github.com/ggml-org/llama.cpp) (MIT License)
- [HuggingFace Candle (`candle-kernels`)](https://github.com/huggingface/candle) (Apache-2.0 / MIT License)

See [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md) for full copyright and license details.

## License

This project is licensed under the Apache License, Version 2.0. See [LICENSE](./LICENSE) for details.
