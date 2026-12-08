# External FlashMLA wheels for Ascend 950

Build FlashMLA, the pinned DeepInfer TileLang KV sources and DeepGEMM in the
operator build pipeline. The framework's A5 wheel builds its own custom ops.
To deploy the FlashMLA backend, install the ABI-matched operator wheels in the
image or supply their exact wheel URLs using the `FLASHMLA_WHEEL` and
`DEEPGEMM_WHEEL` A5 build arguments. The framework uses the
`flash_mla_ascend` resource package for `_flashmla_C.so` and `flashmla_kv/`
and imports the `deep_gemm` module provided by `deep-gemm-ascend`.
The combined `vllm_ascend_kernels` operator wheel is also supported.

Provide the projection cache for the target CANN and SoC alongside the
FlashMLA resources in `flashmla_projection_cache/`, or in the configured
DeepGEMM cache path. The release coverage includes C2 and Prefill QKV through
16,384 rows, Decode QKV through 1,024 rows and the fused WoA/WoB variants.
Install the TileLang requirements with `vllm-ascend[flashmla]`.

Run `python tools/flashmla/verify_install.py` in the target environment to
check native registration, DeepGEMM loading and the pinned KV sources.
