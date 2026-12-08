# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Verify external FlashMLA and DeepGEMM in the installed A5 runtime."""


def verify_install() -> None:
    from vllm_ascend.third_party import flashmla
    from vllm_ascend.third_party.deepgemm import load_deepgemm

    if not flashmla.is_flashmla_available():
        raise RuntimeError(f"FlashMLA is unavailable: {flashmla.UNAVAILABLE_REASON}")
    from vllm_ascend.models.deepseek_v41.flashmla_kv import kernels  # noqa: F401

    deep_gemm = load_deepgemm()
    print(f"FlashMLA: {flashmla.LIBRARY_PATH}")
    print(f"DeepGEMM: {deep_gemm.__file__}")


if __name__ == "__main__":
    verify_install()
