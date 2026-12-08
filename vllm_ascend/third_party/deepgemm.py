# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Load the external DeepGEMM-Ascend extension on demand."""

import importlib
import importlib.util
import os
import sys
from functools import cache
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

from vllm.logger import logger

_OPERATOR_PACKAGE = "vllm_ascend_kernels"


@cache
def _deepgemm_module_name() -> str | None:
    if importlib.util.find_spec(_OPERATOR_PACKAGE) is not None:
        name = f"{_OPERATOR_PACKAGE}.deep_gemm"
        if importlib.util.find_spec(name) is not None:
            return name
    try:
        package = distribution("deep-gemm-ascend")
    except PackageNotFoundError:
        return None
    spec = importlib.util.find_spec("deep_gemm")
    if spec is not None and spec.origin is not None:
        if Path(spec.origin).resolve() == Path(package.locate_file("deep_gemm/__init__.py")).resolve():
            return "deep_gemm"
    return None


@cache
def has_external_deepgemm() -> bool:
    """Check optional runtime packages without registering a native extension."""
    return _deepgemm_module_name() is not None and importlib.util.find_spec("tilelang") is not None


@cache
def load_deepgemm():
    """Load once per worker from the installed Ascend operator distribution."""
    import torch_npu  # noqa: F401 -- load NPU shared libraries before the extension
    from vllm import envs as vllm_envs

    # Both forks register global pybind11 types. Do not load two extensions
    # into one process, even if the other package also targets NPU.
    name = _deepgemm_module_name()
    if name is None:
        raise RuntimeError("Install the external DeepGEMM-Ascend wheel for this image's Torch and CANN.")
    if name != "deep_gemm" and "deep_gemm" in sys.modules:
        raise RuntimeError("A second DeepGEMM extension cannot be loaded in the same worker.")
    cache_paths = os.environ.get("DG_JIT_CACHE_DIR") or os.environ.get("DJ_JIT_CACHE_DIR")
    if not cache_paths:
        cache_dir = Path(vllm_envs.VLLM_CACHE_ROOT) / "deep_gemm" / "ascend"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_paths = str(cache_dir)
    from vllm_ascend.third_party.flashmla._load import external_flashmla_root

    flashmla_root = external_flashmla_root()
    if flashmla_root is not None:
        projection_cache = flashmla_root / "flashmla_projection_cache"
        if projection_cache.is_dir():
            cache_paths = f"{cache_paths}{os.pathsep}{projection_cache}"
    os.environ["DG_JIT_CACHE_DIR"] = cache_paths
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name == "tilelang":
            raise RuntimeError("Install the TileLang runtime required by the external DeepGEMM-Ascend wheel.") from exc
        raise
    logger.info("Loaded external NPU DeepGEMM %s from %s", module.__version__, module.__file__)
    return module
