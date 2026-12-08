# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend FlashMLA dispatcher and Python calling interface."""

from . import fused_norm_rope_attn_rope_cast
from ._load import (
    AVAILABLE,
    LIBRARY_PATH,
    OPERATOR_NAMES,
    UNAVAILABLE_REASON,
    is_flashmla_available,
)


def _raise_flashmla_unavailable(*_args, **_kwargs):
    raise RuntimeError(UNAVAILABLE_REASON or "FlashMLA is not available")


if is_flashmla_available():
    from .flash_mla_interface import (  # noqa: F401
        FlashMLASchedMeta,
        flash_mla_sparse_fwd,
        flash_mla_with_kvcache,
        get_mla_metadata,
    )
    from .fused_norm_rope_attn_rope_cast import (  # noqa: F401
        decode,
        permute_q_b_proj,
        permute_wv_proj,
        prefill,
    )
else:

    class FlashMLASchedMeta:  # type: ignore[no-redef]
        """Placeholder so that annotations and isinstance checks keep working."""

    flash_mla_sparse_fwd = flash_mla_with_kvcache = get_mla_metadata = _raise_flashmla_unavailable
    prefill = decode = permute_q_b_proj = permute_wv_proj = _raise_flashmla_unavailable

__all__ = [
    "AVAILABLE",
    "LIBRARY_PATH",
    "OPERATOR_NAMES",
    "UNAVAILABLE_REASON",
    "FlashMLASchedMeta",
    "decode",
    "flash_mla_sparse_fwd",
    "flash_mla_with_kvcache",
    "fused_norm_rope_attn_rope_cast",
    "get_mla_metadata",
    "is_flashmla_available",
    "permute_q_b_proj",
    "permute_wv_proj",
    "prefill",
]
