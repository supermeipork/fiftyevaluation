#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ConfusionTransposeD 的 numpy-only 参考实现。

官方 `samples/reference.py` 依赖 torch（懒加载，只为拿到 permute/reshape 语义）。
本地复刻环境若没有 torch，用本文件等价替代 —— 两者语义完全一致：

    transpose_first=True   →  x.transpose(perm).reshape(shape)
    transpose_first=False  →  x.reshape(shape).transpose(perm)

已用 data/cases50.json 里 50 个 y_shape 全量校验通过。
"""
import numpy as np

try:
    from ml_dtypes import bfloat16 as _bf16
except ImportError:
    _bf16 = None


def _to_np(x):
    if isinstance(x, np.ndarray):
        return x
    return np.asarray(x)


def impl(x, perm, shape, transpose_first):
    """与官方 impl 同签名、同语义、同 dtype。"""
    perm = list(perm.tolist() if isinstance(perm, np.ndarray) else perm)
    shape = list(shape.tolist() if isinstance(shape, np.ndarray) else shape)
    transpose_first = bool(
        transpose_first.item() if isinstance(transpose_first, np.ndarray)
        else transpose_first)

    x = _to_np(x)
    original_dtype = x.dtype

    if transpose_first:
        y = np.transpose(x, perm)
        y = np.reshape(y, shape)
    else:
        y = np.reshape(x, shape)
        y = np.transpose(y, perm)

    # 保 dtype（bfloat16 在 numpy 里没有原生类型，保持原 dtype 即可）
    if y.dtype != original_dtype:
        y = y.astype(original_dtype)
    return y
