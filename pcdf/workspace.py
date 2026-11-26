"""分块工作区：限制求解阶段的临时内存。

调用方请求的工作区按 ``grid_block`` 个格点一批处理；求解不在
(格点 x 阈值) 上建稠密全局系统，临时缓冲在各批之间复用。新一轮增加
阈值只改变 n_knots，分块方式不变，临时内存保持
O(grid_block * n_knots + n_knots * 单格点约束行数)。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Workspace:
    """调用方请求的分块工作区。"""

    grid_block: int = 8
    _scratch: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        if not isinstance(self.grid_block, int) or self.grid_block < 1:
            raise ValueError("grid_block 必须为正整数")

    def borrow(self, key: str, shape: tuple) -> np.ndarray:
        """借出一块指定形状的临时数组（形状不变时跨批复用）。"""
        arr = self._scratch.get(key)
        if arr is None or arr.shape != shape:
            arr = np.zeros(shape, dtype=float)
            self._scratch[key] = arr
        else:
            arr.fill(0.0)
        return arr

    def estimate(self, n_knots: int, max_rows: int) -> dict:
        """估算求解阶段临时内存上界（字节）。"""
        block = self.grid_block * n_knots * 8
        per_grid = n_knots * max(1, max_rows) * 8
        return {
            "grid_block": self.grid_block,
            "block_bytes": block,
            "per_grid_bytes": per_grid,
            "total_bytes": block + per_grid,
        }
