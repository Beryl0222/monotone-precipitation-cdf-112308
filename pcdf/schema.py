"""交换资料的读取与校验。

资料约定（详见 README）：

- ``knots`` 为所有可交付结果共享的端点，首端点为 0（零雨原子位置），
  末端 CDF 恒为 1（总质量为一）。
- ``heads`` / ``amendments`` 每行：``[格点, 头, 修订, 阈值, 累计概率, 软权重]``；
  权重为 null 表示硬等式，否则为正的软权重。阈值必须是共享端点。
- ``observations`` 每行：``[格点, 类型, 下界, 上界]``；``atom`` 为零雨原子
  （正好为零），``interval`` 为 (l, h]，``below`` 为 [0, h]（含零雨原子）。
- ``thresholds`` 为发布端查询超过概率的新阈值。
- ``seeds`` 每行：``[格点, 观测序号, 权重]``，给出该格点内第几条观测在似然中
  的权重（缺省为 1）。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


class SchemaError(ValueError):
    """交换资料结构或数值不合法。"""


@dataclass(frozen=True)
class HeadRow:
    """一行概率约束：某头在某共享端点上的累计概率。

    ``weight`` 为 None 表示硬等式，否则为正的软权重。
    """

    grid: str
    head: str
    revision: int
    threshold: float
    value: float
    weight: float | None
    source: str  # 'heads' | 'amendments'
    ordinal: int  # 在原始资料中的行号

    @property
    def is_hard(self) -> bool:
        return self.weight is None


@dataclass(frozen=True)
class Observation:
    """一条删失观测。

    ``kind`` 为 ``atom``（正好零）、``interval``（(low, high]）或
    ``below``（[0, high]，含零雨原子）。``ordinal`` 为格点内观测序号，
    ``seeds`` 以此引用。
    """

    grid: str
    kind: str
    low: float
    high: float
    ordinal: int


@dataclass
class ExchangeData:
    """校验后的交换资料。"""

    knots: tuple
    grids: tuple
    rows: tuple  # HeadRow，含 heads 与 amendments
    observations: tuple  # Observation
    thresholds: tuple
    obs_weights: dict  # (grid, 观测序号) -> 似然权重


def load_exchange(source) -> ExchangeData:
    """从路径或已解析的 dict 载入并校验交换资料。"""
    if isinstance(source, (str, Path)):
        raw = json.loads(Path(source).read_text(encoding="utf-8"))
    elif isinstance(source, dict):
        raw = source
    else:
        raise SchemaError(f"不支持的资料来源: {type(source)!r}")
    return parse_exchange(raw)


def parse_exchange(raw: dict) -> ExchangeData:
    """校验并整理交换资料。"""
    try:
        knots_raw = raw["knots"]
        grids_raw = raw["grid"]
        heads = raw["heads"]
        amendments = raw["amendments"]
        observations = raw["observations"]
        thresholds = raw["thresholds"]
        seeds = raw["seeds"]
    except KeyError as exc:
        raise SchemaError(f"缺少字段: {exc}") from exc

    knots = tuple(_as_float(x, "knots") for x in knots_raw)
    if len(knots) < 2:
        raise SchemaError("knots 至少需要两个端点")
    if knots[0] != 0.0:
        raise SchemaError("knots 首端点必须为 0（零雨原子位置）")
    if any(b <= a for a, b in zip(knots, knots[1:])):
        raise SchemaError("knots 必须严格递增")

    grids = tuple(str(g) for g in grids_raw)
    if not grids or len(set(grids)) != len(grids):
        raise SchemaError("grid 必须为非空且不含重复格点")
    gset = set(grids)
    kset = set(knots)

    rows = []
    seen = set()
    ordinal = 0
    for source, table in (("heads", heads), ("amendments", amendments)):
        for entry in table:
            rows.append(_parse_row(entry, source, ordinal, gset, kset, seen))
            ordinal += 1

    obs_list = []
    per_grid_count: dict[str, int] = {}
    for entry in observations:
        obs = _parse_observation(entry, gset, per_grid_count)
        obs_list.append(obs)
        per_grid_count[obs.grid] = obs.ordinal + 1

    query_thresholds = tuple(_as_float(t, "thresholds") for t in thresholds)
    for t in query_thresholds:
        if t < 0.0:
            raise SchemaError(f"查询阈值不能为负: {t}")

    obs_weights: dict[tuple[str, int], float] = {}
    for entry in seeds:
        if len(entry) != 3:
            raise SchemaError(f"seeds 行应有 3 个字段: {entry!r}")
        grid, obs_ordinal, weight = entry
        if grid not in gset:
            raise SchemaError(f"seeds 引用未知格点: {grid!r}")
        if not isinstance(obs_ordinal, int) or isinstance(obs_ordinal, bool) or obs_ordinal < 0:
            raise SchemaError(f"seeds 观测序号必须为不小于 0 的整数: {obs_ordinal!r}")
        if obs_ordinal >= per_grid_count.get(grid, 0):
            raise SchemaError(f"seeds 引用了 {grid} 不存在的观测序号 {obs_ordinal}")
        weight = _as_float(weight, "seeds 权重")
        if weight < 0.0:
            raise SchemaError("seeds 观测权重不能为负")
        if (grid, obs_ordinal) in obs_weights:
            raise SchemaError(f"重复 seed: {(grid, obs_ordinal)}")
        obs_weights[(grid, obs_ordinal)] = weight

    return ExchangeData(
        knots=knots,
        grids=grids,
        rows=tuple(rows),
        observations=tuple(obs_list),
        thresholds=query_thresholds,
        obs_weights=obs_weights,
    )


def _as_float(value, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SchemaError(f"{what} 必须为数值: {value!r}")
    return float(value)


def _parse_row(entry, source: str, ordinal: int, gset: set, kset: set, seen: set) -> HeadRow:
    if len(entry) != 6:
        raise SchemaError(f"{source} 行应有 6 个字段: {entry!r}")
    grid, head, revision, threshold, value, weight = entry
    if grid not in gset:
        raise SchemaError(f"未知格点: {grid!r}")
    if not isinstance(head, str) or not head:
        raise SchemaError(f"头名必须为非空字符串: {head!r}")
    if not isinstance(revision, int) or isinstance(revision, bool) or revision < 1:
        raise SchemaError(f"修订必须为不小于 1 的整数: {revision!r}")
    threshold = _as_float(threshold, "阈值")
    if threshold not in kset:
        raise SchemaError(f"阈值 {threshold} 不是共享端点")
    value = _as_float(value, "累计概率")
    if not 0.0 <= value <= 1.0:
        raise SchemaError(f"累计概率必须在 [0, 1]: {value}")
    if weight is not None:
        weight = _as_float(weight, "软权重")
        if not weight > 0.0:
            raise SchemaError(f"软权重必须为正数: {weight}")
    key = (grid, head, threshold, revision)
    if key in seen:
        raise SchemaError(f"重复约束行（同格点/头/阈值/修订）: {key}")
    seen.add(key)
    return HeadRow(grid, head, revision, threshold, value, weight, source, ordinal)


def _parse_observation(entry, gset: set, per_grid_count: dict) -> Observation:
    if len(entry) != 4:
        raise SchemaError(f"observations 行应有 4 个字段: {entry!r}")
    grid, kind, low, high = entry
    if grid not in gset:
        raise SchemaError(f"未知格点: {grid!r}")
    low = _as_float(low, "观测下界")
    high = _as_float(high, "观测上界")
    if kind == "atom":
        if low != 0.0 or high != 0.0:
            raise SchemaError(f"atom 观测的区间必须为 [0, 0]: {entry!r}")
    elif kind == "interval":
        if not 0.0 <= low < high:
            raise SchemaError(f"interval 观测需满足 0 <= l < h: {entry!r}")
    elif kind == "below":
        if low != 0.0 or not high > 0.0:
            raise SchemaError(f"below 观测需为 [0, h] 且 h > 0: {entry!r}")
    else:
        raise SchemaError(f"未知观测类型: {kind!r}")
    ordinal = per_grid_count.get(grid, 0)
    return Observation(grid, kind, low, high, ordinal)
