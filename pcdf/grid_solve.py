"""单格点有界 CDF 拼接与可识别性分析。

数学结构
--------
交付分布为共享端点 knots 上的分段线性 CDF：``F_k = F(t_k)``，满足
``0 <= F_0 <= ... <= F_{n-1} = 1``（非负、单调、总质量为一）。
硬行（权重为 null）固定 ``F_k``；软行以权重 w 进入最小二次偏差目标

    min  sum_r w_r * (F_{k(r)} - p_r) ** 2 。

这是带钉住点的加权保序回归，用带钉住块的 PAVA 求解。无约束端点不出现在
目标中，只受单调性限制，其取值构成不可识别区间：对这类端点交付插值典范值，
并对任何线性查询给出其在最优解集上的范围，而不是把缺失输入当成零概率。

导数取实际交付分支：被活跃约束锁定的软行，其交付值随所在池化块的加权均值
移动（导数为 w_r / W_block），不能沿用旧头各自的局部导数；钉住块上的软行
导数为零。每个格点同时给出切换边界的适用域不等式。
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

_TOL = 1e-9


class Infeasible(RuntimeError):
    """硬概率或硬总质量约束互相矛盾，拒绝该格点的正式分布。"""


@dataclass(frozen=True)
class MergedRow:
    """按 (头, 阈值) 取最新修订后的一行概率约束。"""

    head: str
    revision: int
    knot: int
    threshold: float
    value: float
    weight: float | None
    source_ordinal: int  # 原始资料行号
    ordinal: int  # 格点内约束行序号（导数列以此对齐）
    overridden: bool  # 被同端点硬行或结构约束压住，不影响解
    note: str  # '', 'overridden_by_hard', 'shadowed_by_total_mass',
    #          'ambiguous_pin', 'redundant_with_total_mass'

    @property
    def is_hard(self) -> bool:
        return self.weight is None


@dataclass(frozen=True)
class Block:
    """保序回归交付的一个池化块：块内端点共享同一交付值。"""

    knots: tuple  # 端点下标
    pinned: bool  # 是否被硬等式或结构约束钉住
    value: float
    weight: float  # 软权重和（钉住块为 0）
    pin_row: int | None  # 钉住该块的硬行序号（结构钉住为 None）


@dataclass(frozen=True)
class FreeRun:
    """一段无约束端点：仅受单调性限制，取值范围为 [lo, hi]。"""

    start: int
    end: int
    lo: float
    hi: float
    left_kept: int | None
    right_kept: int


@dataclass(frozen=True)
class DomainInequality:
    """当前交付分支适用域的一条边界（切换边界）。

    当 ``const + sum(coeffs[r] * p_r) >= 0`` 成立时活动约束集不变；``slack``
    为当前取值，接近 0 表示位于切换边界，梯度只在该侧有效。
    """

    kind: str  # 'block_order' | 'block_prefix'
    description: str
    const: float
    coeffs: tuple  # (约束行序号, 系数) 的有序对
    slack: float


@dataclass(eq=False)
class GridSolution:
    """单格点求解结果：交付 CDF、可识别区间、导数与适用域。"""

    grid: str
    status: str  # 'accepted' | 'rejected'
    reason: str | None
    knots: np.ndarray
    F: np.ndarray | None  # 交付的典范 CDF（不可识别端点取插值典范值）
    knot_lo: np.ndarray | None  # 各端点在最优解集上的下界
    knot_hi: np.ndarray | None  # 各端点在最优解集上的上界
    kept_mask: np.ndarray | None  # 端点是否被目标/钉住唯一确定
    blocks: tuple
    free_runs: tuple
    rows: tuple  # MergedRow，按 (端点, 头) 排序
    deriv: np.ndarray | None  # D[k, r] = d F_k / d p_r，取实际交付分支
    domain: tuple  # DomainInequality 列表
    objective: float  # 最小二次偏差（按行权重）
    revisions: dict  # 该格点分布实际使用的 {头: 修订}

    @classmethod
    def rejected(cls, grid: str, knots, reason: str) -> "GridSolution":
        return cls(
            grid=grid,
            status="rejected",
            reason=reason,
            knots=np.asarray(knots, dtype=float),
            F=None,
            knot_lo=None,
            knot_hi=None,
            kept_mask=None,
            blocks=(),
            free_runs=(),
            rows=(),
            deriv=None,
            domain=(),
            objective=float("nan"),
            revisions={},
        )

    @property
    def hard_rows(self) -> tuple:
        return tuple(r for r in self.rows if r.is_hard)

    @property
    def soft_rows(self) -> tuple:
        return tuple(r for r in self.rows if not r.is_hard)


@dataclass
class _PavaBlock:
    members: list  # kept 位置（哨兵为 -1）
    pinned: bool
    value: float
    sum_w: float
    sum_wx: float
    pin_row: int | None


def _merge_block(left: _PavaBlock, right: _PavaBlock) -> _PavaBlock:
    members = left.members + right.members
    if left.pinned and right.pinned:
        if abs(left.value - right.value) > _TOL:
            raise Infeasible(f"钉住约束互相矛盾: {left.value:g} 与 {right.value:g}")
        pin_row = left.pin_row if left.pin_row is not None else right.pin_row
        return _PavaBlock(members, True, left.value, 0.0, 0.0, pin_row)
    if left.pinned or right.pinned:
        p = left if left.pinned else right
        return _PavaBlock(members, True, p.value, 0.0, 0.0, p.pin_row)
    sw = left.sum_w + right.sum_w
    sx = left.sum_wx + right.sum_wx
    return _PavaBlock(members, False, sx / sw, sw, sx, None)


def _pava(kept, pin, pin_row_of, W, mu):
    """带钉住块与 0 下界哨兵的加权 PAVA。"""
    blocks = [_PavaBlock([-1], True, 0.0, 0.0, 0.0, None)]
    for pos, k in enumerate(kept):
        if k in pin:
            b = _PavaBlock([pos], True, pin[k], 0.0, 0.0, pin_row_of.get(k))
        else:
            w = W[k]
            b = _PavaBlock([pos], False, mu[k], w, w * mu[k], None)
        blocks.append(b)
        while len(blocks) >= 2 and blocks[-2].value > blocks[-1].value + _TOL:
            right = blocks.pop()
            left = blocks.pop()
            blocks.append(_merge_block(left, right))
    return blocks


def solve_grid(knots, grid: str, rows, workspace=None) -> GridSolution:
    """求解单格点的有界拼接 CDF。

    ``rows`` 为该格点的全部概率约束行（含各修订）。硬约束矛盾时抛
    :class:`Infeasible`，由调用方决定拒绝该格点。
    """
    knots = np.asarray(knots, dtype=float)
    n = knots.size
    knot_of = {float(t): i for i, t in enumerate(knots)}

    # 1) 修订合并：同一 (头, 阈值) 以最大修订为准
    best: dict = {}
    for r in rows:
        key = (r.head, float(r.threshold))
        cur = best.get(key)
        if cur is None or r.revision > cur.revision:
            best[key] = r
    winners = sorted(
        best.values(), key=lambda r: (knot_of[float(r.threshold)], r.head, r.revision)
    )
    merged = [
        MergedRow(
            head=r.head,
            revision=r.revision,
            knot=knot_of[float(r.threshold)],
            threshold=float(r.threshold),
            value=float(r.value),
            weight=r.weight,
            source_ordinal=r.ordinal,
            ordinal=i,
            overridden=False,
            note="",
        )
        for i, r in enumerate(winners)
    ]

    # 2) 硬约束预检：冲突则拒绝该格点
    hard_at: dict[int, list] = {}
    for row in merged:
        if row.is_hard:
            hard_at.setdefault(row.knot, []).append(row)
    pin: dict[int, float] = {}
    for k, rs in hard_at.items():
        v0 = rs[0].value
        for r in rs[1:]:
            if abs(r.value - v0) > _TOL:
                detail = ", ".join(
                    f"{x.head} 修订{x.revision} 给 {x.value:g}" for x in rs
                )
                raise Infeasible(f"端点 t={knots[k]:g} 上硬概率冲突: {detail}")
        pin[k] = v0
    for k, v in pin.items():
        if v < -_TOL or v > 1.0 + _TOL:
            raise Infeasible(f"端点 t={knots[k]:g} 的硬概率 {v:g} 越出 [0, 1]")
    ordered = sorted(pin)
    for a, b in zip(ordered, ordered[1:]):
        if pin[a] > pin[b] + _TOL:
            raise Infeasible(
                f"硬概率与单调性矛盾: F({knots[a]:g})={pin[a]:g} > "
                f"F({knots[b]:g})={pin[b]:g}"
            )
    top = n - 1
    if top in pin and abs(pin[top] - 1.0) > _TOL:
        raise Infeasible(
            f"硬总质量矛盾: 顶端 t={knots[top]:g} 必须为 1, 得到 {pin[top]:g}"
        )
    hard_pin_knots = set(pin)
    pin[top] = 1.0  # 结构约束：总质量为一
    # 顶端硬行与总质量结构重复，不作为独立钉住来源
    pin_row_of = {
        k: (rs[0].ordinal if len(rs) == 1 else None)
        for k, rs in hard_at.items()
        if k != top
    }

    # 3) 标记被压住的行；软行按端点合并
    final_rows = []
    for row in merged:
        note = ""
        overridden = False
        if row.is_hard:
            if row.knot == top:
                note = "redundant_with_total_mass"
            elif len(hard_at[row.knot]) > 1:
                note = "ambiguous_pin"
        elif row.knot in pin:
            overridden = True
            note = (
                "overridden_by_hard"
                if row.knot in hard_pin_knots
                else "shadowed_by_total_mass"
            )
        final_rows.append(replace(row, overridden=overridden, note=note))
    rows = final_rows

    rows_at_knot: dict[int, list] = {}
    for row in rows:
        if not row.is_hard and not row.overridden:
            rows_at_knot.setdefault(row.knot, []).append(row.ordinal)
    W: dict[int, float] = {}
    mu: dict[int, float] = {}
    for k, ridx in rows_at_knot.items():
        wsum = sum(rows[r].weight for r in ridx)
        W[k] = wsum
        mu[k] = sum(rows[r].weight * rows[r].value for r in ridx) / wsum

    # 4) 带钉住块的 PAVA（含 0 下界哨兵与顶端钉 1）
    kept = sorted(set(pin) | set(W))
    pblocks = _pava(kept, pin, pin_row_of, W, mu)
    value_of: dict[int, float] = {}
    kept_mask = np.zeros(n, dtype=bool)
    blocks = []
    for pb in pblocks:
        ks = tuple(kept[pos] for pos in pb.members if pos >= 0)
        if not ks:
            continue  # 纯哨兵块
        for k in ks:
            value_of[k] = pb.value
            kept_mask[k] = True
        blocks.append(
            Block(
                knots=ks,
                pinned=pb.pinned,
                value=pb.value,
                weight=pb.sum_w,
                pin_row=pb.pin_row,
            )
        )

    # 5) 自由段、典范值与端点范围
    if workspace is not None:
        F = workspace.borrow("F", (n,))
    else:
        F = np.zeros(n)
    for k, v in value_of.items():
        F[k] = v
    free_runs = []
    f = 0
    while f < n:
        if kept_mask[f]:
            f += 1
            continue
        start = f
        while f < n and not kept_mask[f]:
            f += 1
        end = f - 1
        left = start - 1 if start > 0 else None
        right = f  # 顶端总是被钉住，右锚点必然存在
        lo = 0.0 if left is None else value_of[left]
        hi = value_of[right]
        free_runs.append(
            FreeRun(start=start, end=end, lo=lo, hi=hi, left_kept=left, right_kept=right)
        )
        if left is None:
            for k in range(start, end + 1):
                F[k] = 0.5 * hi  # 左端只受 0 下界限制：取不可识别区间中点
        else:
            span = knots[right] - knots[left]
            for k in range(start, end + 1):
                s = (knots[k] - knots[left]) / span
                F[k] = (1.0 - s) * lo + s * hi
    knot_lo = np.zeros(n)
    knot_hi = np.zeros(n)
    for k, v in value_of.items():
        knot_lo[k] = knot_hi[k] = v
    for run in free_runs:
        for k in range(run.start, run.end + 1):
            knot_lo[k] = run.lo
            knot_hi[k] = run.hi

    # 6) 交付分支的导数 D[k, r] = d F_k / d p_r
    m = len(rows)
    if workspace is not None:
        D = workspace.borrow("D", (n, m))
    else:
        D = np.zeros((n, m))
    weights = np.array([r.weight if not r.is_hard else 0.0 for r in rows])
    for pb in pblocks:
        member_knots = [kept[pos] for pos in pb.members if pos >= 0]
        if not member_knots:
            continue
        if pb.pinned:
            if pb.pin_row is not None:
                for k in member_knots:
                    D[k, pb.pin_row] = 1.0
            continue
        ridx = [r for k in member_knots for r in rows_at_knot.get(k, ())]
        for k in member_knots:
            for r in ridx:
                D[k, r] = weights[r] / pb.sum_w
    for run in free_runs:
        for k in range(run.start, run.end + 1):
            if run.left_kept is None:
                D[k, :] = 0.5 * D[run.right_kept, :]
            else:
                span = knots[run.right_kept] - knots[run.left_kept]
                s = (knots[k] - knots[run.left_kept]) / span
                D[k, :] = (1.0 - s) * D[run.left_kept, :] + s * D[run.right_kept, :]

    # 7) 切换边界的适用域不等式
    domain = []
    for left, right in zip(pblocks, pblocks[1:]):
        const = 0.0
        coeffs: dict[int, float] = {}
        for pb, sign in ((left, -1.0), (right, 1.0)):
            if pb.pinned:
                if pb.pin_row is not None:
                    coeffs[pb.pin_row] = coeffs.get(pb.pin_row, 0.0) + sign
                else:
                    const += sign * pb.value
            else:
                for pos in pb.members:
                    for r in rows_at_knot.get(kept[pos], ()):
                        coeffs[r] = coeffs.get(r, 0.0) + sign * weights[r] / pb.sum_w
        domain.append(
            DomainInequality(
                kind="block_order",
                description=(
                    f"保序块顺序: {_block_desc(left, kept, knots, rows)} 的交付值"
                    f"不得超过 {_block_desc(right, kept, knots, rows)}"
                ),
                const=const,
                coeffs=tuple(sorted(coeffs.items())),
                slack=right.value - left.value,
            )
        )
    for pb in pblocks:
        if pb.pinned or len(pb.members) < 2:
            continue
        Wb = pb.sum_w
        block_rows = [r for pos in pb.members for r in rows_at_knot.get(kept[pos], ())]
        prefix_rows: list = []
        prefix_w = 0.0
        for pos in pb.members[:-1]:
            k = kept[pos]
            prefix_rows.extend(rows_at_knot.get(k, ()))
            prefix_w += W[k]
            in_prefix = set(prefix_rows)
            coeffs = {}
            for r in prefix_rows:
                coeffs[r] = weights[r] * (1.0 / prefix_w - 1.0 / Wb)
            for r in block_rows:
                if r not in in_prefix:
                    coeffs[r] = coeffs.get(r, 0.0) - weights[r] / Wb
            avg_p = sum(weights[r] * rows[r].value for r in prefix_rows) / prefix_w
            domain.append(
                DomainInequality(
                    kind="block_prefix",
                    description=(
                        f"块内前缀约束: 端点 "
                        f"{[float(knots[kept[p]]) for p in pb.members]} 的池化块内, "
                        f"前缀均值不得低于块均值 {pb.value:.6g}"
                    ),
                    const=0.0,
                    coeffs=tuple(sorted(coeffs.items())),
                    slack=avg_p - pb.value,
                )
            )

    # 8) 目标值与分布修订
    objective = 0.0
    for row in rows:
        if not row.is_hard:
            objective += row.weight * (float(F[row.knot]) - row.value) ** 2
    revisions: dict[str, int] = {}
    for row in rows:
        revisions[row.head] = max(revisions.get(row.head, 0), row.revision)

    return GridSolution(
        grid=grid,
        status="accepted",
        reason=None,
        knots=knots,
        F=F.copy(),
        knot_lo=knot_lo,
        knot_hi=knot_hi,
        kept_mask=kept_mask,
        blocks=tuple(blocks),
        free_runs=tuple(free_runs),
        rows=tuple(rows),
        deriv=D.copy(),
        domain=tuple(domain),
        objective=objective,
        revisions=revisions,
    )


def _block_desc(pb: _PavaBlock, kept, knots, rows) -> str:
    if pb.pinned:
        if pb.pin_row is not None:
            row = rows[pb.pin_row]
            return f"钉住块(头 {row.head}@t={knots[row.knot]:g}, 值 {pb.value:.6g})"
        return f"结构钉住块(值 {pb.value:.6g})"
    ks = [float(knots[kept[p]]) for p in pb.members]
    return f"软块(端点 {ks}, 均值 {pb.value:.6g})"


def linear_range(sol: GridSolution, coeffs: dict) -> tuple:
    """线性查询 ``sum(coeffs[k] * F_k)`` 在最优解集上的范围 [lo, hi]。

    最优解集为：被目标或钉住唯一确定的端点取交付值，无约束段在其单调
    链多面体 ``lo <= x_1 <= ... <= x_m <= hi`` 内任意取值。
    """
    lo = hi = 0.0
    F = sol.F
    kept_mask = sol.kept_mask
    for k, ck in coeffs.items():
        if kept_mask[k]:
            lo += ck * F[k]
            hi += ck * F[k]
    for run in sol.free_runs:
        d = [coeffs.get(k, 0.0) for k in range(run.start, run.end + 1)]
        total = sum(d)
        suf = 0.0
        max_suf = 0.0
        min_suf = 0.0
        for x in reversed(d):
            suf += x
            max_suf = max(max_suf, suf)
            min_suf = min(min_suf, suf)
        lo += run.lo * total + (run.hi - run.lo) * min_suf
        hi += run.lo * total + (run.hi - run.lo) * max_suf
    return float(lo), float(hi)


def interp_coeffs(knots, t: float) -> dict:
    """分段线性 CDF 在阈值 t 处的取值系数（对端点值 F_k）。"""
    knots = np.asarray(knots, dtype=float)
    if t < 0.0:
        raise ValueError(f"阈值不能为负: {t}")
    if t <= knots[0]:
        return {0: 1.0}
    if t >= knots[-1]:
        return {len(knots) - 1: 1.0}
    i = int(np.searchsorted(knots, t, side="right")) - 1
    s = (t - knots[i]) / (knots[i + 1] - knots[i])
    if s == 0.0:
        return {i: 1.0}
    return {i: 1.0 - s, i + 1: s}


def obs_coeffs(knots, obs) -> dict:
    """观测概率对端点值 F_k 的系数，遵从观测编码契约。

    - ``atom``：正好零，概率为零雨原子 F_0；
    - ``interval``：(l, h]，概率为 F(h) - F(l)，零点原子不计入；
    - ``below``：[0, h]，概率为 F(h)，含零雨原子。
    """
    if obs.kind == "atom":
        return {0: 1.0}
    if obs.kind == "below":
        return interp_coeffs(knots, obs.high)
    high = interp_coeffs(knots, obs.high)
    low = interp_coeffs(knots, obs.low)
    coeffs = dict(high)
    for k, v in low.items():
        coeffs[k] = coeffs.get(k, 0.0) - v
    return {k: v for k, v in coeffs.items() if v != 0.0}
