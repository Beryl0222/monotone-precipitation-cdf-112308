"""面向训练与发布的 CDF 算子。

同一个算子服务两条链路：

- 发布（:meth:`CDFOperator.release`）：在用户选择的新阈值上查询超过概率，
  查询对应它看到的整条可交付 CDF；
- 校准（:meth:`CDFOperator.calibrate`）：零雨原子与区间观测分别进入似然，
  返回损失与对格点概率分数的梯度。梯度取实际交付的分支，并以适用域
  不等式交代切换边界；不可识别口径不用于推进训练。

求解按分块工作区进行，不在 (格点 x 阈值) 上建稠密全局系统；硬约束冲突的
格点被拒绝，其余格点照常交付发布。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .grid_solve import (
    _TOL,
    DomainInequality,
    GridSolution,
    Infeasible,
    interp_coeffs,
    linear_range,
    obs_coeffs,
    solve_grid,
)
from .schema import ExchangeData, load_exchange
from .workspace import Workspace


@dataclass
class ParamInfo:
    """一个可校准参数：一行概率约束的模型分数 p（硬行也会列出）。

    硬行的交付值被钉在其分数上，导数取实际交付分支；被压住的软行
    （``active=False``）梯度恒为零。
    """

    index: int
    grid: str
    head: str
    revision: int
    threshold: float
    kind: str  # 'hard' | 'soft'
    weight: float | None
    value: float
    local: int  # 格点内约束行序号
    active: bool
    note: str


@dataclass
class SolveResult:
    """全部格点的求解结果。"""

    data: ExchangeData
    grids: dict  # grid -> GridSolution
    params: list  # ParamInfo，梯度向量以此对齐
    param_offset: dict  # grid -> (起始下标, 个数)
    workspace: Workspace

    @property
    def accepted(self) -> dict:
        return {g: s for g, s in self.grids.items() if s.status == "accepted"}

    @property
    def rejected(self) -> dict:
        return {g: s.reason for g, s in self.grids.items() if s.status != "accepted"}


@dataclass
class ObsFeedback:
    """一条观测在似然中的反馈。"""

    ordinal: int  # 全局观测序号
    grid: str
    kind: str
    low: float
    high: float
    weight: float
    status: str  # 'used' | 'zero_probability' | 'unidentifiable' | 'grid_rejected'
    probability: float | None
    probability_range: tuple | None
    loss: float | None
    detail: str


@dataclass
class CalibrationResult:
    """校准端回传：损失、梯度与适用域。"""

    loss: float
    gradient: np.ndarray  # 与 params 对齐
    params: list
    observations: list  # ObsFeedback
    stable: bool  # 活动约束集是否稳定（无切换边界被贴住）
    tight: list  # (grid, DomainInequality)：当前贴住的切换边界
    usable: bool  # 是否存在可用于训练的观测


@dataclass
class Exceedance:
    """新阈值上的超过概率查询结果（对应整条可交付 CDF）。"""

    threshold: float
    cdf: float
    cdf_range: tuple
    exceed: float
    exceed_range: tuple
    unique: bool


@dataclass
class ReleaseResult:
    """发布端结果：被接受格点的超过概率与被拒绝格点的原因。"""

    grids: dict  # grid -> [Exceedance]
    rejected: dict  # grid -> 拒绝原因


@dataclass
class ContributingRow:
    """决定某条观测概率的一行约束。"""

    head: str
    revision: int
    threshold: float
    value: float
    weight: float | None
    role: str  # 'hard' | 'soft' | 'soft_overridden'


@dataclass
class CalibratableParam:
    """对某条观测概率有可校准导数的参数。"""

    param: int
    head: str
    revision: int
    threshold: float
    kind: str
    derivative: float


@dataclass
class ObsAudit:
    """对照原始区间观测的回查：交付概率、所在分布修订与可校准参数。"""

    ordinal: int
    grid: str
    kind: str
    low: float
    high: float
    weight: float
    status: str
    probability: float | None
    probability_range: tuple | None
    revisions: dict  # 它所在的分布修订 {头: 修订}
    contributing: tuple  # ContributingRow
    calibratable: tuple  # CalibratableParam
    detail: str


@dataclass
class _ObsEval:
    status: str
    probability: float | None = None
    probability_range: tuple | None = None
    loss: float | None = None
    detail: str = ""
    coeffs: dict | None = None
    deriv: np.ndarray | None = None


class CDFOperator:
    """降水概率产品的有界 CDF 拼接算子（训练与发布共用）。"""

    def __init__(self, data: ExchangeData):
        self.data = data
        self.knots = np.asarray(data.knots, dtype=float)

    @classmethod
    def from_exchange(cls, source) -> "CDFOperator":
        return cls(load_exchange(source))

    # ------------------------------------------------------------------ solve
    def solve(self, workspace: Workspace | None = None) -> SolveResult:
        """分块求解全部格点；硬约束冲突的格点被拒绝，其余照常交付。"""
        ws = workspace or Workspace()
        grids: dict[str, GridSolution] = {}
        params: list[ParamInfo] = []
        offsets: dict[str, tuple] = {}
        names = list(self.data.grids)
        for i in range(0, len(names), ws.grid_block):
            for name in names[i : i + ws.grid_block]:
                rows = [r for r in self.data.rows if r.grid == name]
                try:
                    sol = solve_grid(self.knots, name, rows, workspace=ws)
                except Infeasible as exc:
                    sol = GridSolution.rejected(name, self.knots, str(exc))
                grids[name] = sol
                offsets[name] = (len(params), len(sol.rows))
                for row in sol.rows:
                    params.append(
                        ParamInfo(
                            index=len(params),
                            grid=name,
                            head=row.head,
                            revision=row.revision,
                            threshold=row.threshold,
                            kind="hard" if row.is_hard else "soft",
                            weight=row.weight,
                            value=row.value,
                            local=row.ordinal,
                            active=_is_active(row),
                            note=row.note,
                        )
                    )
        return SolveResult(
            data=self.data,
            grids=grids,
            params=params,
            param_offset=offsets,
            workspace=ws,
        )

    # --------------------------------------------------------------- release
    def release(self, result: SolveResult, thresholds=None) -> ReleaseResult:
        """在用户选择的新阈值上查询超过概率（对应整条可交付 CDF）。

        区间端点是否含零遵从观测编码契约：超过概率为 P(X > t) = 1 - F(t)，
        阈值 0 处为零雨原子之外的概率。不可识别的查询只给范围。
        """
        thresholds = self.data.thresholds if thresholds is None else thresholds
        grids_out: dict[str, list] = {}
        rejected: dict[str, str] = {}
        for name, gsol in result.grids.items():
            if gsol.status != "accepted":
                rejected[name] = gsol.reason
                continue
            entries = []
            for t in thresholds:
                t = float(t)
                if t < 0.0:
                    raise ValueError(f"查询阈值不能为负: {t}")
                c = interp_coeffs(self.knots, t)
                lo, hi = linear_range(gsol, c)
                fval = float(sum(ck * gsol.F[k] for k, ck in c.items()))
                entries.append(
                    Exceedance(
                        threshold=t,
                        cdf=fval,
                        cdf_range=(lo, hi),
                        exceed=1.0 - fval,
                        exceed_range=(1.0 - hi, 1.0 - lo),
                        unique=(hi - lo) <= _TOL,
                    )
                )
            grids_out[name] = entries
        return ReleaseResult(grids=grids_out, rejected=rejected)

    # ------------------------------------------------------------- calibrate
    def calibrate(self, result: SolveResult) -> CalibrationResult:
        """以零雨原子与区间观测分别进入似然，返回损失与梯度。

        只用实际唯一确定的观测概率；概率为零的真实观测明确表示无可用
        有限对数损失（不擅加概率地板）；不可识别口径不用于推进训练。
        梯度取实际交付分支；若有切换边界被贴住（``stable=False``），
        梯度只在该侧有效，``tight`` 给出适用域边界。
        """
        grad = np.zeros(len(result.params))
        loss = 0.0
        feedbacks: list[ObsFeedback] = []
        usable = False
        for gi, obs in enumerate(self.data.observations):
            gsol = result.grids[obs.grid]
            weight = self.data.obs_weights.get((obs.grid, obs.ordinal), 1.0)
            ev = self._obs_eval(gsol, obs, weight)
            feedbacks.append(
                ObsFeedback(
                    ordinal=gi,
                    grid=obs.grid,
                    kind=obs.kind,
                    low=obs.low,
                    high=obs.high,
                    weight=weight,
                    status=ev.status,
                    probability=ev.probability,
                    probability_range=ev.probability_range,
                    loss=ev.loss,
                    detail=ev.detail,
                )
            )
            if ev.status == "used":
                usable = True
                loss += ev.loss
                base, count = result.param_offset[obs.grid]
                for r in range(count):
                    if ev.deriv[r] != 0.0:
                        grad[base + r] += -weight * ev.deriv[r] / ev.probability
        tight = []
        for name, gsol in result.grids.items():
            if gsol.status != "accepted":
                continue
            for ineq in gsol.domain:
                if ineq.slack <= _TOL:
                    tight.append((name, ineq))
        return CalibrationResult(
            loss=loss,
            gradient=grad,
            params=result.params,
            observations=feedbacks,
            stable=not tight,
            tight=tight,
            usable=usable,
        )

    # ----------------------------------------------------------------- audit
    def audit(self, result: SolveResult) -> list:
        """对照原始区间观测回查交付结果。

        每条观测给出：实际送出的累计概率（或范围）、它所在的分布修订、
        决定该概率的约束行，以及可以用哪些参数继续校准。
        """
        entries: list[ObsAudit] = []
        for gi, obs in enumerate(self.data.observations):
            gsol = result.grids[obs.grid]
            weight = self.data.obs_weights.get((obs.grid, obs.ordinal), 1.0)
            ev = self._obs_eval(gsol, obs, weight)
            contributing: list[ContributingRow] = []
            calibratable: list[CalibratableParam] = []
            revisions: dict[str, int] = {}
            if gsol.status == "accepted":
                revisions = dict(gsol.revisions)
                by_knot: dict[int, list] = {}
                for row in gsol.rows:
                    by_knot.setdefault(row.knot, []).append(row)
                for k, ck in sorted((ev.coeffs or {}).items()):
                    if abs(ck) <= _TOL:
                        continue
                    for row in by_knot.get(k, ()):
                        if row.is_hard:
                            role = "hard"
                        elif row.overridden:
                            role = "soft_overridden"
                        else:
                            role = "soft"
                        contributing.append(
                            ContributingRow(
                                head=row.head,
                                revision=row.revision,
                                threshold=row.threshold,
                                value=row.value,
                                weight=row.weight,
                                role=role,
                            )
                        )
                if ev.status == "used":
                    base, count = result.param_offset[obs.grid]
                    for r in range(count):
                        if abs(ev.deriv[r]) > _TOL:
                            p = result.params[base + r]
                            if p.active:
                                calibratable.append(
                                    CalibratableParam(
                                        param=p.index,
                                        head=p.head,
                                        revision=p.revision,
                                        threshold=p.threshold,
                                        kind=p.kind,
                                        derivative=float(ev.deriv[r]),
                                    )
                                )
            entries.append(
                ObsAudit(
                    ordinal=gi,
                    grid=obs.grid,
                    kind=obs.kind,
                    low=obs.low,
                    high=obs.high,
                    weight=weight,
                    status=ev.status,
                    probability=ev.probability,
                    probability_range=ev.probability_range,
                    revisions=revisions,
                    contributing=tuple(contributing),
                    calibratable=tuple(calibratable),
                    detail=ev.detail,
                )
            )
        return entries

    # ------------------------------------------------------------------ misc
    def _obs_eval(self, gsol: GridSolution, obs, weight: float) -> _ObsEval:
        """评估单条观测：状态、交付概率（或范围）、损失与局部导数。"""
        if gsol.status != "accepted":
            return _ObsEval(
                status="grid_rejected", detail=f"格点分布被拒绝: {gsol.reason}"
            )
        coeffs = obs_coeffs(self.knots, obs)
        lo, hi = linear_range(gsol, coeffs)
        if hi - lo > _TOL:
            return _ObsEval(
                status="unidentifiable",
                probability_range=(lo, hi),
                detail="最优解集不能共同确定该观测概率，只给范围；"
                "不可用不可识别口径继续训练",
                coeffs=coeffs,
            )
        q = float(sum(ck * gsol.F[k] for k, ck in coeffs.items()))
        if q <= 0.0:
            return _ObsEval(
                status="zero_probability",
                probability=0.0,
                detail="真实观测的交付概率为零，无可用有限对数损失；未擅加概率地板",
                coeffs=coeffs,
            )
        deriv = np.zeros(len(gsol.rows))
        for k, ck in coeffs.items():
            deriv += ck * gsol.deriv[k, :]
        return _ObsEval(
            status="used",
            probability=q,
            loss=-weight * math.log(q),
            coeffs=coeffs,
            deriv=deriv,
        )


def _is_active(row) -> bool:
    if row.is_hard:
        return row.note not in ("ambiguous_pin", "redundant_with_total_mass")
    return not row.overridden
