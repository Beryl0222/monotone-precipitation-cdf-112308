"""CDF 算子的端到端与数值核对。"""
import json
import math
import unittest
from pathlib import Path

import numpy as np

from pcdf import CDFOperator, SchemaError, Workspace

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "exchange.json"


def make_data(*, knots=(0.0, 1.0, 2.0), grids=("g",), heads=(), amendments=(),
              observations=(), thresholds=(), seeds=()):
    return {
        "knots": list(knots),
        "grid": list(grids),
        "heads": [list(h) for h in heads],
        "amendments": [list(a) for a in amendments],
        "observations": [list(o) for o in observations],
        "thresholds": list(thresholds),
        "seeds": [list(s) for s in seeds],
    }


def perturb(data, head_name, delta):
    """把指定头的分数平移 delta 后返回新资料。"""
    out = json.loads(json.dumps(data))
    for row in out["heads"]:
        if row[1] == head_name:
            row[4] += delta
    return out


def loss_of(data):
    op = CDFOperator.from_exchange(data)
    return op.calibrate(op.solve()).loss


class ShippedDataTests(unittest.TestCase):
    """对仓库自带交换资料的端到端核对。"""

    @classmethod
    def setUpClass(cls):
        cls.op = CDFOperator.from_exchange(DATA)
        cls.res = cls.op.solve()

    def test_hill_pinned_by_dry_atom(self):
        sol = self.res.grids["hill"]
        self.assertEqual(sol.status, "accepted")
        # 强降水修订把 1.0 处拉到干日原子之下，单调约束活跃，三个端点同钉在 0.55
        np.testing.assert_allclose(sol.F, [0.55, 0.55, 0.55, 0.94, 1.0], atol=1e-9)
        # 最小二次偏差（storm 取修订 2 的 0.4，而非修订 1 的 0.68）
        self.assertAlmostEqual(sol.objective, 0.2152, places=6)
        self.assertEqual(sol.revisions, {"day": 1, "dry": 1, "storm": 2})

    def test_bay_amendment_and_unidentifiable_knots(self):
        sol = self.res.grids["bay"]
        self.assertEqual(sol.revisions["day"], 2)  # 修订 2 覆盖修订 1
        self.assertAlmostEqual(sol.F[1], 0.75)
        # F(1.0)、F(4.0) 无约束：不可识别区间而非零概率
        self.assertAlmostEqual(sol.knot_lo[2], 0.75)
        self.assertAlmostEqual(sol.knot_hi[2], 1.0)
        self.assertAlmostEqual(sol.knot_lo[3], 0.75)
        self.assertAlmostEqual(sol.knot_hi[3], 1.0)
        # 典范值按分段线性插值
        self.assertAlmostEqual(sol.F[2], 0.75 + 0.25 * 0.8 / 9.8)

    def test_plain_soft_atom(self):
        sol = self.res.grids["plain"]
        self.assertAlmostEqual(sol.F[0], 0.28)
        self.assertAlmostEqual(sol.F[3], 0.8)
        self.assertAlmostEqual(sol.objective, 0.0)

    def test_release_queries(self):
        rel = self.op.release(self.res)
        self.assertEqual(rel.rejected, {})
        hill = {e.threshold: e for e in rel.grids["hill"]}
        self.assertTrue(hill[0.1].unique)
        self.assertAlmostEqual(hill[0.1].exceed, 0.45)
        self.assertAlmostEqual(hill[1.0].exceed, 0.45)
        self.assertAlmostEqual(hill[5.0].exceed, 0.05)
        bay = {e.threshold: e for e in rel.grids["bay"]}
        self.assertTrue(bay[0.1].unique)
        self.assertAlmostEqual(bay[0.1].exceed, 0.275)
        self.assertFalse(bay[0.6].unique)
        lo, hi = bay[0.6].exceed_range
        self.assertAlmostEqual(lo, 0.125)
        self.assertAlmostEqual(hi, 0.25)
        plain = {e.threshold: e for e in rel.grids["plain"]}
        self.assertAlmostEqual(plain[5.0].exceed, 1.0 - (0.8 + 0.2 / 6))
        self.assertFalse(plain[1.0].unique)

    def test_release_at_zero_threshold(self):
        # 阈值 0 处的超过概率为零雨原子之外的概率
        rel = self.op.release(self.res, thresholds=[0.0])
        self.assertAlmostEqual(rel.grids["hill"][0].exceed, 0.45)
        self.assertAlmostEqual(rel.grids["bay"][0].exceed, 0.3)
        self.assertAlmostEqual(rel.grids["plain"][0].exceed, 0.72)

    def test_calibrate_shipped(self):
        cal = self.op.calibrate(self.res)
        # 只有 hill 的零雨原子可用：损失 -log(0.55)，权重 1
        self.assertAlmostEqual(cal.loss, -math.log(0.55))
        self.assertTrue(cal.stable)
        self.assertTrue(cal.usable)
        status = {(f.grid, f.kind): f.status for f in cal.observations}
        self.assertEqual(status[("hill", "atom")], "used")
        self.assertEqual(status[("hill", "interval")], "zero_probability")
        self.assertEqual(status[("bay", "interval")], "unidentifiable")
        self.assertEqual(status[("plain", "below")], "unidentifiable")
        # 原子被 dry 硬行钉住：梯度 -1/0.55 落在该行，其余参数为零
        expected = np.zeros(len(cal.params))
        dry = [p for p in cal.params if p.grid == "hill" and p.head == "dry"][0]
        expected[dry.index] = -1.0 / 0.55
        np.testing.assert_allclose(cal.gradient, expected, atol=1e-12)

    def test_audit_shipped(self):
        entries = self.op.audit(self.res)
        atom = entries[0]
        self.assertEqual(atom.status, "used")
        self.assertEqual(atom.revisions, {"day": 1, "dry": 1, "storm": 2})
        roles = {(c.head, c.role) for c in atom.contributing}
        self.assertEqual(roles, {("dry", "hard")})
        self.assertEqual(len(atom.calibratable), 1)
        self.assertEqual(atom.calibratable[0].head, "dry")
        self.assertAlmostEqual(atom.calibratable[0].derivative, 1.0)
        interval = entries[1]
        self.assertEqual(interval.status, "zero_probability")
        self.assertEqual(interval.weight, 0.25)  # seeds 给的似然权重
        bay = entries[2]
        self.assertEqual(bay.status, "unidentifiable")
        lo, hi = bay.probability_range
        self.assertAlmostEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.25)
        plain = entries[3]
        self.assertEqual(plain.status, "unidentifiable")
        lo, hi = plain.probability_range
        self.assertAlmostEqual(lo, 0.28)
        self.assertAlmostEqual(hi, 0.8)


class ConflictTests(unittest.TestCase):
    """硬约束矛盾：拒绝该格点，其余照常交付。"""

    def test_hard_monotone_conflict_rejects_only_that_grid(self):
        data = make_data(
            grids=("g", "h"),
            heads=[
                ["g", "a", 1, 0, 0.2, None],
                ["g", "b", 1, 1, 0.1, None],  # 与 g 的 0 处硬行违背单调
                ["h", "a", 1, 0, 0.3, None],
            ],
            observations=[["g", "atom", 0, 0], ["h", "atom", 0, 0]],
        )
        op = CDFOperator.from_exchange(data)
        res = op.solve()
        self.assertEqual(res.grids["g"].status, "rejected")
        self.assertIn("单调", res.grids["g"].reason)
        self.assertEqual(res.grids["h"].status, "accepted")
        rel = op.release(res, thresholds=[0.5])
        self.assertIn("g", rel.rejected)
        self.assertIn("h", rel.grids)
        cal = op.calibrate(res)
        self.assertAlmostEqual(cal.loss, -math.log(0.3))
        status = {f.grid: f.status for f in cal.observations}
        self.assertEqual(status, {"g": "grid_rejected", "h": "used"})

    def test_hard_total_mass_conflict(self):
        data = make_data(heads=[["g", "a", 1, 2, 0.9, None]])
        res = CDFOperator.from_exchange(data).solve()
        self.assertEqual(res.grids["g"].status, "rejected")
        self.assertIn("总质量", res.grids["g"].reason)

    def test_shared_threshold_hard_conflict(self):
        data = make_data(
            heads=[["g", "a", 1, 1, 0.5, None], ["g", "b", 1, 1, 0.6, None]]
        )
        res = CDFOperator.from_exchange(data).solve()
        self.assertEqual(res.grids["g"].status, "rejected")
        self.assertIn("冲突", res.grids["g"].reason)

    def test_hard_value_out_of_range(self):
        data = make_data(heads=[["g", "a", 1, 0, 0.2, None],
                                ["g", "b", 1, 1, 1.5, None]])
        # 1.5 越出 [0,1]：资料校验阶段即拒绝
        with self.assertRaises(SchemaError):
            CDFOperator.from_exchange(data)


class GradientTests(unittest.TestCase):
    """梯度取实际交付分支，并与有限差分一致。"""

    def test_interior_gradient_matches_finite_difference(self):
        data = make_data(
            heads=[["g", "a", 1, 0, 0.2, 2.0], ["g", "b", 1, 1, 0.5, 1.0]],
            observations=[["g", "interval", 0, 1]],
        )
        op = CDFOperator.from_exchange(data)
        cal = op.calibrate(op.solve())
        self.assertAlmostEqual(cal.loss, -math.log(0.3))
        np.testing.assert_allclose(cal.gradient, [1.0 / 0.3, -1.0 / 0.3], rtol=1e-9)
        for idx, head in ((0, "a"), (1, "b")):
            shifted = loss_of(perturb(data, head, 1e-6))
            self.assertAlmostEqual((shifted - cal.loss) / 1e-6, cal.gradient[idx],
                                   places=4)

    def test_pooled_block_derivative_replaces_local(self):
        # 两个软行被池化：交付导数为 w/W_block = 0.5，不能沿用旧头局部导数 1
        data = make_data(
            heads=[["g", "a", 1, 0, 0.5, 1.0], ["g", "b", 1, 1, 0.4, 1.0]],
            observations=[["g", "below", 0, 1]],
        )
        op = CDFOperator.from_exchange(data)
        res = op.solve()
        np.testing.assert_allclose(res.grids["g"].F, [0.45, 0.45, 1.0], atol=1e-9)
        cal = op.calibrate(res)
        np.testing.assert_allclose(cal.gradient, [-0.5 / 0.45, -0.5 / 0.45],
                                   rtol=1e-9)
        shifted = loss_of(perturb(data, "a", 1e-6))
        self.assertAlmostEqual((shifted - cal.loss) / 1e-6, cal.gradient[0], places=4)

    def test_soft_locked_by_active_pin_has_zero_derivative(self):
        # 软行被活跃约束锁定在硬钉上：导数为零，而非旧头的局部导数
        data = make_data(
            heads=[["g", "a", 1, 0, 0.6, None], ["g", "b", 1, 1, 0.4, 1.0]],
            observations=[["g", "below", 0, 1]],
        )
        op = CDFOperator.from_exchange(data)
        res = op.solve()
        np.testing.assert_allclose(res.grids["g"].F, [0.6, 0.6, 1.0], atol=1e-9)
        cal = op.calibrate(res)
        soft = [p for p in cal.params if p.head == "b"][0]
        self.assertEqual(cal.gradient[soft.index], 0.0)
        shifted = loss_of(perturb(data, "b", 1e-4))
        self.assertAlmostEqual(shifted, cal.loss, places=9)

    def test_hard_row_gradient_and_amendment_flips_usability(self):
        # 纠正共用阈值使下游删失观测在可用与不可用之间切换
        base = make_data(
            heads=[["g", "a", 1, 0, 0.5, None], ["g", "b", 1, 1, 0.7, 1.0]],
            observations=[["g", "interval", 0, 1]],
        )
        op = CDFOperator.from_exchange(base)
        cal = op.calibrate(op.solve())
        self.assertEqual(cal.observations[0].status, "used")
        self.assertAlmostEqual(cal.observations[0].probability, 0.2)
        # 硬行 a 钉住 F(0)：dq/dp_a = -1；软行 b：dq/dp_b = +1
        np.testing.assert_allclose(cal.gradient, [5.0, -5.0], rtol=1e-9)
        for idx, head in ((0, "a"), (1, "b")):
            shifted = loss_of(perturb(base, head, 1e-6))
            self.assertAlmostEqual((shifted - cal.loss) / 1e-6, cal.gradient[idx],
                                   places=4)
        # 修订把共用阈值压到原子处：观测概率变为零，无有限对数损失
        amended = make_data(
            heads=[["g", "a", 1, 0, 0.5, None], ["g", "b", 1, 1, 0.7, 1.0]],
            amendments=[["g", "b", 2, 1, 0.3, 1.0]],
            observations=[["g", "interval", 0, 1]],
        )
        op2 = CDFOperator.from_exchange(amended)
        cal2 = op2.calibrate(op2.solve())
        self.assertEqual(cal2.observations[0].status, "zero_probability")
        self.assertEqual(cal2.loss, 0.0)
        np.testing.assert_allclose(cal2.gradient, 0.0, atol=1e-12)

    def test_switching_boundary_domain(self):
        # 两个相邻块均值相等：位于切换边界，梯度只在一侧有效
        data = make_data(
            heads=[["g", "a", 1, 0, 0.5, 1.0], ["g", "b", 1, 1, 0.5, 1.0]]
        )
        op = CDFOperator.from_exchange(data)
        cal = op.calibrate(op.solve())
        self.assertFalse(cal.stable)
        kinds = {ineq.kind for _, ineq in cal.tight}
        self.assertIn("block_order", kinds)
        for _, ineq in cal.tight:
            self.assertLessEqual(abs(ineq.slack), 1e-9)
            self.assertTrue(ineq.description)

    def test_audit_lists_calibratable_params(self):
        data = make_data(
            heads=[["g", "a", 1, 0, 0.2, 2.0], ["g", "b", 1, 1, 0.5, 1.0]],
            observations=[["g", "interval", 0, 1]],
        )
        op = CDFOperator.from_exchange(data)
        entry = op.audit(op.solve())[0]
        got = {c.head: c.derivative for c in entry.calibratable}
        self.assertEqual(got, {"a": -1.0, "b": 1.0})
        self.assertEqual(entry.revisions, {"a": 1, "b": 1})


class IdentifiabilityTests(unittest.TestCase):
    """不可识别口径：给范围，不当成零概率，不用于训练。"""

    def test_missing_input_is_not_zero_probability(self):
        data = make_data(observations=[["g", "interval", 0, 1]])
        op = CDFOperator.from_exchange(data)
        res = op.solve()
        cal = op.calibrate(res)
        self.assertFalse(cal.usable)
        self.assertEqual(cal.loss, 0.0)
        fb = cal.observations[0]
        self.assertEqual(fb.status, "unidentifiable")
        self.assertEqual(fb.probability_range, (0.0, 1.0))

    def test_same_free_run_interval_range(self):
        data = make_data(
            knots=(0.0, 1.0, 2.0, 3.0),
            heads=[["g", "a", 1, 0, 0.2, None]],
            observations=[["g", "interval", 1, 2]],
        )
        op = CDFOperator.from_exchange(data)
        cal = op.calibrate(op.solve())
        fb = cal.observations[0]
        self.assertEqual(fb.status, "unidentifiable")
        lo, hi = fb.probability_range
        self.assertAlmostEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.8)

    def test_overridden_soft_row_reports_residual(self):
        data = make_data(
            heads=[["g", "a", 1, 0, 0.5, None], ["g", "b", 1, 0, 0.4, 1.0]]
        )
        op = CDFOperator.from_exchange(data)
        res = op.solve()
        sol = res.grids["g"]
        self.assertAlmostEqual(sol.F[0], 0.5)
        self.assertAlmostEqual(sol.objective, 0.01)
        soft = [p for p in res.params if p.head == "b"][0]
        self.assertFalse(soft.active)
        self.assertEqual(soft.note, "overridden_by_hard")


class WorkspaceTests(unittest.TestCase):
    """分块工作区：结果不随分块改变，新增阈值轮次仍可运行。"""

    def test_block_workspace_invariant(self):
        raw = json.loads(DATA.read_text(encoding="utf-8"))
        op = CDFOperator.from_exchange(raw)
        ref = op.solve(Workspace(grid_block=1))
        bulk = op.solve(Workspace(grid_block=64))
        for name in ref.grids:
            np.testing.assert_allclose(ref.grids[name].F, bulk.grids[name].F,
                                       atol=1e-12)
        cal1 = op.calibrate(ref)
        cal2 = op.calibrate(bulk)
        self.assertAlmostEqual(cal1.loss, cal2.loss)
        np.testing.assert_allclose(cal1.gradient, cal2.gradient, atol=1e-12)

    def test_new_round_thresholds_same_workspace(self):
        raw = json.loads(DATA.read_text(encoding="utf-8"))
        raw["knots"] = [0.0, 0.2, 0.5, 1.0, 4.0, 10.0]  # 新一轮增加阈值
        op = CDFOperator.from_exchange(raw)
        ws = Workspace(grid_block=2)
        res = op.solve(ws)
        np.testing.assert_allclose(res.grids["hill"].F,
                                   [0.55, 0.55, 0.55, 0.55, 0.94, 1.0], atol=1e-9)
        est = ws.estimate(n_knots=6, max_rows=5)
        self.assertLess(est["total_bytes"], 4096)


class SeedTests(unittest.TestCase):
    """seeds 给出观测在似然中的权重。"""

    def test_seed_weights_likelihood(self):
        data = make_data(
            heads=[["g", "a", 1, 0, 0.2, 2.0], ["g", "b", 1, 1, 0.5, 1.0]],
            observations=[["g", "interval", 0, 1]],
            seeds=[["g", 0, 2.0]],
        )
        op = CDFOperator.from_exchange(data)
        cal = op.calibrate(op.solve())
        self.assertAlmostEqual(cal.loss, -2.0 * math.log(0.3))
        np.testing.assert_allclose(cal.gradient, [2.0 / 0.3, -2.0 / 0.3], rtol=1e-9)


if __name__ == "__main__":
    unittest.main()
