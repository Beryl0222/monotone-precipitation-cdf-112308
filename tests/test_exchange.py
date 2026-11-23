"""核对交换资料的字段和数值关系。"""
import json
from pathlib import Path
import unittest

import numpy as np


class ExchangeTests(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).resolve().parents[1] / "data" / "exchange.json"
        self.data = json.loads(source.read_text(encoding="utf-8"))

    def test_exchange_data(self):
        self.assertEqual([x[2:] for x in self.data['observations'][:2]],[[0,0],[0,.2]])
        self.assertTrue(self.data['heads'][5][4] > self.data['heads'][6][4])
        self.assertGreater(self.data['amendments'][0][4],self.data['heads'][5][4])
