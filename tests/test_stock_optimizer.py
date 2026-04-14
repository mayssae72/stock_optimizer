from __future__ import annotations

import pandas as pd

from ml.stock_optimizer import compute_eoq, optimize_stock_levels


def test_compute_eoq():
    eoq = compute_eoq(annual_demand=1200, order_cost=100, holding_cost=5)
    assert round(eoq, 2) == round(((2 * 1200 * 100) / 5) ** 0.5, 2)


def test_optimize_stock_levels_commander():
    pred = pd.DataFrame(
        {
            "article_id": ["A1"],
            "qty_predicted": [100.0],
        }
    )
    feat = pd.DataFrame(
        {
            "article_id": ["A1"],
            "rolling_std_3m": [20.0],
            "stock_calc": [10.0],
        }
    )
    abc = pd.DataFrame(
        {
            "article_id": ["A1"],
            "abc_class": ["A"],
            "z_value": [1.96],
            "lead_time_days": [7],
        }
    )
    out = optimize_stock_levels(pred, feat, abc, order_cost=100, holding_cost=5)
    assert out.loc[0, "decision"] == "COMMANDER"
    assert out.loc[0, "qty_to_order"] > 0

