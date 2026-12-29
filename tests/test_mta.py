"""Checks on tiny hand-made journeys where the right answer is known.   python -m pytest"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mta

ORDER_DAY = pd.Timestamp("2026-08-01")


def journeys(paths, **kwargs):
    """paths: list of (converted, [(channel, event_type, days before the order), ...])"""
    touches, orders = [], []
    for i, (converted, path) in enumerate(paths):
        touches += [(f"c{i}", ORDER_DAY - pd.Timedelta(days=d), ch, kind) for ch, kind, d in path]
        if converted:
            orders.append((f"c{i}", ORDER_DAY, 100.0, "complete"))
    t = pd.DataFrame(touches, columns=["person", "event_ts", "channel", "event_type"])
    o = pd.DataFrame(orders, columns=["customer_id", "order_ts", "revenue", "status"])
    return mta.build_journeys(t, o, **kwargs)


THREE_TOUCHES = [(True, [("youtube", "click", 14), ("email", "click", 7), ("direct", "click", 0)])]
MIXED = [
    (True, [("youtube", "click", 5), ("brand_search", "click", 1)]),
    (True, [("brand_search", "click", 1)]),
    (True, [("youtube", "click", 3), ("email", "click", 2), ("direct", "click", 0)]),
    (False, [("youtube", "click", 4)]),
    (False, [("email", "click", 4), ("direct", "click", 1)]),
]


@pytest.mark.parametrize("rule, expected", [
    ("first_touch", [1, 0, 0]),
    ("last_touch", [0, 0, 1]),
    ("last_non_direct", [0, 1, 0]),
    ("linear", [1 / 3, 1 / 3, 1 / 3]),
    ("time_decay", [1 / 7, 2 / 7, 4 / 7]),       # 7-day half-life: weights 0.25, 0.5, 1
    ("position_based", [.4, .2, .4]),
])
def test_rule_credit(rule, expected):
    credit = mta.rule_credits(journeys(THREE_TOUCHES))[rule]
    assert credit.tolist() == pytest.approx(expected)


def test_lookback_windows_differ_for_clicks_and_views():
    path = [("youtube", "impression", 10), ("email", "click", 10), ("display", "click", 40), ("direct", "click", 0)]
    assert journeys([(True, path)]).channel.tolist() == ["email", "direct"]


def test_markov_removal_effect():
    # Every order passes through YouTube, and half also pass through email.
    # Removing YouTube loses all orders (1.0), removing email loses half (0.5): a 2-to-1 split.
    j = journeys([(True, [("youtube", "click", 2)]),
                  (True, [("youtube", "click", 2), ("email", "click", 1)])])
    credit = mta.markov(j)
    assert credit["youtube"] == pytest.approx(2 * 2 / 3)
    assert credit["email"] == pytest.approx(2 * 1 / 3)


@pytest.mark.parametrize("model", [mta.markov, lambda j: mta.markov(j, order=2), mta.shapley, mta.shapley_simplified])
def test_credit_adds_up_to_orders(model):
    credit = model(journeys(MIXED))
    assert credit.sum() == pytest.approx(3)
    assert (credit >= 0).all()


def test_calibration_uses_own_test_or_average():
    attributed = pd.Series(100.0, index=mta.MARKETING)
    spend = pd.Series(1000.0, index=mta.MARKETING)
    lift = pd.DataFrame({"inc_orders_per_1k_spend": [150.0, 50.0]}, index=["youtube", "brand_search"])
    out = mta.calibrate(attributed, spend, lift)
    assert out.calibrated_orders["youtube"] == pytest.approx(150)
    assert out.calibrated_orders["brand_search"] == pytest.approx(50)
    assert out.multiplier["email"] == pytest.approx(1.0)         # (150 + 50) / (100 + 100)
    assert out.basis["email"] == "average multiplier (no test)"
