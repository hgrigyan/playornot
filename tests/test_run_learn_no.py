import numpy as np
import pandas as pd

from playornot.run_learn_no import SITUATIONS, lead_range, verdict


def table(lead, low):
    return pd.DataFrame([{"situation": s, "lead": lead, "low": low} for s in SITUATIONS for _ in range(3)])


def test_the_rule_needs_a_big_enough_lead_for_an_improvement_and_no_harm_anywhere_to_be_safe():
    assert verdict(table(0.003, 0.001)) == {"improvement": True, "safe": True}
    assert verdict(table(0.0015, 0.001)) == {"improvement": False, "safe": True}
    assert verdict(table(0.003, -0.0005)) == {"improvement": False, "safe": True}
    one_bad = table(0.003, 0.001)
    one_bad.loc[one_bad.index[-1], "low"] = -0.002   # harm in the last situation only
    assert verdict(one_bad) == {"improvement": True, "safe": False}


def test_the_range_surrounds_the_average_lead():
    lead, low, high = lead_range(np.random.default_rng(1).normal(0.01, 0.1, 5000))
    assert low < lead < high and high - low < 0.01
