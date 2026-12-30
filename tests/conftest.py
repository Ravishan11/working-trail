"""Nov24 test calibration.

The shipped defaults moved to a $100 wallet, with every fixed-dollar protection
divided by 10 so it is the same fraction of 1R as before. Most of the suite was
written against the $1,000 calibration (positions of $10 risk, a -$3 stop, a
+$0.80 lock) and checks LOGIC at those numbers, so it keeps running there: this
autouse fixture puts the $1,000 values back into both the live settings object
and the environment (so a fresh Settings() inside a test sees them too).

Tests marked ``real_defaults`` opt out and see the true shipped $100 defaults;
see tests/test_nov24.py, which also proves the two calibrations give the same
results in R terms.
"""
from __future__ import annotations

import pytest

from config import settings as S

# name in Settings -> (.env key, value at the $1,000 calibration)
CAL_1000 = {
    "paper_starting_capital_inr": ("PAPER_STARTING_CAPITAL", 1000.0),
    "stop_loss_net": ("STOP_LOSS_NET", 3.0),
    "profit_lock_min": ("PROFIT_LOCK_MIN", 0.80),
    "profit_lock_gap": ("PROFIT_LOCK_TRAIL_GAP", 0.40),
    "profit_lock_arm_buffer": ("PROFIT_LOCK_ARM_BUFFER", 0.12),
    "profit_floor_trigger_net": ("PROFIT_FLOOR_TRIGGER_NET", 1.50),
    "profit_floor_net": ("PROFIT_FLOOR_NET", 0.50),
    "early_loss_cut_net": ("EARLY_LOSS_CUT_NET", 1.5),
    "early_proof_net": ("EARLY_PROOF_NET", 0.50),
    "loss_cap_net": ("LOSS_CAP_NET", 5.0),
    "lock_report_step_net": ("LOCK_REPORT_STEP_NET", 0.25),
    "breakeven_trigger_net": ("BREAKEVEN_TRIGGER_NET", 0.50),
    "breakeven_lock_net": ("BREAKEVEN_LOCK_NET", 0.0),
    "protection_ref_wallet": ("PROTECTION_REF_WALLET", 1000.0),
}


def pytest_configure(config):
    config.addinivalue_line("markers", "real_defaults: run with the shipped $100 defaults")


@pytest.fixture(autouse=True)
def _wallet_1000_calibration(request, monkeypatch):
    if request.node.get_closest_marker("real_defaults"):
        # A local .env (loaded by config at import) must not leak into a test of
        # the SHIPPED defaults, so the calibrated keys are removed for it.
        for _attr, (env, _value) in CAL_1000.items():
            monkeypatch.delenv(env, raising=False)
        for env in ("LLM_PLAN_PROTECTIONS", "PAIR_2LOSS_WINDOW_HOURS",
                    "AFFORDABILITY_FILTER_ENABLED", "ACCOUNT_CURRENCY",
                    "LLM_SIZING", "LLM_SIZE_MIN_MULT", "LLM_SIZE_MAX_MULT", "LLM_MAX_LEVERAGE",
                    "BREAKEVEN_STEP_ENABLED"):
            monkeypatch.delenv(env, raising=False)
        yield
        return
    for attr, (env, value) in CAL_1000.items():
        monkeypatch.setattr(S, attr, value)
        monkeypatch.setenv(env, str(value))
    yield
