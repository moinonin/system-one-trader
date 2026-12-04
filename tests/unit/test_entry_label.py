"""Sprint 20.1: path-based entry labels (MFE barrier) vs legacy net labels.

The Strategy313rl corpus diagnosis: entries were spot-on (median MFE +3.49%,
68.8% of trades reached +2%) but the exit policy converted them into 70%
losses. Legacy labels train the entry head on the final outcome; the mfe
mode labels entry quality from the trade's path (favorable/adverse excursion
barriers), independent of the exit policy that closed it.

Class layout (ENTRY_CLASSES): 0 = GO_LONG, 1 = GO_SHORT, 2 = DO_NOTHING.
"""
from __future__ import annotations

import pytest

from scripts.build_and_calibrate_s1 import entry_label


# --- legacy net mode: must reproduce the current branch behavior exactly ------


def test_net_mode_long_winner():
    lab = entry_label(is_short=False, net_ret=0.01, mfe=0.03, mae=0.01, mode="net")
    assert lab["hard_y"] == 0
    assert lab["emp_probs"][0] == 0.82
    assert lab["dir_profitable"] == 1


def test_net_mode_deep_loser_routes_to_do_nothing():
    lab = entry_label(is_short=False, net_ret=-0.03, mfe=0.01, mae=0.05, mode="net")
    assert lab["hard_y"] == 2
    assert lab["emp_probs"][0] == 0.05
    assert lab["emp_probs"][1] == 0.18  # deep loser: opposite-direction mass


def test_net_mode_chop():
    lab = entry_label(is_short=False, net_ret=0.0, mfe=0.004, mae=0.003, mode="net")
    assert lab["hard_y"] == 2
    assert lab["emp_probs"] == [0.10, 0.10, 0.80]


# --- mfe mode: path-based labels ----------------------------------------------


def test_mfe_mode_labels_spot_on_entry_even_when_exit_lost_it():
    """The 'went +8% then closed negative' case: entry was RIGHT."""
    lab = entry_label(
        is_short=False, net_ret=-0.02, mfe=0.08, mae=0.012, mode="mfe"
    )
    assert lab["hard_y"] == 0  # GO_LONG despite the negative close
    assert lab["emp_probs"][0] == 0.82
    assert lab["dir_profitable"] == 1


def test_mfe_mode_short_symmetry():
    lab = entry_label(
        is_short=True, net_ret=-0.03, mfe=0.05, mae=0.01, mode="mfe"
    )
    assert lab["hard_y"] == 1  # GO_SHORT
    assert lab["emp_probs"][1] == 0.82


def test_mfe_mode_adverse_dominated_entry_is_do_nothing():
    lab = entry_label(
        is_short=False, net_ret=-0.04, mfe=0.005, mae=0.05, mode="mfe"
    )
    assert lab["hard_y"] == 2
    assert lab["emp_probs"][1] == 0.18  # adverse excursion 5% >= 2x barrier


def test_mfe_mode_barrier_dominance_guard():
    """Both barriers touched: only count positive when MFE >= MAE."""
    lab = entry_label(is_short=False, net_ret=-0.01, mfe=0.02, mae=0.03, mode="mfe")
    assert lab["hard_y"] == 2  # adverse dominated the favorable excursion

    ok = entry_label(is_short=False, net_ret=-0.01, mfe=0.03, mae=0.02, mode="mfe")
    assert ok["hard_y"] == 0  # favorable at least matched adverse


def test_mfe_mode_chop_never_reached_any_barrier():
    lab = entry_label(is_short=False, net_ret=-0.001, mfe=0.004, mae=0.003, mode="mfe")
    assert lab["hard_y"] == 2
    assert lab["emp_probs"] == [0.10, 0.10, 0.80]


def test_mfe_mode_is_independent_of_exit_policy_sign():
    """Same path, opposite final outcomes -> identical entry label."""
    a = entry_label(is_short=False, net_ret=0.02, mfe=0.06, mae=0.01, mode="mfe")
    b = entry_label(is_short=False, net_ret=-0.01, mfe=0.06, mae=0.01, mode="mfe")
    assert a["hard_y"] == b["hard_y"] == 0
    assert a["emp_probs"] == b["emp_probs"]
