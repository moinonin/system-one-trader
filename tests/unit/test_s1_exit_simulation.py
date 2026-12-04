"""Sprint 20.1 exit-policy experiment: S1 position head vs corpus trailing stop.

The hypothesis under test (operator): Strategy313rl's entries were right and
the trailing-stop offsets wrong. The experiment drives exits on the SAME
entries with three policies — the corpus's own close (baseline), the S1
position head, and a mechanical 1%-giveback trail — all priced with the same
cost model, so the exit-policy variable is isolated.

The simulation is a pure function over in-hold candles plus a position-head
callable, unit-tested here with scripted heads.
"""
from __future__ import annotations

import pytest

from scripts.experiment_s1_exits import simulate_exit_policies

BAR_MS = 15 * 60 * 1000
OPEN_MS = 1_700_000_000_000


def _closes(closes: list[float]) -> list[list[float]]:
    """In-hold bars: [ts, open, high, low, close, volume] from a close series."""
    bars = []
    px = closes[0]
    for i, c in enumerate(closes):
        o = px
        bars.append([OPEN_MS + i * BAR_MS, o, max(o, c) * 1.0005, min(o, c) * 0.9995, c, 1.0])
        px = c
    return bars


HOLD = lambda state, upto=None: "HOLD"  # noqa: E731
EXIT_AT = lambda threshold: (  # noqa: E731
    lambda state, upto=None: "EXIT" if state["unrealized_pnl_pct"] >= threshold else "HOLD"
)


def test_baseline_and_trail_capture_expected_returns():
    # entry 100 -> run to 104 -> close at 99 (trailing gives it all back)
    bars = _closes([100.0, 101.0, 102.0, 103.0, 104.0, 103.0, 101.0, 99.0])
    res = simulate_exit_policies(
        bars,
        entry_px=100.0,
        is_short=False,
        stop_loss_pct=0.35,
        leverage=1.0,
        open_ms=OPEN_MS,
        close_ms=OPEN_MS + 8 * BAR_MS,
        ctx={},
        position_head=HOLD,
        round_trip_fee=0.0015,
    )
    # baseline: hold to the corpus close (99.0): (99-100)/100 - 15 bps
    assert res["baseline_ret"] == pytest.approx((99.0 - 100.0) / 100.0 - 0.0015, abs=1e-9)
    # 1% giveback trail: bar 4's high ratchets the peak to 104.045 -> level
    # 103.0045; bar 5's close 103 is below it -> exit at 103
    expected_trail = (103.0 - 100.0) / 100.0 - 0.0015
    assert res["trail_ret"] == pytest.approx(expected_trail, abs=1e-9)
    assert res["trail_exit_bar"] == 5
    # S1 head = HOLD: never exits -> equals baseline
    assert res["s1_ret"] == pytest.approx(res["baseline_ret"], abs=1e-9)


def test_s1_head_exit_at_peak_beats_trailing():
    bars = _closes([100.0, 102.0, 104.0, 103.0, 99.0])
    res = simulate_exit_policies(
        bars,
        entry_px=100.0,
        is_short=False,
        stop_loss_pct=0.35,
        leverage=1.0,
        open_ms=OPEN_MS,
        close_ms=OPEN_MS + 5 * BAR_MS,
        ctx={},
        position_head=EXIT_AT(0.025),  # exit once unrealized >= +2.5%
        round_trip_fee=0.0015,
    )
    # head exits at bar 2 close (104): (104-100)/100 - 15 bps
    assert res["s1_ret"] == pytest.approx((104.0 - 100.0) / 100.0 - 0.0015, abs=1e-9)
    assert res["s1_exit_bar"] == 2
    assert res["s1_action"] == "EXIT"


def test_short_side_mirrors_long():
    bars = _closes([100.0, 98.0, 96.0, 97.0, 101.0])
    res = simulate_exit_policies(
        bars,
        entry_px=100.0,
        is_short=True,
        stop_loss_pct=0.35,
        leverage=1.0,
        open_ms=OPEN_MS,
        close_ms=OPEN_MS + 5 * BAR_MS,
        ctx={},
        position_head=EXIT_AT(0.025),
        round_trip_fee=0.0015,
    )
    # short: unrealized at bar 2 = (100-96)/100 = +4% >= 2.5% -> EXIT at 96
    assert res["s1_exit_bar"] == 2
    assert res["s1_ret"] == pytest.approx((100.0 - 96.0) / 100.0 - 0.0015, abs=1e-9)
    # trail: after bar 2 the running floor is min(98,96)*0.9995 = 95.98 -> level
    # 96.94; bar 3 close 97 >= 96.94 -> buy back at 97
    assert res["trail_exit_bar"] == 3
    assert res["trail_ret"] == pytest.approx((100.0 - 97.0) / 100.0 - 0.0015, abs=1e-9)


def test_reduce_books_half_then_rest_at_natural_end():
    bars = _closes([100.0, 103.0, 103.0, 103.0, 103.0])

    def head(state, upto=None):
        return "REDUCE_POSITION" if state["unrealized_pnl_pct"] >= 0.02 else "HOLD"

    res = simulate_exit_policies(
        bars,
        entry_px=100.0,
        is_short=False,
        stop_loss_pct=0.35,
        leverage=1.0,
        open_ms=OPEN_MS,
        close_ms=OPEN_MS + 5 * BAR_MS,
        ctx={},
        position_head=head,
        round_trip_fee=0.0015,
    )
    # bar 1 close 103: REDUCE half at +3%; remainder rides to the natural end (103)
    total = 0.5 * (103.0 - 100.0) / 100.0 + 0.5 * (103.0 - 100.0) / 100.0
    assert res["s1_ret"] == pytest.approx(total - 0.0015, abs=1e-9)


def test_no_exit_signals_fall_back_to_natural_close():
    bars = _closes([100.0, 101.0, 99.0])
    res = simulate_exit_policies(
        bars,
        entry_px=100.0,
        is_short=False,
        stop_loss_pct=0.35,
        leverage=1.0,
        open_ms=OPEN_MS,
        close_ms=OPEN_MS + 3 * BAR_MS,
        ctx={},
        position_head=HOLD,
        round_trip_fee=0.0015,
    )
    assert res["s1_exit_bar"] is None
    assert res["s1_ret"] == pytest.approx(res["baseline_ret"], abs=1e-9)
