import numpy as np
import pandas as pd

import swing_backtest as sb
from swing_data import decode, encode


def _frame(closes, volume=1_000_000):
    closes = np.asarray(closes, dtype=float)
    index = pd.bdate_range("2024-01-01", periods=len(closes))
    return pd.DataFrame({"Open": closes, "High": closes * 1.01, "Low": closes * 0.99, "Close": closes,
                         "Volume": float(volume)}, index=index)


def test_encode_decode_round_trip():
    frames = {"AAA": _frame(np.linspace(5, 9, 50)), "BBB": _frame(np.linspace(3, 4, 30))}
    decoded, caps = decode(encode(frames, {"AAA": 5e8}))
    assert set(decoded) == {"AAA", "BBB"}
    assert np.allclose(decoded["AAA"]["Close"], frames["AAA"]["Close"].round(2))
    assert len(decoded["BBB"]) == 30 and caps["AAA"] == 5e8


def test_universe_uses_estimated_past_market_cap():
    # Today $1B after doubling, so it was ~$500M at the start: in the $300M-$2B band all along.
    grower = _frame(np.linspace(10, 20, 100))
    # Today $1B after falling 80%: ~$5B at the start, out of the band until it shrinks.
    faller = _frame(np.linspace(50, 10, 100))
    mask = sb.universe_mask({"G": grower, "F": faller}, {"G": 1e9, "F": 1e9}, grower.index)
    assert mask["G"].iloc[70] and not mask["F"].iloc[70 - 60]
    assert mask["F"].iloc[-1]


def test_simulate_stop_entry_hits_target():
    closes = [10.0] * 5 + [10.5, 11.5, 12.5]
    df = _frame(closes)
    arrays = sb.ticker_arrays({"X": df})["X"]
    trade = sb.simulate(arrays, 4, pivot=10.4, stop=9.8, target_mm=12.0, v=sb.BASE)
    assert trade["outcome"] == "Target" and trade["entry"] == 10.5  # gapped over the pivot: filled at the open
    assert trade["R"] > 2


def test_simulate_invalidated_before_trigger():
    df = _frame([10.0] * 5 + [9.0, 9.0])
    arrays = sb.ticker_arrays({"X": df})["X"]
    result = sb.simulate(arrays, 4, pivot=10.4, stop=9.5, target_mm=12.0, v=sb.BASE)
    assert "entry_i" not in result and result["free"] == 5
