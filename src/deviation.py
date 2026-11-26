"""Deviation report for an alarmed engine: how far each sensor moved from the engine's own
first cycles.

The report states what was measured. It does not localize the fault: a loss in one component
shifts temperatures, pressures, speeds and fuel flow across the engine, so a sensor's position is
not the fault's position. The detector decides when to report. Input is raw sensor rows; scaling
uses the detector's scaler.
"""

import pandas as pd

from src.config import HEALTHY_CYCLES, WINDOW
from src.detector import Detector
from src.sensors import phrase


def recent_mask(cycle: pd.Series, alarm: int) -> pd.Series:
    """The last WINDOW cycles up to the alarm, never overlapping the healthy window."""
    return (cycle > max(alarm - WINDOW, HEALTHY_CYCLES)) & (cycle <= alarm)


def deviations(Z: pd.DataFrame, cycle: pd.Series, alarm: int) -> pd.Series:
    """Per-sensor shift in healthy standard deviations: mean of the recent cycles minus the
    mean of this engine's first HEALTHY_CYCLES cycles."""
    return Z[recent_mask(cycle, alarm)].mean() - Z[cycle <= HEALTHY_CYCLES].mean()


def report(det: Detector, engine: pd.DataFrame, top: int = 5) -> dict | None:
    """engine: raw rows of one unit (physical sensor names, unscaled). None if no alarm."""
    engine = engine.sort_values("cycle")
    alarm = det.first_alarms(engine).iloc[0]
    if pd.isna(alarm):
        return None
    alarm = int(alarm)

    Z = pd.DataFrame(
        det.scaler.transform(engine[det.features]), columns=det.features, index=engine.index
    )
    cycle = engine["cycle"]
    shift = deviations(Z, cycle, alarm)
    ranked = shift.abs().sort_values(ascending=False).index[:top]
    return {
        "unit": int(engine["unit"].iat[0]),
        "alarm_cycle": alarm,
        "window_cycles": int(recent_mask(cycle, alarm).sum()),
        "shift_sigma": shift[ranked].round(2).to_dict(),
        "text": "; ".join(phrase(s, shift[s]) for s in ranked),
    }
