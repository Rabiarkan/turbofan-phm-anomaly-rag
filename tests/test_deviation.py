import pandas as pd

from src.config import FEATURE_SENSORS
from src.deviation import deviations, recent_mask, report
from tests.test_detector import _detector, _engine


def _flat(n=60):
    """Scaled rows, all zero, for cycles 1..n."""
    return pd.DataFrame(0.0, index=range(n), columns=FEATURE_SENSORS), pd.Series(range(1, n + 1))


def test_deviations_compare_recent_cycles_with_the_engine_baseline():
    Z, cycle = _flat()
    Z.loc[40:, "T50"] = 3.0  # cycles 41..60
    Z.loc[40:, "P30"] = -2.0
    shift = deviations(Z, cycle, alarm=60)
    assert shift["T50"] == 3.0 and shift["P30"] == -2.0
    assert (shift.drop(["T50", "P30"]) == 0).all()


def test_recent_window_never_overlaps_the_healthy_window():
    Z, cycle = _flat()
    Z.loc[30:, "T30"] = 2.0  # cycles 31..60
    assert recent_mask(cycle, alarm=35).sum() == 5  # cycles 31..35, not 26..35
    assert deviations(Z, cycle, alarm=35)["T30"] == 2.0  # 1.0 if the windows overlapped


def test_report_ranks_the_shifted_sensors_first():
    det, eng = _detector(), _engine(seed=1)
    eng.loc[eng["cycle"] > 50, ["T50", "Ps30"]] += 6.0
    r = report(det, eng)
    assert r["alarm_cycle"] > 50 and r["window_cycles"] == 10
    assert set(list(r["shift_sigma"])[:2]) == {"T50", "Ps30"}
    assert r["shift_sigma"]["T50"] > 0


def test_no_alarm_gives_no_report():
    assert report(_detector(), _engine(seed=2)) is None
