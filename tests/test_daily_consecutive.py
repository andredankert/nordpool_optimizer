"""Unit tests for calendar-day consecutive scheduling."""

from __future__ import annotations

import datetime as dt
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from custom_components.nordpool_optimizer import NordpoolOptimizer, OptimalPeriod
from custom_components.nordpool_optimizer.const import (
    CONF_MODE_DAILY,
    CONF_SLOT_TYPE_CONSECUTIVE,
    DAILY_SLOT_HORIZON_AFTER_RUN_HOURS,
    DAILY_SLOT_MARGIN_HOURS,
)


TZ = ZoneInfo("Europe/Stockholm")


def _ts(y, m, d, hh, mm=0):
    return dt.datetime(y, m, d, hh, mm, tzinfo=TZ)


def _build_prices(start: dt.datetime, hours: int, pattern: list[float], interval_min=15):
    """Build price dicts. pattern repeats hourly levels across the range."""
    points = []
    step = dt.timedelta(minutes=interval_min)
    t = start
    end = start + dt.timedelta(hours=hours)
    while t < end:
        hour_idx = int((t - start).total_seconds() // 3600) % len(pattern)
        points.append({"start": t, "value": pattern[hour_idx]})
        t += step
    return points


class FakePricesEntity:
    def __init__(self, prices, complete_days: set[dt.date]):
        self._prices = prices
        self._complete_days = complete_days
        self._interval = prices[1]["start"] - prices[0]["start"] if len(prices) > 1 else dt.timedelta(hours=1)

    @property
    def price_interval(self):
        return self._interval

    @property
    def entries_per_hour(self):
        return max(1, int(3600 / self._interval.total_seconds()))

    @property
    def _all_prices(self):
        return self._prices

    @property
    def data_end(self):
        return self._prices[-1]["start"] + self._interval

    def is_day_complete(self, day_start: dt.datetime) -> bool:
        return day_start.date() in self._complete_days

    def get_prices_group(self, start, end):
        selected = [p for p in self._prices if start <= p["start"] < end]
        return SimpleNamespace(
            valid=bool(selected),
            count=len(selected),
            average=(sum(p["value"] for p in selected) / len(selected)) if selected else float("inf"),
        )


def _make_optimizer(prices_entity, duration=7):
    opt = object.__new__(NordpoolOptimizer)
    opt.device_name = "7h"
    opt.mode = CONF_MODE_DAILY
    opt.duration = duration
    opt.slot_type = CONF_SLOT_TYPE_CONSECUTIVE
    opt.time_window_enabled = False
    opt.time_window = ""
    opt._prices_entity = prices_entity
    opt._persistent_periods = []
    return opt


def test_two_cheapest_include_overnight_basin_and_keep_a_gap():
    # Sat expensive day, cheap overnight into Sunday morning
    hourly = [1.5] * 19 + [0.2, 0.2, 0.2, 0.2, 0.2]  # 19:00–24:00 cheap
    sunday = [0.2] * 5 + [1.8] * 19
    prices = _build_prices(_ts(2026, 10, 17, 0, 0), 48, hourly + sunday)

    entity = FakePricesEntity(
        prices,
        complete_days={dt.date(2026, 10, 17), dt.date(2026, 10, 18)},
    )
    opt = _make_optimizer(entity, duration=7)

    now = _ts(2026, 10, 17, 14, 0)  # Saturday afternoon, both days available
    periods = opt._calculate_daily_consecutive(now)

    assert len(periods) == 2
    cheap, other = sorted(periods, key=lambda p: p.average_price)
    assert cheap.average_price < 0.5
    assert cheap.end_time > _ts(2026, 10, 18, 0, 0)
    assert other.start_time >= cheap.end_time + dt.timedelta(hours=DAILY_SLOT_MARGIN_HOURS) or (
        cheap.start_time >= other.end_time + dt.timedelta(hours=DAILY_SLOT_MARGIN_HOURS)
    )


def test_skips_tomorrow_until_prices_complete():
    hourly = [0.5] * 24
    prices = _build_prices(_ts(2026, 10, 18, 0, 0), 24, hourly)
    entity = FakePricesEntity(prices, complete_days={dt.date(2026, 10, 18)})
    opt = _make_optimizer(entity, duration=7)

    now = _ts(2026, 10, 18, 10, 0)
    periods = opt._calculate_daily_consecutive(now)

    assert len(periods) == 1
    assert periods[0].start_time.date() == dt.date(2026, 10, 18)


def test_does_not_plan_second_slot_same_day_after_overnight():
    """After an overnight run, the next block is the cheapest remaining window.

    It must not be pinned to afternoon by a fixed gap from the run that just ended.
    """
    # Cheap night Sat→Sun, expensive Sunday daytime, cheaper Sunday late evening
    sat = [1.2] * 19 + [0.3, 0.25, 0.2, 0.2, 0.2]
    sun = [0.35, 0.4, 0.45, 0.5, 0.55, 0.7, 1.0, 1.1, 0.9, 0.9, 1.0, 1.0,
           1.5, 1.7, 1.9, 2.0, 2.1, 2.3, 2.0, 1.8, 1.5, 1.3, 1.2, 1.1]
    # Monday morning needed so Sunday evening can cross midnight
    mon = [1.0] * 8 + [1.5] * 16
    prices = _build_prices(_ts(2026, 10, 17, 0, 0), 72, sat + sun + mon)
    entity = FakePricesEntity(
        prices,
        complete_days={dt.date(2026, 10, 17), dt.date(2026, 10, 18)},
    )
    opt = _make_optimizer(entity, duration=7)

    from custom_components.nordpool_optimizer import PersistentOptimalPeriod

    overnight = PersistentOptimalPeriod(
        start_time=_ts(2026, 10, 17, 19, 45),
        end_time=_ts(2026, 10, 18, 2, 45),
        average_price=0.36,
        status="completed",
        calculation_time=_ts(2026, 10, 17, 19, 0),
        device_id="7h",
    )
    opt._persistent_periods = [overnight]

    now = _ts(2026, 10, 18, 12, 0)
    periods = opt._calculate_daily_consecutive(now)

    assert len(periods) == 1
    # Old bug forced 02:45+10h = 12:45. The next block must not sit on that peak.
    assert periods[0].start_time.hour != 12
    assert periods[0].start_time >= overnight.end_time + dt.timedelta(hours=DAILY_SLOT_MARGIN_HOURS)
    grp = entity.get_prices_group(_ts(2026, 10, 18, 12, 45), _ts(2026, 10, 18, 19, 45))
    assert periods[0].average_price < grp.average
    assert periods[0].start_time < now + dt.timedelta(hours=DAILY_SLOT_HORIZON_AFTER_RUN_HOURS)


def test_cheap_night_is_chosen_instead_of_the_shoulders():
    """A cheap block just after midnight must be taken, not bracketed.

    Old rule gave Monday the latest start still on Monday (ending just before
    the dip) and then pushed Tuesday 4h later, past the dip.
    """
    monday = [1.0] * 24
    # 00–02 moderate, 02–05 the dip, 05–09 the ramp, then expensive
    tuesday = [0.6, 0.6, 0.1, 0.1, 0.1, 0.7, 0.7, 0.9, 0.9] + [1.2] * 15
    prices = _build_prices(_ts(2026, 12, 7, 0, 0), 48, monday + tuesday)
    entity = FakePricesEntity(
        prices,
        complete_days={dt.date(2026, 12, 7), dt.date(2026, 12, 8)},
    )
    opt = _make_optimizer(entity, duration=3)
    now = _ts(2026, 12, 7, 21, 0)

    periods = opt._calculate_daily_consecutive(now)

    assert len(periods) == 2
    cheap = min(periods, key=lambda p: p.average_price)
    assert cheap.start_time == _ts(2026, 12, 8, 2, 0)
    assert cheap.end_time == _ts(2026, 12, 8, 5, 0)
    other = next(p for p in periods if p is not cheap)
    assert other.start_time >= cheap.end_time + dt.timedelta(hours=DAILY_SLOT_MARGIN_HOURS)
    assert other.average_price > cheap.average_price


def test_after_today_has_run_only_the_cheap_slot_is_added():
    """A finished morning run leaves one slot, placed on the real dip."""
    monday = [1.0] * 24
    tuesday = [0.6, 0.6, 0.1, 0.1, 0.1, 0.7, 0.7, 0.9, 0.9] + [1.2] * 15
    prices = _build_prices(_ts(2026, 12, 7, 0, 0), 48, monday + tuesday)
    entity = FakePricesEntity(
        prices,
        complete_days={dt.date(2026, 12, 7), dt.date(2026, 12, 8)},
    )
    opt = _make_optimizer(entity, duration=3)

    from custom_components.nordpool_optimizer import PersistentOptimalPeriod

    opt._persistent_periods = [PersistentOptimalPeriod(
        start_time=_ts(2026, 12, 7, 8, 0),
        end_time=_ts(2026, 12, 7, 11, 0),
        average_price=1.0,
        status="completed",
        calculation_time=_ts(2026, 12, 7, 7, 0),
        device_id="3h",
    )]

    periods = opt._calculate_daily_consecutive(_ts(2026, 12, 7, 13, 0))

    assert len(periods) == 1
    assert periods[0].start_time == _ts(2026, 12, 8, 2, 0)
    assert periods[0].end_time == _ts(2026, 12, 8, 5, 0)


def test_is_day_complete_nordpool_flags(monkeypatch):
    import custom_components.nordpool_optimizer as npo_mod
    from custom_components.nordpool_optimizer import PricesEntity

    fixed_now = _ts(2026, 10, 18, 15, 0)
    monkeypatch.setattr(npo_mod.dt_util, "now", lambda: fixed_now)

    pe = object.__new__(PricesEntity)
    pe._unique_id = "sensor.np"
    pe._np = SimpleNamespace(
        attributes={
            "raw_today": [{"start": _ts(2026, 10, 18, 0), "value": 1.0}] * 96,
            "raw_tomorrow": [{"start": _ts(2026, 10, 19, 0), "value": 1.0}] * 96,
            "tomorrow_valid": False,
        }
    )
    pe._hass = None
    pe._optimizer = None
    pe._cache_file = None

    assert pe.is_day_complete(_ts(2026, 10, 18, 0))
    assert not pe.is_day_complete(_ts(2026, 10, 19, 0))

    pe._np.attributes["tomorrow_valid"] = True
    assert pe.is_day_complete(_ts(2026, 10, 19, 0))
    assert not pe.is_day_complete(_ts(2026, 10, 20, 0))
