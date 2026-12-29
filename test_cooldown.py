import pytest

from presence import Presence


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def advance(self, seconds):
        self.now += seconds


@pytest.fixture
def clock():
    return FakeClock()


def test_first_appearance(clock):
    presence = Presence()
    assert presence.observe(True, clock.now)


def test_continuous_presence_does_not_repeat(clock):
    presence = Presence()
    assert presence.observe(True, clock.now)
    for seconds in (1, 10, 600):
        clock.advance(seconds)
        assert not presence.observe(True, clock.now)


@pytest.mark.parametrize("seconds, expected", [(9.99, False), (10, True), (11, True)])
def test_return_after_absence(clock, seconds, expected):
    presence = Presence()
    presence.observe(True, clock.now)
    clock.advance(30)
    assert not presence.observe(False, clock.now)
    clock.advance(seconds)
    assert presence.observe(True, clock.now) is expected
    assert not presence.observe(True, clock.now)


def test_switching_off_during_presence_does_not_rearm(clock):
    presence = Presence()
    presence.observe(True, clock.now)
    presence.pause(clock.now)
    clock.advance(120)
    assert not presence.observe(True, clock.now)


@pytest.mark.parametrize("after_resume, expected", [(5, False), (6, True)])
def test_off_time_is_excluded_but_previous_absence_counts(clock, after_resume, expected):
    presence = Presence()
    presence.observe(True, clock.now)
    presence.observe(False, clock.now)
    clock.advance(4)
    presence.pause(clock.now)
    clock.advance(120)
    presence.observe(False, clock.now)
    clock.advance(after_resume)
    assert presence.observe(True, clock.now) is expected
