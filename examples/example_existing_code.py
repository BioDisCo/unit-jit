"""Wrap an imported function and prepare a bound method from the same library."""

from kinematics import Trip, velocity
from pint import UnitRegistry

from unit_jit import prepare, unit_jit


def main():
    u = UnitRegistry()
    elapsed = 10 * u.second

    fast_velocity = unit_jit(velocity)
    speed = fast_velocity(120 * u.meter, elapsed=elapsed)
    print(speed.to("m/s"))  # 12 m/s

    trip = Trip(0 * u.meter)
    advance = prepare(trip.advance, speed, elapsed=elapsed)
    print(trip.distance.to("m"))  # 0 m after preparation
    print(advance(speed, elapsed=elapsed).to("m"))  # 120 m
    print(advance(speed, elapsed=elapsed).to("m"))  # 240 m


if __name__ == "__main__":
    main()
