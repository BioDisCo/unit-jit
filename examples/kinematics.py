"""An ordinary Python module used by example_existing_code.py."""


def velocity(distance, *, elapsed):
    return distance / elapsed


class Trip:
    def __init__(self, distance):
        self.distance = distance

    def advance(self, speed, *, elapsed):
        self.distance += speed * elapsed
        return self.distance
