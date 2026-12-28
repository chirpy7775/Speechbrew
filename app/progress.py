"""How much is done and how much is left."""
import time

import export


class Progress:
    def __init__(self):
        self.started = self.since = time.monotonic()
        self.fraction = 0.0
        self.first = None    # the fraction at which transcription itself began
        self.stage = ""
        self.paused = 0.0

    def pause(self):
        self.paused = time.monotonic()

    def resume(self):
        """The pause does not count."""
        away = time.monotonic() - self.paused
        self.started, self.since = self.started + away, self.since + away

    def enter(self, stage):
        self.stage = stage
        if stage == "Transcribing":  # the estimate starts here, without model loading and speech detection
            self.since, self.first = time.monotonic(), None

    def update(self, fraction):
        """Returns the status line. Never goes back: the engine reports the fraction in two ways."""
        self.fraction = max(self.fraction, fraction)
        if self.stage != "Transcribing":
            return self.stage
        if self.first is None:
            self.first = self.fraction
        spent, passed = time.monotonic() - self.since, self.fraction - self.first
        if spent <= 8 or passed <= 0.01:  # too early to tell
            return self.stage
        return f"{self.stage}, about {export.clock(spent * (1 - self.fraction) / passed)} left"

    def spent(self):
        return export.clock(time.monotonic() - self.started)
