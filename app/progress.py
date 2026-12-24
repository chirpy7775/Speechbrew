"""Сколько сделано и сколько осталось."""
import time

import export


class Progress:
    def __init__(self):
        self.started = self.since = time.monotonic()
        self.fraction = 0.0
        self.first = None    # доля, с которой началось само распознавание
        self.stage = ""

    def enter(self, stage):
        self.stage = stage
        if stage == "Transcribing":  # прогноз считаем отсюда, без загрузки модели и поиска речи
            self.since, self.first = time.monotonic(), None

    def update(self, fraction):
        """Возвращает строку состояния. Назад не идёт: движок сообщает долю двумя способами."""
        self.fraction = max(self.fraction, fraction)
        if self.stage != "Transcribing":
            return self.stage
        if self.first is None:
            self.first = self.fraction
        spent, passed = time.monotonic() - self.since, self.fraction - self.first
        if spent <= 8 or passed <= 0.01:  # судить ещё рано
            return self.stage
        return f"{self.stage}, about {export.clock(spent * (1 - self.fraction) / passed)} left"

    def spent(self):
        return export.clock(time.monotonic() - self.started)
