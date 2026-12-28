"""Transcription for the API: like a regular file, but a short phrase is ready faster."""
import numpy as np

from file_job import SHORT, FileJob
from wav import HEADER
from whisper_server import options


class ApiJob(FileJob):
    def _transcribe(self, wav):
        if self.duration > SHORT:
            return super()._transcribe(wav)
        self._stage("Transcribing")
        pcm = np.fromfile(wav, np.int16, offset=HEADER)

        def work(server, call):
            self.segments = server.clean(pcm, 0, call, **options(self.cfg))
            if self.language == "auto" and self.segments:
                self.language = server.language or "auto"
        self._ask(work)
