"""Text during recording. While a phrase is being said, whisper-server transcribes it from its start again and again:
this is the draft. When the phrase ends, it is transcribed properly and never revisited."""
import difflib
import logging
import os
import re
import threading
import time

import numpy as np
from PySide6.QtCore import QThread, Signal

import fast_draft
import paths
from engine import Cancelled, gpu_then_cpu, pick_gpu
from processes import kill
from wav import HEADER, RATE
from whisper_server import WhisperServer, invented, spoken, window

log = logging.getLogger("engine")

FRAME = RATE * 30 // 1000
STEP, MAX_CUT = 10 * RATE, 28 * RATE  # without drafts: how often to update the text; how much audio to take at once
PHRASE, LONG = 3 * RATE, 12 * RATE    # shorter phrases are not ended, longer ones are cut even without a pause
PAUSE = 0.6     # s, after such a pause the phrase is over
SLOW = 5        # s, if a draft takes longer, the computer cannot keep up and drafts are useless


def loudness(pcm):
    """Loudness by frame, and which frames are quieter than the background and noticeably quieter than speech."""
    n = len(pcm) // FRAME
    rms = np.sqrt((pcm[:n * FRAME].reshape(n, FRAME).astype(np.float32) ** 2).mean(axis=1))
    floor, loud = np.percentile(rms, (10, 90))
    return rms, rms < max(12.0, min(floor * 2, loud / 4))


def phrase_end(pcm):
    """Where the last finished phrase ended: the middle of the pause after it. 0 if there is none."""
    if len(pcm) < FRAME:
        return 0
    need = round(PAUSE * RATE / FRAME)
    run = best = 0
    for i, q in enumerate(loudness(pcm)[1]):
        run = run + 1 if q else 0
        if run >= need and run <= i:  # silence at the very beginning does not count as a phrase
            best = i + 1 - run // 2
    return best * FRAME


def without_loops(text):
    """On a short window Whisper sometimes repeats the same thing in a row. Keep it once."""
    text = re.sub(r"(?<!\S)(\S+(?: \S+){2,}?)(?: \1)+(?!\S)", r"\1", text)
    return re.sub(r"(?<!\S)(\S+(?: \S+)?)(?: \1){2,}(?!\S)", r"\1", text)  # people repeat a word or two in a row as well


def unsaid(draft, clean):
    """The end of the draft that is not in the final text yet."""
    words = draft.split()
    match = difflib.SequenceMatcher(None, [spoken(w) for w in words], spoken(clean).split(), autojunk=False)
    last = [b for b in match.get_matching_blocks() if b.size]
    return " ".join(words[last[-1].a + last[-1].size:]) if last else ""


def find_cut(pcm, final):
    """Where to cut a piece without breaking a word: at the last pause of its second half,
    or, if there are no pauses, at the quietest place there."""
    if final and len(pcm) < MAX_CUT:
        return len(pcm)
    rms, quiet = loudness(pcm)
    half = len(rms) // 2
    run = 0
    best = 0
    for i, q in enumerate(quiet):
        run = run + 1 if q else 0
        if run >= 10 and i - run // 2 >= half:  # a pause of 0.3 s or more
            best = i - run // 2
    smooth = np.convolve(rms[half:], np.ones(5) / 5, "valid")
    return (best or half + int(smooth.argmin()) + 2) * FRAME


class LiveJob(QThread, WhisperServer):
    """Reads the growing WAV from disk, so falling behind does not pile up in memory."""
    segment = Signal(object)
    draft = Signal(object)  # start of the phrase still being said, replaces the previous draft. None - there is none
    status = Signal(str)
    lag = Signal(float)
    done = Signal(object, str)

    def __init__(self, wav, cfg, gpus, parent=None):
        super().__init__(parent)
        self.wav, self.cfg, self.gpus = wav, dict(cfg), gpus
        self._finish = threading.Event()
        self._cancelled = threading.Event()
        self.segments = []
        self.fast = None  # a separate engine for drafts, if it is turned on
        self.lock = threading.RLock()  # so that its draft does not overtake the final text of the same phrase
        self.drafting = paths.VAD_MODEL.exists()  # without speech detection the draft makes up phrases on silence
        self.cost = 2.0  # s, how long the final transcription of a phrase takes
        self.rest = 1.5  # the next draft comes no sooner than this many times the previous one's duration
        self.tries = 2   # after this many slow drafts in a row we do without them

    def finish(self):
        """The recording is over: transcribe the rest and finish."""
        self._finish.set()

    def cancel(self):
        self._cancelled.set()
        self._finish.set()
        kill(self._proc)

    def run(self):
        segments = self.segments
        try:
            self.status.emit("Loading model")
            if fast_draft.ready(self.cfg):
                self.fast = fast_draft.FastDraft(self.wav, self.cfg["language"], self.draft.emit, self.lock)
                self.fast.start()
            url = gpu_then_cpu(self._serve, pick_gpu(self.cfg["device"], self.gpus),
                               lambda: self.status.emit("The GPU failed, switching to the CPU"))
            self.status.emit("Listening")
            self._loop(url, segments)
            self._stop_fast()
            self.draft.emit(None)
            self.done.emit(segments, "")
        except Cancelled:
            self._stop_fast()
            self.done.emit(None, "")
        except Exception as e:
            self._stop_fast()  # its draft must not come after done
            if self._cancelled.is_set():
                self.done.emit(None, "")
            else:
                log.exception("live text stopped")
                self.done.emit(segments, str(e) or "Transcription was interrupted")
        finally:
            kill(self._proc)

    def _serve(self, gpu):
        # the CPU needs more rest, everything else runs on it too. And a GPU warms up the first time
        self.rest, self.tries = (3, 1) if gpu is None else (1.5, 2)
        return super()._serve(gpu)

    def _loop(self, url, segments):
        pos = due = slow = 0
        draft = None  # what is shown in grey now
        with open(self.wav, "rb") as f:
            while not self._cancelled.is_set():
                final = self._finish.is_set()  # check before reading so as not to lose the tail
                total = (f.seek(0, os.SEEK_END) - HEADER) // 2
                self.lag.emit(max(0, total - pos) / RATE)
                pcm = self._read(f, pos)
                if final and not len(pcm):
                    return
                fast = self._fast()
                if fast:
                    draft = None
                if cut := self._cut(pcm, final):
                    began = time.monotonic()
                    found = list(self._clean(url, pcm[:cut], pos / RATE))
                    self.cost = time.monotonic() - began
                    pos += cut
                    if draft and not final:  # some words may have come after the cut, keep them until a new draft
                        text = unsaid(draft[2], " ".join(text for _, _, text in found))
                        draft = (pos / RATE, draft[1], text) if text and draft[1] > pos / RATE else None
                    with self.lock:
                        rest = self.fast.cut(pos / RATE) if fast else None if final else draft
                        for seg in found:
                            segments.append(seg)
                            self.segment.emit(seg)
                        self.draft.emit(rest)
                    due = 0
                elif self.drafting and not fast and total >= due and len(pcm) >= RATE:
                    began = time.monotonic()
                    draft = self._sketch(url, pcm, pos / RATE)
                    self.draft.emit(draft)
                    took = time.monotonic() - began
                    due = total + int(max(0.5, self.rest * took) * RATE)
                    slow = slow + 1 if took > SLOW else 0
                    if slow == self.tries:
                        self.drafting = False
                        draft = None
                        self.draft.emit(None)
                else:
                    self._finish.wait(0.2)
        raise Cancelled

    def _stop_fast(self):
        if self.fast:
            self.fast.stop()

    def _fast(self):
        return bool(self.fast) and self.fast.works()

    @staticmethod
    def _read(f, pos):
        f.seek(HEADER + pos * 2)
        raw = f.read(MAX_CUT * 2)
        return np.frombuffer(raw[:len(raw) // 2 * 2], np.int16)

    def _cut(self, pcm, final):
        """How much audio is ready for the final transcription. 0 - the phrase is still being said."""
        if final or len(pcm) >= MAX_CUT:
            return find_cut(pcm, final)
        if not self.drafting and not self._fast():
            return find_cut(pcm, False) if len(pcm) >= STEP else 0
        least = max(PHRASE, int(1.5 * self.cost * RATE))  # the computer cannot do it more often
        if len(pcm) < least:
            return 0
        return phrase_end(pcm) or (find_cut(pcm, False) if len(pcm) >= max(LONG, least) else 0)

    def _sketch(self, url, pcm, offset):
        """A draft: fast and without word times."""
        answer = self._ask(url, pcm, audio_ctx=window(pcm, 512), vad="true", no_timestamps="true",
                           token_timestamps="false", beam_size=1, best_of=1, temperature_inc=0)
        text = without_loops(" ".join(answer.get("text", "").split()))
        return (offset, offset + len(pcm) / RATE, text) if text and not invented(text) else None
