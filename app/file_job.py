"""Transcribes a finished file: ffmpeg extracts the audio, the engine turns it into text."""
import logging
import re
import shutil
import subprocess
import threading
import time
import uuid

import numpy as np
from PySide6.QtCore import QThread, Signal

import paths
from engine import BadInput, BadModel, Cancelled, Failure, Stages, gpu_name, is_credits
from live_job import MAX_CUT, find_cut
from processes import kill, spawn
from wav import HEADER, RATE, level_file
from whisper_server import FEW, Call, Dropped, Listener, letters, options

log = logging.getLogger("engine")

DURATION = re.compile(r"^\s*Duration: (\d+):(\d+):(\d+)", re.M)
AUDIO_TRACK = re.compile(r"^\s*Stream #\d+:\d+(?:\[\w+\])?(?:\((\w+)\))?: Audio:", re.M)
PART = 600 * RATE  # how much of a file the engine gets at once
SHORT = 28   # s, Whisper takes this much audio in one go
LEAST = 3    # s of speech without text that are worth listening to again


def mix_args(info):
    """OBS writes the microphone and computer sound as separate tracks, they have to be mixed.
    Tracks in different languages (a dubbed film) are not mixed: ffmpeg takes the main one."""
    tracks = AUDIO_TRACK.findall(info)
    if len(tracks) < 2 or len(set(tracks) - {"", "und"}) > 1:
        return []
    chain = "".join(f"[0:a:{i}]aresample={RATE}:async=1:first_pts=0[a{i}];" for i in range(len(tracks)))
    inputs = "".join(f"[a{i}]" for i in range(len(tracks)))
    return ["-filter_complex", f"{chain}{inputs}amix=inputs={len(tracks)}:duration=longest[mix]", "-map", "[mix]"]


def check_space(info, folder):
    """Extracted audio takes 115 MB per hour. Better to say so in advance than to fail halfway."""
    if m := DURATION.search(info):
        need = (int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])) * RATE * 2 + 50_000_000
        free = shutil.disk_usage(folder).free
        if free < need:
            raise Failure(f"Not enough disk space: {need // 1_000_000} MB needed, {free // 1_000_000} MB free.")


def unheard(segments, speech):
    """Where people talk but there is no text or next to none. speech - where the engine heard a voice, [(start, end)].
    Returns [(start, end, the segments that are there now)]."""
    from_, to = np.array(speech or [(0, 0)]).T

    def voice(start, end):
        return np.maximum(0, np.minimum(to, end) - np.maximum(from_, start)).sum()
    places, last = [], 0.0
    for seg in [*segments, None]:
        start, end = seg[:2] if seg else (max(last, to[-1]),) * 2
        for a, b, inside in ((last, start, []), (start, end, [seg])):
            if b <= a or letters(inside) >= FEW * voice(a, b):
                continue  # nothing is missing here
            if places and places[-1][1] >= a:
                places[-1] = places[-1][0], b, places[-1][2] + inside
            else:
                places.append((a, b, inside))
        last = max(last, end)
    return [place for place in places if voice(*place[:2]) >= LEAST]


def pieces(start, end, speech):
    """Splits a place into parts that Whisper takes in one go, at the pauses where possible."""
    parts = []
    for a, b in speech:
        if b <= start or a >= end:
            continue
        a, b = max(a - .2, start), min(b + .2, end)
        while b > a:
            if parts and b - parts[-1][0] <= SHORT:
                parts[-1][1] = b
                break
            cut = min(b, a + SHORT)
            parts.append([a, cut])
            a = cut
    return parts


class FileJob(QThread):
    """A file is read in parts, and it can be paused at any moment: later it goes on from the end of the last phrase."""
    segment = Signal(object)
    progress = Signal(float)
    status = Signal(str)
    done = Signal(object, str)    # segments, error ("" = success, None segments = cancelled)

    def __init__(self, source, cfg, keeper, parent=None):
        super().__init__(parent)
        self.source, self.cfg, self.keeper = str(source), dict(cfg), keeper
        self._cancelled = False
        self._proc = None
        self._call = Call()
        self._go = threading.Event()  # cleared while the engine is needed for something more important
        self._go.set()
        self.stages = Stages()
        self.segments = []  # available after cancelling too, to save what is already transcribed
        self.language, self.duration, self.failure = cfg["language"], 0.0, None  # details for the API

    def pause(self):
        self._go.clear()
        self._call.drop()

    def resume(self):
        self._go.set()

    def cancel(self):
        self._cancelled = True
        kill(self._proc)
        self._call.drop()
        self._go.set()

    def _start(self, args, **kw):
        if self._cancelled:
            raise Cancelled
        self._proc = spawn(args, **kw)
        if self._cancelled:  # cancelled between the check and the start
            kill(self._proc)
        return self._proc

    def _stage(self, name, note=""):
        self.stages.enter(note or name)  # note - what to call the stage in the log
        self.status.emit(name)

    def run(self):
        wav = paths.TMP / f"{uuid.uuid4().hex}.wav"
        try:
            self._stage("Extracting audio")
            self.duration = self._extract(wav)
            self._transcribe(wav)
            log.info("transcribed %.0f s of audio on %s with %s: %s", self.duration,
                     gpu_name(self.server.gpu, self.server.gpus), self.server.cfg["model"], self.stages.told())
            self.done.emit(self.segments, "")
        except Cancelled:
            self.done.emit(None, "")
        except Exception as e:  # otherwise the window would show it as running forever
            log.exception("could not transcribe %s", self.source)
            self.failure = e
            self.done.emit([], str(e) or type(e).__name__)
        finally:
            try:
                wav.unlink(missing_ok=True)
            except OSError:
                pass

    def _ask(self, work):
        """work(server, call) - a request to the engine. If a pause interrupts it, it is repeated after the pause.
        If the GPU fails, it is repeated on the CPU."""
        while True:
            if not self._go.is_set():
                stage = self.stages.name
                self.stages.enter("Paused")
                self._go.wait()
                self.stages.enter(stage)
            if self._cancelled:
                raise Cancelled
            call = self._call = Call()
            if self._cancelled or not self._go.is_set():  # between the check and the new call
                continue
            server = self.server = self.keeper.whisper()
            try:
                return work(server, call)
            except Dropped:
                pass
            except Cancelled:  # not this work: the engine was closed to load another model
                time.sleep(.1)
            except BadModel:
                raise
            except Failure:
                if self._cancelled:
                    raise Cancelled from None
                if server.gpu is None:
                    raise
                self.status.emit("The GPU failed, switching to the CPU")
                if not self.keeper.to_cpu(server):
                    raise

    def _extract(self, wav):
        ffmpeg = paths.FFMPEG
        info = self._start([ffmpeg, "-nostdin", "-hide_banner", "-i", self.source],
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE).communicate()[1].decode("utf-8", "replace")
        check_space(info, wav.parent)
        p = self._start([ffmpeg, "-nostdin", "-v", "error", "-y", "-i", self.source,
                         *mix_args(info), "-vn", "-sn", "-dn", "-ac", "1", "-ar", RATE, "-c:a", "pcm_s16le",
                         "-fflags", "+bitexact", "-flags", "+bitexact", "-map_metadata", "-1", wav],
                        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        err = p.communicate()[1].decode("utf-8", "replace").strip()
        if self._cancelled:
            raise Cancelled
        if p.returncode or not wav.exists():
            if "does not contain any stream" in err or "matches no streams" in err:
                raise BadInput("The file has no audio track")
            raise BadInput("Could not read the file. " + (err.splitlines()[-1] if err else ""))
        duration = (wav.stat().st_size - HEADER) / 2 / RATE
        if duration < 0.1:
            raise BadInput("The file has no audio")
        level_file(wav)
        return duration

    def _transcribe(self, wav):
        self.position = 0  # up to here the text is ready, in samples
        self.total = (wav.stat().st_size - HEADER) // 2
        speech = []
        self._stage(*(("Finding speech",) if self.cfg["skip_silence"] and paths.VAD_MODEL.exists() else
                      ("Transcribing", "First text")))
        while self.total - self.position > RATE // 10:  # Whisper does not take less
            self._ask(lambda server, call: self._read(server, call, wav, speech))
        if places := unheard(self.segments, speech):
            self._listen_again(wav, places, speech)

    def _read(self, server, call, wav, speech):
        """The next part of the file. Long ones are cut at a pause: while the engine looks for speech in a part
        it cannot be interrupted, and in a whole lecture that takes a minute."""
        start = self.position
        pcm = np.fromfile(wav, np.int16, min(PART, self.total - start), offset=HEADER + start * 2)
        if start + len(pcm) < self.total:
            pcm = pcm[:len(pcm) - MAX_CUT + find_cut(pcm[-MAX_CUT:], False)]
        speech[:] = [(a, min(b, start / RATE)) for a, b in speech if a < start / RATE]  # the rest will be found again

        def heard(seg):
            a, b, text = seg
            if text and not is_credits(text):
                seg = (start / RATE + a, start / RATE + b, text)
                if not self.segments:
                    self._stage("Transcribing")
                self.segments.append(seg)
                self.segment.emit(seg)
            self.position = max(self.position, start + min(len(pcm), int(b * RATE)))
            self.progress.emit(self.position / self.total)

        def searched():
            if self.stages.name == "Finding speech":
                self._stage("Transcribing", "First text")
        try:
            server.read(pcm, call, Listener(
                heard, voice=lambda a, b: speech.append((start / RATE + a, start / RATE + b)), searched=searched,
                share=lambda done: self.progress.emit((start + done * len(pcm)) / self.total)),
                **options(self.cfg, self.language))
        finally:  # the language is recognized once, a pause must not change it in the middle of the file
            if self.language == "auto" and self.segments:
                self.language = server.language or "auto"
        self.position = start + len(pcm)

    def _listen_again(self, wav, places, speech):
        """Once in a while Whisper skips a phrase or writes made-up credits instead of it. Heard separately, it usually comes out.
        The text that is already there is never lost: only a longer one replaces it."""
        self._stage("Transcribing", "Second listening")
        try:
            for start, end, old in places:
                new = []
                for a, b in pieces(start, end, speech):
                    pcm = np.fromfile(wav, np.int16, int((b - a) * RATE), offset=HEADER + int(a * RATE) * 2)
                    new += self._ask(lambda server, call, pcm=pcm, a=a: server.clean(
                        pcm, a, call, **options(self.cfg, self.language)))
                log.info("second listening at %.0f-%.0f s: %d letters, was %d", start, end, letters(new), letters(old))
                if letters(new) > letters(old):
                    self.segments = sorted([seg for seg in self.segments if seg not in old] + new)
        except Cancelled:
            raise
        except Exception:  # not worth losing the whole transcript
            log.exception("could not listen again")
