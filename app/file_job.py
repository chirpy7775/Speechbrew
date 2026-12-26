"""Transcribes a finished file: ffmpeg extracts the audio, whisper-cli turns it into text."""
import logging
import re
import shutil
import subprocess
import threading
import uuid

import numpy as np
from PySide6.QtCore import QThread, Signal

import paths
from engine import (
    DETECTED, BadInput, Cancelled, Failure, Stages, common_args, explain, gpu_name, gpu_then_cpu, is_credits, pick_gpu)
from processes import kill, spawn
from wav import HEADER, RATE, level_file
from whisper_server import FEW, Loaded, letters

log = logging.getLogger("engine")

DURATION = re.compile(r"^\s*Duration: (\d+):(\d+):(\d+)", re.M)
AUDIO_TRACK = re.compile(r"^\s*Stream #\d+:\d+(?:\[\w+\])?(?:\((\w+)\))?: Audio:", re.M)
SEGMENT = re.compile(r"^\[(\d+):(\d+):(\d+)\.(\d+) --> (\d+):(\d+):(\d+)\.(\d+)\]\s*(.*)$")
SPEECH = re.compile(r"VAD segment \d+: start = ([\d.]+), end = ([\d.]+)")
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
    segment = Signal(object)
    progress = Signal(float)
    status = Signal(str)
    restarted = Signal()          # started over on the CPU, the previous segments are not needed
    done = Signal(object, str)    # segments, error ("" = success, None segments = cancelled)

    def __init__(self, source, cfg, gpus, parent=None):
        super().__init__(parent)
        self.source, self.cfg, self.gpus = str(source), dict(cfg), gpus
        self._cancelled = False
        self._proc = self.server = None
        self.cpu_engine = None  # the engine process if it runs on the CPU
        self.stages = Stages()
        self.segments = []  # available after cancelling too, to save what is already transcribed
        self.language, self.duration, self.failure = cfg["language"], 0.0, None  # details for the API

    def cancel(self):
        self._cancelled = True
        kill(self._proc)
        if self.server:  # otherwise it would finish computing what nobody needs
            self.server.stop()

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
            duration = self.duration = self._extract(wav)
            result = gpu_then_cpu(lambda gpu: self._whisper(wav, duration, gpu),
                                  pick_gpu(self.cfg["device"], self.gpus), self._switched_to_cpu)
            self.done.emit(result, "")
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

    def _switched_to_cpu(self):
        self.restarted.emit()
        self.status.emit("The GPU failed, switching to the CPU")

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

    def _whisper(self, wav, duration, gpu):
        self._stage("Loading model")
        p = self._start([paths.WHISPER_CLI, *common_args(self.cfg, gpu), "-pp", "-f", paths.rel(wav)],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.cpu_engine = p if gpu is None else None
        lines, speech = [], []

        def read_log():
            for raw in p.stderr:
                line = raw.decode("utf-8", "replace").rstrip()
                if m := re.search(r"progress =\s*(\d+)%", line):
                    self.progress.emit(int(m[1]) / 100)
                elif ": processing '" in line:  # the model is loaded
                    self._stage(*(("Finding speech",) if "--vad" in p.args else ("Transcribing", "First text")))
                elif "Reduced audio" in line:
                    self._stage("Transcribing", "First text")
                elif m := SPEECH.search(line):
                    speech.append((float(m[1]), float(m[2])))
                else:
                    if m := DETECTED.search(line):
                        self.language = m[1]
                    lines.append(line)
                    del lines[:-200]
            p.stderr.close()
        reader = threading.Thread(target=read_log, daemon=True)
        reader.start()

        segments = self.segments = []
        for raw in p.stdout:
            m = SEGMENT.match(raw.decode("utf-8", "replace").strip())
            if not m:
                continue
            h1, m1, s1, f1, h2, m2, s2, f2 = map(int, m.groups()[:8])
            text = m[9].strip()
            if text and not is_credits(text):
                seg = (h1 * 3600 + m1 * 60 + s1 + f1 / 1000, h2 * 3600 + m2 * 60 + s2 + f2 / 1000, text)
                if not segments:
                    self._stage("Transcribing")
                segments.append(seg)
                self.segment.emit(seg)
                self.progress.emit(min(1.0, seg[1] / duration))
        code = p.wait()
        reader.join(5)
        p.stdout.close()
        if self._cancelled:
            raise Cancelled
        if code:
            raise explain(code, lines, gpu)
        if places := unheard(segments, speech):
            self._listen_again(wav, places, speech, gpu)
        log.info("transcribed %.0f s of audio on %s with %s: %s", duration, gpu_name(gpu, self.gpus),
                 self.cfg["model"], self.stages.told())
        return self.segments

    def _listen_again(self, wav, places, speech, gpu):
        """Once in a while Whisper skips a phrase or writes made-up credits instead of it. Heard separately, it usually comes out.
        The text that is already there is never lost: only a longer one replaces it."""
        server = self.server = Loaded(self.cfg, self.gpus, "second listening")
        if self._cancelled:
            server.stop()
        try:
            self._stage("Loading model", "Loading model again")
            url = server._serve(gpu)
            self.cpu_engine = server.cpu_engine
            self._stage("Transcribing", "Second listening")
            for start, end, old in places:
                new = []
                for a, b in pieces(start, end, speech):
                    pcm = np.fromfile(wav, np.int16, int((b - a) * RATE), offset=HEADER + int(a * RATE) * 2)
                    new += server._clean(url, pcm, a, language=self.language)
                log.info("second listening at %.0f-%.0f s: %d letters, was %d", start, end, letters(new), letters(old))
                if letters(new) > letters(old):
                    self.segments = sorted([seg for seg in self.segments if seg not in old] + new)
        except Exception:  # not worth losing the whole transcript
            if not self._cancelled:
                log.exception("could not listen again")
        finally:
            server.stop()
        if self._cancelled:
            raise Cancelled
