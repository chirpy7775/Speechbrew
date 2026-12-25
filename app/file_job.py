"""Распознавание готового файла: ffmpeg достаёт звук, whisper-cli превращает его в текст."""
import logging
import re
import shutil
import subprocess
import threading
import uuid

from PySide6.QtCore import QThread, Signal

import paths
from engine import Cancelled, Failure, Stages, common_args, explain, gpu_name, gpu_then_cpu, is_credits, pick_gpu
from processes import kill, spawn
from wav import HEADER, RATE, boost_file

log = logging.getLogger("engine")

DURATION = re.compile(r"^\s*Duration: (\d+):(\d+):(\d+)", re.M)
AUDIO_TRACK = re.compile(r"^\s*Stream #\d+:\d+(?:\[\w+\])?(?:\((\w+)\))?: Audio:", re.M)
SEGMENT = re.compile(r"^\[(\d+):(\d+):(\d+)\.(\d+) --> (\d+):(\d+):(\d+)\.(\d+)\]\s*(.*)$")


def mix_args(info):
    """OBS пишет микрофон и звук компьютера отдельными дорожками, их надо сложить.
    Дорожки на разных языках (дубляж фильма) не складываем: ffmpeg возьмёт основную."""
    tracks = AUDIO_TRACK.findall(info)
    if len(tracks) < 2 or len(set(tracks) - {"", "und"}) > 1:
        return []
    chain = "".join(f"[0:a:{i}]aresample={RATE}:async=1:first_pts=0[a{i}];" for i in range(len(tracks)))
    inputs = "".join(f"[a{i}]" for i in range(len(tracks)))
    return ["-filter_complex", f"{chain}{inputs}amix=inputs={len(tracks)}:duration=longest[mix]", "-map", "[mix]"]


def check_space(info, folder):
    """Извлечённый звук занимает 115 МБ в час. Лучше сказать заранее, чем упасть на середине."""
    if m := DURATION.search(info):
        need = (int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])) * RATE * 2 + 50_000_000
        free = shutil.disk_usage(folder).free
        if free < need:
            raise Failure(f"Not enough disk space: {need // 1_000_000} MB needed, {free // 1_000_000} MB free.")


class FileJob(QThread):
    segment = Signal(object)
    progress = Signal(float)
    status = Signal(str)
    restarted = Signal()          # начали заново на процессоре, прежние сегменты не нужны
    done = Signal(object, str)    # сегменты, ошибка ("" = успех, None-сегменты = отмена)

    def __init__(self, source, cfg, gpus, parent=None):
        super().__init__(parent)
        self.source, self.cfg, self.gpus = str(source), dict(cfg), gpus
        self._cancelled = False
        self._proc = None
        self.stages = Stages()
        self.segments = []  # доступно и после отмены, чтобы сохранить уже распознанное

    def cancel(self):
        self._cancelled = True
        kill(self._proc)

    def _start(self, args, **kw):
        if self._cancelled:
            raise Cancelled
        self._proc = spawn(args, **kw)
        if self._cancelled:  # отмена пришла между проверкой и запуском
            kill(self._proc)
        return self._proc

    def _stage(self, name, note=""):
        self.stages.enter(note or name)  # note - как назвать этап в журнале
        self.status.emit(name)

    def run(self):
        wav = paths.TMP / f"{uuid.uuid4().hex}.wav"
        try:
            self._stage("Extracting audio")
            duration = self._extract(wav)
            result = gpu_then_cpu(lambda gpu: self._whisper(wav, duration, gpu),
                                  pick_gpu(self.cfg["device"], self.gpus), self._switched_to_cpu)
            self.done.emit(result, "")
        except Cancelled:
            self.done.emit(None, "")
        except Exception as e:  # иначе окно навсегда останется в состоянии «идёт»
            log.exception("could not transcribe %s", self.source)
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
                raise Failure("The file has no audio track")
            raise Failure("Could not read the file. " + (err.splitlines()[-1] if err else ""))
        duration = (wav.stat().st_size - HEADER) / 2 / RATE
        if duration < 0.1:
            raise Failure("The file has no audio")
        boost_file(wav)
        return duration

    def _whisper(self, wav, duration, gpu):
        self._stage("Loading model")
        p = self._start([paths.WHISPER_CLI, *common_args(self.cfg, gpu), "-pp", "-f", paths.rel(wav)],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        lines = []

        def read_log():
            for raw in p.stderr:
                line = raw.decode("utf-8", "replace").rstrip()
                if m := re.search(r"progress =\s*(\d+)%", line):
                    self.progress.emit(int(m[1]) / 100)
                elif ": processing '" in line:  # модель загружена
                    self._stage(*(("Finding speech",) if "--vad" in p.args else ("Transcribing", "First text")))
                elif "Reduced audio" in line:
                    self._stage("Transcribing", "First text")
                else:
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
        log.info("transcribed %.0f s of audio on %s with %s: %s", duration, gpu_name(gpu, self.gpus),
                 self.cfg["model"], self.stages.told())
        return segments
