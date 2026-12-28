"""Fast grey text. Nemotron listens to the recording continuously and adds words about half a second later,
but makes more mistakes than Whisper. So the final text still comes from Whisper, see live_job."""
import json
import logging
import socket
import struct
import subprocess
import threading
import time
import urllib.request

import models
import paths
from processes import auto_threads, kill, spawn
from wav import HEADER, RATE

log = logging.getLogger("engine")

LANGUAGES = {"ru": "ru-RU", "auto": "auto", "en": "en-US", "uk": "uk-UA", "de": "de-DE", "fr": "fr-FR", "es": "es-ES",
             "it": "it-IT", "pt": "pt-PT", "pl": "pl-PL", "tr": "tr-TR", "zh": "zh-CN", "ja": "ja-JP", "ko": "ko-KR"}
PIECE = RATE // 5
DELAY = 0.35    # s, words arrive this late, which tells whether a word was said before the cut or after it
PATIENCE = 10   # s, how long to wait for the start. After that Whisper writes the drafts until it does start
BEHIND = 5      # s, when this far behind the final text, it skips what is already transcribed
EVENT = "conversation.item.input_audio_transcription."


def ready(cfg):
    return bool(cfg.get("fast_live") and cfg["language"] in LANGUAGES and models.fast_installed())


class Nemo:
    """The engine with Nemotron in memory. Serves one recording after another."""

    def __init__(self):
        self.port, self._proc, self._lines, self._began = 0, None, [], 0.0

    def launch(self):
        self._began = time.monotonic()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        p = self._proc = spawn(
            [paths.NEMO, "serve", "--host", "127.0.0.1", "--port", self.port, "--no-ui",
             "--asr-model", paths.rel(paths.MODELS / models.FAST.file), "--device", "cpu",
             "--asr.backend.threads", min(4, auto_threads()),   # more does not make it faster
             "--asr.streaming.rnnt_right_context", "6",         # answers every 0.56 s
             "--asr.endpointing.enable=true",                    # splits speech into phrases itself
             "--asr.batching.state_arena_slots", "1",           # there is only one recording, extra memory is not needed
             "--max-upload-mb", "16384"],                       # otherwise it goes silent after 4.6 hours of recording
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

        def read_log():
            for raw in p.stderr:
                self._lines.append(raw.decode("utf-8", "replace").rstrip())
                del self._lines[:-40]
            p.stderr.close()
        self._reader = threading.Thread(target=read_log, daemon=True)
        self._reader.start()

    def wait(self):
        """Until the model is loaded. If it crashes instead, the reason goes to the log."""
        web = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        while self.alive():
            try:
                with web.open(f"http://127.0.0.1:{self.port}/health", timeout=2):
                    log.info("Nemotron is ready: %.1f s", time.monotonic() - self._began)
                    return
            except OSError:
                time.sleep(0.1)
        self._reader.join(2)
        log.warning("Nemotron stopped with code %s\n%s", self._proc.returncode, "\n".join(self._lines))

    def alive(self):
        return bool(self._proc) and self._proc.poll() is None

    def stop(self):
        kill(self._proc)


class Socket:
    """Just as much of WebSocket as is needed to talk to our own server."""

    def __init__(self, port):
        self.s = socket.create_connection(("127.0.0.1", port), timeout=10)
        self.s.settimeout(None)
        self.s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 32768)  # so that audio does not pile up in advance
        self.f = self.s.makefile("rb")
        self.s.sendall(f"GET /v1/audio/transcriptions/realtime HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                       "Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\n"
                       "Sec-WebSocket-Key: c3BlZWNoYnJldy1saXZlIQ==\r\n\r\n".encode())
        if b" 101 " not in self.f.readline():
            raise OSError("the live text engine refused the connection")
        while self.f.readline() not in (b"\r\n", b""):
            pass

    def send(self, data, kind=2):
        n = len(data)
        size = bytes([0x80 | n]) if n < 126 else b"\xfe" + struct.pack(">H", n)  # never longer than 64 KB
        self.s.sendall(bytes([0x80 | kind]) + size + bytes(4) + data)  # a mask of zeros changes nothing

    def tell(self, **event):
        self.send(json.dumps(event).encode(), 1)

    def events(self):
        while len(head := self.f.read(2)) == 2:
            kind, n = head[0] & 15, head[1] & 127
            if n >= 126:
                n = int.from_bytes(self.f.read(2 if n == 126 else 8), "big")
            data = self.f.read(n)
            if kind == 8:
                return
            if kind == 9:
                self.send(data, 10)
            elif kind == 1:
                yield json.loads(data)

    def close(self):
        try:
            self.s.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.s.close()


class FastDraft(threading.Thread):
    """Reads the same growing WAV as Whisper, but on its own. Sets failed if it did not work out."""

    def __init__(self, nemo, wav, language, show, lock):
        """show(draft): (start, end, text) or None. Called under lock."""
        super().__init__(daemon=True)
        self.nemo, self.wav, self.language, self.show, self.lock = nemo, wav, language, show, lock
        self.failed = self.connected = False
        self.started = time.monotonic()
        self.since = 0.0      # s, the text is final up to here
        self.pieces = []      # [(when heard, letters)], a word may come in parts
        self.phrase = ""      # what has come since the start of the phrase
        self.base = 0.0       # s, the place in the recording where the engine's clock starts
        self._bases = []
        self._stopped = threading.Event()
        self._socket = None

    def works(self):
        return not self.failed and (self.connected or time.monotonic() - self.started < PATIENCE)

    def cut(self, sec):
        """The final text is ready up to here. Returns what was said after it."""
        self.since = sec
        self.pieces = [p for p in self.pieces if p[0] > sec + DELAY]
        return self.text()

    def text(self):
        said = "".join(piece for _, piece in self.pieces)
        if not said.startswith(" "):
            said = said.partition(" ")[2]  # the tail of a word whose beginning is already in the final text
        said = " ".join(said.split())
        return (self.since, max(self.since, self.pieces[-1][0]), said) if said else None

    def stop(self):
        with self.lock:  # no more grey text after this
            self._stopped.set()
        if self._socket:
            self._socket.close()

    def run(self):
        try:
            self._socket = Socket(self.nemo.port)
            self._socket.tell(type="session.update", session=dict(sample_rate=RATE, language=LANGUAGES[self.language]))
            self.connected = True
            threading.Thread(target=self._feed, daemon=True).start()
            for event in self._socket.events():
                with self.lock:
                    if self._stopped.is_set():
                        return
                    self._hear(event)
            raise OSError("the live text engine closed the connection")
        except Exception as e:
            with self.lock:
                if self._stopped.is_set():
                    return
                log.warning("fast live text stopped: %s", e)
                self.failed, self.pieces = True, []
                self.show(None)
        finally:
            if self._socket:
                self._socket.close()

    def _feed(self):
        """Feeds new audio to the engine. If the engine cannot keep up, send itself waits."""
        try:
            with open(self.wav, "rb") as f:
                pos = 0
                while not self._stopped.is_set():
                    clean = int(self.since * RATE)
                    if clean > pos + BEHIND * RATE:
                        pos = clean
                        self._bases.append(clean / RATE)
                        self._socket.tell(type="input_audio_buffer.clear")
                    f.seek(HEADER + pos * 2)
                    pcm = f.read(PIECE * 2)
                    if len(pcm) < 2:
                        self._stopped.wait(0.05)
                        continue
                    pos += len(pcm) // 2
                    self._socket.send(pcm[:len(pcm) // 2 * 2])  # no need to amplify quiet speech, tested
        except OSError:
            pass  # the engine has stopped
        finally:
            self._socket.close()  # run will report the error

    def _hear(self, event):
        kind = event["type"]
        if kind == "input_audio_buffer.cleared":
            self.base, self.phrase, self.pieces = self._bases.pop(0), "", []
        elif kind == "error":
            raise OSError(event["error"].get("message", "unknown error"))
        elif kind == EVENT + "delta":
            self._add(event["delta"], event["audio_processed"])
        elif kind == EVENT + "completed":  # the phrase has ended, the last words may have been added
            whole = event["transcript"]
            if whole.startswith(self.phrase):
                self._add(whole[len(self.phrase):], event["audio_processed"])
            self.phrase = ""

    def _add(self, piece, heard):
        if piece:
            self.pieces.append((self.base + heard, piece if self.phrase else " " + piece.lstrip()))
            self.phrase += piece
            if self.pieces[-1][0] > self.since + DELAY:
                self.show(self.text())
            else:
                self.pieces.pop()
