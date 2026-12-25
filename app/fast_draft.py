"""Быстрый серый текст. Nemotron слушает запись подряд и дописывает слова примерно через полсекунды,
но ошибается чаще Whisper. Поэтому чистовой текст всё равно делает Whisper, см. live_job."""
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
DELAY = 0.35    # с, слово приходит с таким опозданием, по нему и решаем, до разреза оно сказано или после
PATIENCE = 10   # с, сколько ждать запуска. Потом до самого запуска черновики пишет Whisper
BEHIND = 5      # с, если настолько отстал от чистового текста, пропускает уже распознанное
EVENT = "conversation.item.input_audio_transcription."


def ready(cfg):
    return bool(cfg.get("fast_live") and cfg["language"] in LANGUAGES and models.fast_installed())


class Socket:
    """Ровно столько от WebSocket, сколько нужно для разговора со своим же сервером."""

    def __init__(self, port):
        self.s = socket.create_connection(("127.0.0.1", port), timeout=10)
        self.s.settimeout(None)
        self.s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 32768)  # чтобы звук не копился впрок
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
        size = bytes([0x80 | n]) if n < 126 else b"\xfe" + struct.pack(">H", n)  # длиннее 64 КБ не бывает
        self.s.sendall(bytes([0x80 | kind]) + size + bytes(4) + data)  # маска из нулей ничего не меняет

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
    """Читает тот же растущий WAV, что и Whisper, но сам по себе. Если не вышло, ставит failed."""

    def __init__(self, wav, language, show, lock):
        """show(черновик): (начало, конец, текст) или None. Вызывается под lock."""
        super().__init__(daemon=True)
        self.wav, self.language, self.show, self.lock = wav, language, show, lock
        self.failed = self.connected = False
        self.started = time.monotonic()
        self.since = 0.0      # с, досюда текст уже чистовой
        self.pieces = []      # [(когда услышано, буквы)], слово может прийти по частям
        self.phrase = ""      # что пришло с начала фразы
        self.base = 0.0       # с, с какого места записи идёт счёт времени у движка
        self._bases = []
        self._stopped = threading.Event()
        self._proc = self._socket = None

    def works(self):
        return not self.failed and (self.connected or time.monotonic() - self.started < PATIENCE)

    def cut(self, sec):
        """Досюда готов чистовой текст. Возвращает то, что сказано после."""
        self.since = sec
        self.pieces = [p for p in self.pieces if p[0] > sec + DELAY]
        return self.text()

    def text(self):
        said = "".join(piece for _, piece in self.pieces)
        if not said.startswith(" "):
            said = said.partition(" ")[2]  # хвост слова, начало которого уже в чистовом тексте
        said = " ".join(said.split())
        return (self.since, max(self.since, self.pieces[-1][0]), said) if said else None

    def stop(self):
        with self.lock:  # после этого серого текста больше не будет
            self._stopped.set()
        kill(self._proc)

    def run(self):
        try:
            self._socket = Socket(self._serve())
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
            kill(self._proc)
            if self._socket:
                self._socket.close()

    def _serve(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self._proc = p = spawn(
            [paths.NEMO, "serve", "--host", "127.0.0.1", "--port", port, "--no-ui",
             "--asr-model", paths.rel(paths.MODELS / models.FAST.file), "--device", "cpu",
             "--asr.backend.threads", min(4, auto_threads()),   # с большим числом быстрее не становится
             "--asr.streaming.rnnt_right_context", "6",         # отвечает каждые 0,56 с
             "--asr.endpointing.enable=true",                    # само делит речь на фразы
             "--asr.batching.state_arena_slots", "1",           # запись одна, лишняя память не нужна
             "--max-upload-mb", "16384"],                       # иначе замолчит через 4,6 часа записи
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        lines = []

        def read_log():
            for raw in p.stderr:
                lines.append(raw.decode("utf-8", "replace").rstrip())
                del lines[:-40]
            p.stderr.close()
        reader = threading.Thread(target=read_log, daemon=True)
        reader.start()
        web = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        while not self._stopped.is_set():
            if p.poll() is not None:
                reader.join(2)
                raise OSError(f"code {p.returncode}\n" + "\n".join(lines))
            try:
                with web.open(f"http://127.0.0.1:{port}/health", timeout=2):
                    return port
            except OSError:
                time.sleep(0.1)
        raise OSError("stopped")

    def _feed(self):
        """Отдаёт движку новый звук. Если тот не успевает, send сам подождёт."""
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
                    self._socket.send(pcm[:len(pcm) // 2 * 2])  # тихую речь усиливать незачем, проверено
        except OSError:
            pass  # движок остановился
        finally:
            self._socket.close()  # об ошибке скажет run

    def _hear(self, event):
        kind = event["type"]
        if kind == "input_audio_buffer.cleared":
            self.base, self.phrase, self.pieces = self._bases.pop(0), "", []
        elif kind == "error":
            raise OSError(event["error"].get("message", "unknown error"))
        elif kind == EVENT + "delta":
            self._add(event["delta"], event["audio_processed"])
        elif kind == EVENT + "completed":  # фраза закончилась, могли добавиться последние слова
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
