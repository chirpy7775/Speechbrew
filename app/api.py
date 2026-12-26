"""API for other programs, the same as OpenAI's: whatever can talk to that one works here too.
Requests go one at a time but have their own engine, so they do not stop the file queue or a recording."""
import email
import errno
import hmac
import itertools
import json
import logging
import re
import select
import shutil
import socket
import socketserver
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from PySide6.QtCore import QObject, Qt, QTimer, Signal

import api_job
import export
import models
import paths
from engine import BadInput, Cancelled
from progress import Progress
from widgets import keep_awake

log = logging.getLogger("api")

CURRENT = "whisper-1"         # OpenAI's name for the model, here it means the one from Settings
FORMATS = ("json", "text", "srt", "verbose_json", "vtt")
# whisper-cli silently returns empty text for an unknown language, so we check it ourselves.
LANGUAGES = set("auto af am ar as az ba be bg bn bo br bs ca cs cy da de el en es et eu fa fi fo fr gl gu ha haw he hi hr ht "
                "hu hy id is it ja jw ka kk km kn ko la lb ln lo lt lv mg mi mk ml mn mr ms mt my ne nl nn no oc pa pl ps pt "
                "ro ru sa sd si sk sl sn so sq sr su sv sw ta te tg th tk tl tr tt uk ur uz vi yi yo yue zh".split())
FIELDS = 1 << 20              # bytes for all request fields except the file
RESERVE = 500_000_000         # bytes of disk space we never take
PLAYLISTS = b"#EXTM3U", b"ffconcat"


class Refusal(Exception):
    """An error response."""

    def __init__(self, status, message, param=None, code=None):
        super().__init__(message)
        self.status, self.param, self.code = status, param, code


def model_id(file):
    return file.removeprefix("ggml-").removesuffix(".bin")


def addresses():
    """This computer's network addresses. The one it goes online through comes first: the others often
    belong to virtual machines and cannot be reached from outside."""
    found = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))  # sends nothing, only picks the network adapter
            found.append(s.getsockname()[0])
    except OSError:
        pass
    try:
        found += socket.gethostbyname_ex(socket.gethostname())[2]
    except (OSError, UnicodeError):
        pass
    return [a for a in dict.fromkeys(found) if not a.startswith(("127.", "169.254."))]


class Body:
    """Request body: of known length or chunked, as some programs send it."""

    def __init__(self, file, headers):
        self.file = file
        self.chunked = "chunked" in headers.get("Transfer-Encoding", "").lower()
        length = headers.get("Content-Length", "0").strip()
        if not self.chunked and not re.fullmatch(r"[0-9]{1,18}", length):
            raise Refusal(400, "Wrong Content-Length header.")
        self.left = 0 if self.chunked else int(length)
        self.over = not self.chunked and not self.left

    def read(self):
        """The next piece, empty at the end."""
        if self.over:
            return b""
        if self.chunked and not self.left:
            size = self.file.readline(1000).split(b";")[0].strip()
            if not re.fullmatch(rb"[0-9a-fA-F]{1,15}", size):
                raise ConnectionError("broken chunk")
            self.left = int(size, 16)
            if not self.left:
                while self.file.readline(1000).strip():
                    pass
                self.over = True
                return b""
        data = self.file.read1(min(self.left, 1 << 16))
        if not data:
            raise ConnectionError("the client hung up")
        self.left -= len(data)
        if not self.left:
            if self.chunked:
                self.file.readline(1000)
            else:
                self.over = True
        return data


def read_form(body, headers, open_file):
    """Parses multipart/form-data on the fly: a lecture of a couple of gigabytes will not fit in memory.
    The file is written to open_file(name), other fields are returned as {name: [values]}."""
    boundary = headers.get_boundary()
    if headers.get_content_type() != "multipart/form-data" or not boundary:
        raise Refusal(400, "Send the request as multipart/form-data, with the audio in the 'file' field.")
    stop, data = b"\r\n--" + boundary.encode("latin-1", "replace"), b"\r\n"
    fields, taken, got_file = {}, 0, False

    def more():
        nonlocal data
        chunk = body.read()
        if not chunk:
            raise Refusal(400, "The request ended too early.")
        data += chunk

    def copy(mark, write):
        """Passes on everything up to the mark and drops the mark itself."""
        nonlocal data
        while (at := data.find(mark)) < 0:
            write(data[:1 - len(mark)])  # the tail may hold the beginning of the mark
            data = data[1 - len(mark):]
            more()
        write(data[:at])
        data = data[at + len(mark):]

    def text(mark):
        out = []

        def write(chunk):
            nonlocal taken
            taken += len(chunk)
            if taken > FIELDS:
                raise Refusal(413, "The request fields are too long.")
            out.append(chunk)
        copy(mark, write)
        return b"".join(out).decode("utf-8", "replace")

    text(stop)
    while True:
        while len(data) < 2:
            more()
        if data.startswith(b"--"):
            break
        part = email.message_from_string(text(b"\r\n\r\n").strip())
        name = part.get_param("name", "", "content-disposition")
        if name == "file" and not got_file:
            got_file = True
            with open_file(re.split(r"[\\/]", part.get_filename() or "audio")[-1]) as f:
                copy(stop, f.write)
        else:
            fields.setdefault(name, []).append(text(stop))
    while body.read():
        pass
    if not got_file:
        raise Refusal(400, "The 'file' field with the audio is missing.", "file")
    return fields


class Upload:
    """The uploaded file on disk. Never fills the disk completely."""

    def __init__(self, path, wanted):
        self.f, self.room, self.wanted = open(path, "xb"), 0, wanted

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.f.close()

    def write(self, data):
        if not self.wanted():
            raise Cancelled
        self.room -= len(data)
        if self.room < 0:  # free space is checked once per 64 MB
            free = shutil.disk_usage(paths.TMP).free - RESERVE
            if free < len(data):
                raise Refusal(507, "Not enough disk space for this file.")
            self.room = min(free, 1 << 26) - len(data)
        self.f.write(data)


def render(kind, segments, job):
    """The answer in the requested format: (content type, text)."""
    text = " ".join(t for _, _, t in segments)
    if kind == "json":
        return {"text": text}
    if kind == "verbose_json":
        return {"task": "transcribe", "language": job.language, "duration": round(job.duration, 2), "text": text,
                "segments": [{"id": i, "start": round(a, 3), "end": round(b, 3), "text": t}
                             for i, (a, b, t) in enumerate(segments)]}
    return text + "\n" if kind == "text" else export.FORMATS[kind](segments)


class Handler(BaseHTTPRequestHandler):
    """One connection, each has its own thread."""
    protocol_version = "HTTP/1.1"
    server_version, sys_version = f"Speechbrew/{paths.VERSION}", ""
    timeout = 60  # s, a silent client is not waited for any longer
    ROUTES = {"/": ("GET", "about"), "/v1": ("GET", "about"), "/v1/models": ("GET", "models"),
              "/v1/audio/transcriptions": ("POST", "transcribe")}

    def do_GET(self):
        self.api, self.body, self.number, self.name = self.server.api, None, next(self.server.api.numbers), ""
        try:
            self.body = Body(self.rfile, self.headers)
            if self.server is not self.api.server:  # the connection is left over from the previous settings
                raise Refusal(503, "The API was turned off or moved to another address.")
            path = urlsplit(self.path).path.rstrip("/") or "/"
            method, act = self.ROUTES.get(path, ("", ""))
            if not act:
                raise Refusal(404, f"Unknown address {path}. Audio goes to POST /v1/audio/transcriptions.")
            if method != self.command:
                raise Refusal(405, f"Use {method} for {path}.")
            if act != "about":
                self.check_key()
            self.reply(200, getattr(self, act)())
        except Refusal as e:
            self.refuse(e)
        except (ConnectionError, TimeoutError):  # the client left or went silent
            self.close_connection = True
        except Exception as e:
            log.exception("API request failed")
            self.refuse(Refusal(500, str(e) or type(e).__name__))

    do_POST = do_GET

    def check_key(self):
        key = self.api.cfg["api_key"]
        scheme, _, sent = self.headers.get("Authorization", "").partition(" ")
        if key and not (scheme.lower() == "bearer" and hmac.compare_digest(sent.strip().encode(), key.encode())):
            raise Refusal(401, "Wrong or missing API key. Send it in the header 'Authorization: Bearer <key>'.",
                          code="invalid_api_key")

    # ---------- responses ----------

    def about(self):
        return {"name": "Speechbrew", "version": paths.VERSION,
                "endpoints": [f"{method} {path}" for path, (method, _) in self.ROUTES.items() if path.count("/") > 1]}

    def models(self):
        ids = [CURRENT] * bool(self.api.cfg["model"]) + [model_id(file) for file, _ in models.installed()]
        return {"object": "list", "data": [{"id": i, "object": "model", "created": 0, "owned_by": "speechbrew"} for i in ids]}

    def transcribe(self):
        file = paths.TMP / f"{uuid.uuid4().hex}.upload"

        def open_file(name):
            self.name = name
            self.say("Receiving")
            return Upload(file, self.api.wanted)
        self.api.active.add(self.number)
        keep_awake(True)
        try:
            fields = read_form(self.body, self.headers, open_file)
            kind, cfg = self.options(fields)
            with open(file, "rb") as f:
                if f.read(8).startswith(PLAYLISTS):  # given a playlist, FFmpeg would open other files of this computer
                    raise Refusal(400, "Playlists are not supported, send the audio itself.", "file")
            segments, job, spent = self.api.transcribe(file, cfg, self.say, self.unwanted)
            answer = render(kind, segments, job)
            self.say(f"Done in {spent}" if segments else "No speech")
            return answer
        except Cancelled:
            self.say("Stopped")
            if self.gone():
                raise ConnectionError from None
            raise Refusal(503, "The API was turned off.") from None
        except (ConnectionError, TimeoutError):
            self.say("Stopped")
            raise
        finally:
            try:
                file.unlink(missing_ok=True)
            except OSError:
                pass  # the next launch will clean it up
            keep_awake(False)
            self.api.active.discard(self.number)

    def options(self, fields):
        """Checks the request fields. Returns (response format, recognition settings).
        prompt is not used: with it Whisper takes those words as already said and silently skips whole phrases."""
        def get(name, default=""):
            return fields.get(name, [""])[0].strip() or default
        kind = get("response_format", "json")
        if kind not in FORMATS:
            raise Refusal(400, f"Unknown response_format '{kind}'. Use one of: {', '.join(FORMATS)}.", "response_format")
        cfg = {**self.api.cfg, "model": self.find_model(get("model", CURRENT))}
        cfg["language"] = get("language", cfg["language"]).lower()
        if cfg["language"] not in LANGUAGES:
            raise Refusal(400, f"Unknown language '{cfg['language']}'. Use a two-letter code, such as en.", "language")
        if "word" in fields.get("timestamp_granularities[]", []) + fields.get("timestamp_granularities", []):
            raise Refusal(400, "Word timestamps are not supported, only segments.", "timestamp_granularities")
        return kind, cfg

    def find_model(self, name):
        have = {model_id(file): file for file, _ in models.installed()}
        file = self.api.cfg["model"] if name == CURRENT else have.get(model_id(name))
        if not have:
            raise Refusal(404, "No model yet. Open Models in Speechbrew and download one.", "model", "model_not_found")
        if not file:
            raise Refusal(404, f"The model '{name}' does not exist. Available: {', '.join([CURRENT, *have])}.",
                          "model", "model_not_found")
        return file

    # ---------- connection ----------

    def say(self, status, hint=""):
        self.api.told.emit(self.number, self.name, status, hint)

    def gone(self):
        """The client has disconnected and no longer needs the answer."""
        try:
            ready = select.select([self.connection], [], [], 0)[0]
            return bool(ready) and not self.connection.recv(1, socket.MSG_PEEK)
        except OSError:
            return True

    def unwanted(self):
        return self.gone() or not self.api.wanted()

    def reply(self, status, answer):
        plain = isinstance(answer, str)
        data = (answer if plain else json.dumps(answer, ensure_ascii=False)).encode()
        unread = not self.body or not self.body.over
        self.close_connection |= unread
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8" if plain else "application/json")
        self.send_header("Content-Length", str(len(data)))
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)
        if self.body and unread:  # many clients do not see the answer until they have sent everything
            end = time.monotonic() + 30
            while time.monotonic() < end and self.body.read():
                pass

    def refuse(self, e):
        if self.command == "POST":
            self.name = self.name or str(self.path)
            self.say("Error", str(e))
        try:
            self.reply(e.status, {"error": {"message": str(e), "param": e.param, "code": e.code,
                                            "type": "server_error" if e.status >= 500 else "invalid_request_error"}})
        except OSError:
            self.close_connection = True

    def send_error(self, code, message=None, explain=None):
        """Errors of the protocol itself, found by the base class."""
        self.body, self.close_connection = None, True
        self.reply(code, {"error": {"message": message or "Bad request", "param": None, "code": None,
                                    "type": "invalid_request_error"}})

    def log_request(self, code="-", size="-"):
        if self.command == "GET" and code == 200:
            return  # some programs ask for the model list every few seconds
        log.info("API: %s %a %s", self.client_address[0], self.requestline, int(code))

    def log_message(self, *_):
        pass


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = not paths.WINDOWS  # on Windows this option lets a program take a port already in use
    request_queue_size = 32

    def __init__(self, api, address):
        self.api = api
        super().__init__(address, Handler)

    def server_bind(self):
        if paths.WINDOWS:
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        socketserver.TCPServer.server_bind(self)  # HTTPServer also asks the network for the computer's name, which is slow

    def handle_error(self, request, client_address):
        log.info("API: %s disconnected", client_address[0])


class Api(QObject):
    told = Signal(int, str, str, str)  # request number, file name, state, details

    def __init__(self, cfg, gpus, rival, parent=None):
        """gpus() - GPUs, or None while they are being found or prepared. rival() - what the program itself is transcribing."""
        super().__init__(parent)
        self.cfg, self.gpus, self.rival = cfg, gpus, rival
        self.keeper = api_job.Keeper()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.free_memory)
        self.timer.start(10_000)
        self.server, self.problem = None, ""
        self.closing = False
        self.numbers = itertools.count(1)
        self.active = set()  # numbers of the requests being received, waiting or being transcribed
        self.line = []       # the order they are transcribed in

    def listen(self):
        """Turns the API on or off or moves it, as the settings say. Moving does not interrupt requests already started."""
        if self.server:
            self.server.shutdown()
            self.server.server_close()
        self.server, self.problem = None, ""
        if not self.wanted():
            return
        port = self.cfg["api_port"]
        try:
            self.server = Server(self, ("0.0.0.0" if self.cfg["api_network"] else "127.0.0.1", port))
        except OSError as e:
            busy = e.errno in (errno.EADDRINUSE, errno.EACCES)
            self.problem = f"Port {port} is taken by another program. Choose another one." if busy else \
                f"Could not open port {port}: {e.strerror or e}"
            return
        threading.Thread(target=self.server.serve_forever, args=(.2,), daemon=True).start()

    def wanted(self):
        return self.cfg["api"] and not self.closing

    def busy(self):
        return bool(self.active)

    def free_memory(self):
        """The model kept for short requests has not been needed for a while, or the API was turned off."""
        if not self.line:
            self.keeper.drop(api_job.KEEP if self.wanted() else 0)

    def close(self):
        """The program is closing: stops everything and waits until the requests clean up their files."""
        self.closing = True
        self.listen()
        end = time.monotonic() + 5
        while self.active and time.monotonic() < end:
            time.sleep(.05)
        self.keeper.drop()

    def transcribe(self, file, cfg, say, unwanted):
        """Waits for its turn and transcribes. Runs in the request's thread. Returns (segments, job, time taken)."""
        ticket = object()
        self.line.append(ticket)
        try:
            say("Waiting")
            while not unwanted():
                if self.line[0] is ticket and (gpus := self.gpus()) is not None:
                    break
                time.sleep(.05)
            else:
                raise Cancelled
            job, progress, out = api_job.ApiJob(file, cfg, gpus, self.keeper), Progress(), []

            def moved(fraction):
                progress.update(fraction)
                say(f"{int(progress.fraction * 100)}%")

            def restarted():
                progress.fraction = 0.0
            for signal, act in ((job.status, say), (job.progress, moved), (job.restarted, restarted),
                                (job.done, lambda *result: out.append(result))):
                signal.connect(act, Qt.DirectConnection)
            turns = api_job.Turns(job, self.rival)
            job.start()
            try:
                while not job.wait(50):
                    turns.tick()
                    if unwanted():
                        job.cancel()
            finally:
                turns.end()
            segments, error = out[0]
            if segments is None:
                raise Cancelled
            if error:
                raise Refusal(400 if isinstance(job.failure, BadInput) else 500, error)
            return segments, job, progress.spent()
        finally:
            self.line.remove(ticket)
