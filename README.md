# Speechbrew

![Speechbrew window](screenshots/en3_file.png)

Инструкция на русском: [README.ru.md](README.ru.md)

Turns video, audio, microphone and computer sound into text. Works offline, on the CPU or any GPU with Vulkan (Intel, AMD, NVIDIA).

## Start

Download `Speechbrew-<version>-windows-x64.zip` (about 101 MB) from Releases, unpack the whole archive and run `Speechbrew.exe`. On the first start the program offers to download a model, so it needs the internet once. Needs 64-bit Windows. Tested on Windows 11.

Every time it starts, the program loads the model into memory, usually for a few seconds. **Start** and **Record** become available when it is ready. The model stays loaded until you close the program, and Large v3 Turbo takes about 1 GB of memory.

Nothing to install. To move the program to another computer, copy the whole `Speechbrew` folder, models included.

To update, close the program, download the new archive and unpack it over the old `Speechbrew` folder, replacing files. Your models, settings, recordings and transcripts stay.

## Files

Choose the speech language in **Settings**. Drop video, audio or a folder into the window and click **Start**. You can also drop files onto `Speechbrew.exe` itself, and transcription starts right away. Transcripts are saved next to the source file under the same name. Existing files are never overwritten: the new one gets a number. If that folder is read-only, or **Save transcripts next to the files** is off, they go to `transcriptions`. Double-click a row in the queue to see the transcript in its folder, or right-click it to open the transcript or the source file, or to transcribe just that row.

If you stop halfway, the text so far is saved as `<name> (incomplete)`. If a video has several audio tracks (OBS can record the microphone and computer sound separately), they are mixed, unless they are marked as different languages.

## Record

Press **Record** under the queue. The source is chosen in **Settings**: microphone, computer audio, or both (handy for online classes). Audio is written to `recordings` as you go, so it survives a crash, and even a power cut costs only the last seconds. The recording appears in the queue right away and goes ahead of the files. If a file is being transcribed, it is paused, and after the recording it goes on from the same place. If the computer cannot keep up with the speech, the text falls behind but nothing is lost.

If you plug in headphones during a recording and the device is set to `Default`, the program switches to them. It warns you when the microphone is silent, a device is disconnected or the disk is almost full.

While you speak, the current phrase is shown in grey and corrected on the go. After a pause it is transcribed once more and turns black. If the computer is too slow for that, the text appears in pieces about every 10 seconds. To see the grey words sooner, turn on **Use Nemotron while recording (faster)** in **Settings**: they appear in about half a second. It needs one more model, Nemotron (742 MB, downloaded once), and about 1 GB of memory. It runs on the CPU. The clean text still comes from the main model. Belarusian and Kazakh are not supported and work as before.

With **Redo the whole recording when it ends** on, the recording is transcribed again after you stop, and the clean text replaces the draft. If you turn off **Show text while recording**, the recording is transcribed only once, after you stop.

## Models

| Model | Size | Best for |
|---|---|---|
| Small | 190 MB | live text, slow computers |
| Large v3 Turbo | 574 MB | everyday use, best balance |
| Large v3 | 1.1 GB | best quality, slow |

Click **Models…** in **Settings** to download others. You can also put your own whisper.cpp `.bin` model into the `models` folder.

## API for other programs

The **API** tab lets other programs send audio to Speechbrew and get the text back. It is off by default. It works like the OpenAI transcription API, so a program that supports that one usually needs only three things:

- Base URL: the address from the tab, for example `http://127.0.0.1:8484/v1`. If the program asks for the full address, add `/audio/transcriptions`.
- Model: any name, for example `whisper-1`. The model chosen in **Settings** always answers.
- API key: the one from the tab. If it is empty there, any text will do.

```
curl http://127.0.0.1:8484/v1/audio/transcriptions -F file=@lecture.mp3 -F model=whisper-1 -F response_format=srt
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8484/v1", api_key="any")
print(client.audio.transcriptions.create(model="whisper-1", file=open("lecture.mp3", "rb")).text)
```

| Field | Meaning |
|---|---|
| `file` | audio or video in any format the queue accepts, no size limit |
| `model` | not used: the model from **Settings** answers |
| `language` | two-letter code or `auto`; without it, the language from **Settings** |
| `response_format` | `json` (default), `text`, `srt`, `vtt` or `verbose_json` with the time of each phrase |

Requests are handled one at a time and come last: a recording and all the files in the queue go first. If a recording or a file starts in the middle of a request, the request is paused and goes on afterwards. So with a long queue the other program may stop waiting and report an error. The other options, such as **Mode** and **Skip silence**, come from **Settings**. Texts go only to the program that asked and are not saved. The answer comes when the whole file is done, so for long recordings raise the timeout in the other program.

To use it from other devices, set **Available to** to **Local network** and allow access if Windows asks. Set an API key too, otherwise anyone on that network can use it. The connection is not encrypted, so do not open the port to the internet.

`prompt` and `temperature` are accepted but not used: with a prompt Whisper can silently skip whole sentences.

Not supported: word timestamps, streaming (the text comes in one piece), translation, and web pages that call the API straight from the browser.

## Troubleshooting

- Quiet speech goes missing: turn off **Skip silence**.
- Out of memory: choose a smaller model.
- "Loading the model" takes long on the first start: the graphics driver gets ready for the chosen model, which can take a minute. It happens again only after an update of the driver or the program, or with another model.
- The program thinks for too long: `data/log.txt` shows how many seconds each step took.
- GPU errors: set **Run on** to **CPU**. If the GPU fails, the program switches to the CPU by itself.
- Windows SmartScreen warning: the program is not signed. Click **More info**, then **Run anyway**.

## Building from source

Only needed to change the program. The source is in the `Speechbrew-src` folder.

- Windows: `powershell -ExecutionPolicy Bypass -File tools\build_windows.ps1`. After editing `app`, add the word `app` at the end to update only that part.
- Linux: `tools/build_linux.sh`. The script is ready but has not been tested end to end.

Tests need a built `Speechbrew` folder next to `Speechbrew-src`. Run each file in `tests` like this:

```
..\Speechbrew\runtime\python\python.exe -B -s tests\test_audio.py
```

To make a release, change `VERSION` in `app/paths.py`, build, then run `tools\build_windows.ps1 release`. The archive appears next to `Speechbrew-src`. It contains no settings, recordings, transcripts or speech models. After changing library versions, run `tools/licenses.py` and update `licenses/README.md`.

GitHub can do the same: push a tag `v<version>`, and the Release workflow builds the program, tests it and publishes the archive. Started by hand, it only builds and tests.

## License

Speechbrew is under the [GNU General Public License v3.0](LICENSE). It uses [whisper.cpp](https://github.com/ggml-org/whisper.cpp), Qt (PySide6), FFmpeg, Python and other components under their own licenses, all listed in [licenses](licenses/README.md).
