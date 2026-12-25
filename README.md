# Speechbrew

![Speechbrew window](screenshots/en3_file.png)

Инструкция на русском: [README.ru.md](README.ru.md)

Turns video, audio, microphone and computer sound into text. Works offline, on the CPU or any GPU with Vulkan (Intel, AMD, NVIDIA).

## Start

Releases have two archives:

- `Speechbrew-<version>-windows-x64.zip`: the regular one, about 101 MB. On the first start the program offers to download a model, so it needs the internet once.
- `Speechbrew-<version>-windows-x64-with-models.zip`: the same program with the Small and Large v3 Turbo models inside, about 865 MB. No internet needed.

Unpack the whole archive and run `Speechbrew.exe`. Needs 64-bit Windows. Tested on Windows 11.

Nothing to install. To move the program to another computer, copy the whole `Speechbrew` folder, models included.

To update, close the program, download the regular archive and unpack it over the old `Speechbrew` folder, replacing files. Your models, settings, recordings and transcripts stay.

## Files

Choose the speech language in **Settings**. Drop video, audio or a folder into the window and click **Start**. You can also drop files onto `Speechbrew.exe` itself, and transcription starts right away. Transcripts are saved next to the source file under the same name. Existing files are never overwritten: the new one gets a number. If that folder is read-only, or **Save transcripts next to the files** is off, they go to `transcriptions`. Double-click a row in the queue to see the transcript in its folder, or right-click it to open the transcript or the source file, or to transcribe just that row.

If you stop halfway, the text so far is saved as `<name> (incomplete)`. If a video has several audio tracks (OBS can record the microphone and computer sound separately), they are mixed, unless they are marked as different languages.

## Record

Press **Record** under the queue. The source is chosen in **Settings**: microphone, computer audio, or both (handy for online classes). Audio is written to `recordings` as you go, so it survives a crash, and even a power cut costs only the last seconds. The recording appears in the queue right away and goes ahead of the files that are waiting. If the computer cannot keep up with the speech, the text falls behind but nothing is lost.

If you plug in headphones during a recording and the device is set to `Default`, the program switches to them. It warns you when the microphone is silent, a device is disconnected or the disk is almost full.

While you speak, the current phrase is shown in grey and corrected on the go. After a pause it is transcribed once more and turns black. If the computer is too slow for that, the text appears in pieces about every 10 seconds. If a file is being transcribed when you press **Record**, live text starts right after it, and the other files wait until the recording ends. To see the grey words sooner, turn on **Faster live text** in **Settings**: they appear in about half a second. It needs one more model, Nemotron (742 MB, downloaded once), and about 1 GB of memory while recording. It runs on the CPU. The clean text still comes from the main model. Belarusian and Kazakh are not supported and work as before.

With **Redo the whole recording when it ends** on, the recording is transcribed again after you stop, and the clean text replaces the draft. If you turn off **Show text while recording**, the recording is transcribed only once, after you stop.

## Models

| Model | Size | Best for |
|---|---|---|
| Small | 190 MB | live text, slow computers |
| Large v3 Turbo | 574 MB | everyday use, best balance |
| Large v3 | 1.1 GB | best quality, slow |

Click **Models…** in **Settings** to download others. You can also put your own whisper.cpp `.bin` model into the `models` folder.
- "Preparing the GPU" on the first start: the graphics driver gets ready for the chosen model, which can take a minute. It happens again only after an update of the driver or the program, or with another model.
- The program thinks for too long: `data/log.txt` shows how many seconds each step took.

## Troubleshooting

- Quiet speech goes missing: turn off **Skip silence**.
- Out of memory: choose a smaller model.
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

To make a release, change `VERSION` in `app/paths.py`, build, then run `tools\build_windows.ps1 release`. Two archives appear next to `Speechbrew-src`: the regular one and one with models. They contain no settings, recordings or transcripts. After changing library versions, run `tools/licenses.py` and update `licenses/README.md`.

GitHub can do the same: push a tag `v<version>`, and the Release workflow builds the program, tests it and publishes both archives. Started by hand, it only builds and tests.

## License

Speechbrew is under the [GNU General Public License v3.0](LICENSE). It uses [whisper.cpp](https://github.com/ggml-org/whisper.cpp), Qt (PySide6), FFmpeg, Python and other components under their own licenses, all listed in [licenses](licenses/README.md).
