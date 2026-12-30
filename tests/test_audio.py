import os
import struct
import threading
import time
import unittest
from types import SimpleNamespace

import common
from common import Device, WindowsDevice, audio, np, paths, record


class Recording(unittest.TestCase):
    def test_mix_is_continuous(self):
        x, warnings, done, raw = record(lambda k, w: Device(k, .1 if k == "mic" else .2), 3)
        self.assertEqual((done, warnings), ([""], []))
        self.assertGreater(len(x) / audio.RATE, 2.5)
        self.assertGreater((np.abs(x - .3) < .01).mean(), .95)
        self.assertEqual(struct.unpack("<I", raw[40:44])[0], len(raw) - 44)

    def test_slow_second_device_does_not_cut_the_start(self):
        x, _, _, _ = record(lambda k, w: Device(k, .1 if k == "mic" else .2, 3 if k == "desktop" else 0), 5)
        self.assertGreater(len(x) / audio.RATE, 4.5)
        self.assertGreater((np.abs(x - .1) < .01).sum() / audio.RATE, 2.5)
        self.assertGreater((np.abs(x - .3) < .01).sum() / audio.RATE, 1)

    def test_follows_new_default_device(self):
        now = {"d": Device("Speakers", .2)}
        threading.Timer(1.5, lambda: now.update(d=Device("Headphones", .5))).start()
        x, warnings, _, _ = record(lambda k, w: now["d"], 5, "desktop")
        self.assertGreater((np.abs(x - .5) < .01).sum() / audio.RATE, 1.5)
        self.assertTrue(any("Headphones" in w for w in warnings), warnings)

    def test_unplugged_device_comes_back(self):
        start = time.monotonic()
        broken = lambda: 1 < time.monotonic() - start < 2
        x, warnings, _, _ = record(
            lambda k, w: Device(k, .1, fail=broken) if k == "mic" else Device(k, .2), 6)
        self.assertTrue(any("Not recording: microphone" in w for w in warnings))
        self.assertGreater(len(x) / audio.RATE, 5)
        self.assertAlmostEqual(float(x[-1600:].mean()), .3, 1)

    def test_starved_thread_does_not_tear_speech(self):
        """The CPU is busy, and the recording thread wakes up to a second late."""
        real, late = time.sleep, iter([.3, .05, 1.0, .2, .6] * 50)

        def sleep(t):
            real(t + next(late) if threading.current_thread().__class__ is audio._Source else t)
        time.sleep = sleep
        try:
            x, _, done, _ = record(lambda k, w: WindowsDevice(k), 5, "desktop")
        finally:
            time.sleep = real
        self.assertEqual(done, [""])
        self.assertGreater(len(x) / audio.RATE, 3.5)
        steps = np.diff(np.round(x * 32767).astype(int))
        self.assertEqual(set(steps.tolist()) - {1, 0, 2, -19999}, set())
        self.assertLess(abs(int(steps[steps > -100].sum()) - len(x)), 200)

    def test_stuttering_device_does_not_tear_speech(self):
        """Remote desktop: the device freezes for half a second and continues from the same place."""
        class Stuttering(WindowsDevice):
            def played(self):
                whole, part = divmod(super().played(), 1)
                return whole * .4 + min(part, .4)
        x, _, _, _ = record(lambda k, w: Stuttering(k), 4, "desktop")
        self.assertGreater(len(x) / audio.RATE, 1.4)
        steps = np.diff(np.round(x * 32767).astype(int))
        self.assertEqual(set(steps.tolist()) - {1, 0, 2, -19999}, set())
        # the microphone is recorded without gaps even when computer sound is far behind
        x, _, _, _ = record(lambda k, w: Device(k, .1) if k == "mic" else Stuttering(k), 7)
        self.assertGreater(len(x) / audio.RATE, 3.5)
        self.assertEqual(int((x < .09).sum()), 0)

    def test_pause_in_computer_audio_keeps_its_length(self):
        class Paused(WindowsDevice):
            def playing(self, i):
                return not 1.5 * audio.RATE <= i < 4 * audio.RATE
        x, _, _, _ = record(lambda k, w: Paused(k), 5.5, "desktop")
        quiet = np.flatnonzero(x == 0)
        # the thread may have woken up after the pause ended, then it is a bit shorter; speech is still intact
        self.assertAlmostEqual(len(quiet) / audio.RATE, 2.5, delta=.15)
        self.assertEqual(quiet[-1] - quiet[0] + 1, len(quiet))
        self.assertAlmostEqual(quiet[0] / audio.RATE, 1.5, delta=.06)

    def test_full_disk_is_reported_and_recording_kept(self):
        original = audio.WavFile.__init__

        class Full:
            def __init__(self, f):
                self.f, self.left = f, 60000

            def write(self, data):
                self.left -= len(data)
                if self.left < 0:
                    raise OSError(28, "No space left on device")
                return self.f.write(data)

            def __getattr__(self, name):
                return getattr(self.f, name)

        def init(wav, path):
            original(wav, path)
            wav.f = Full(wav.f)
        audio.WavFile.__init__ = init
        try:
            x, _, done, raw = record(lambda k, w: Device(k), 3, "mic")
        finally:
            audio.WavFile.__init__ = original
        self.assertEqual(len(done), 1)
        self.assertIn("disk is full", done[0])
        self.assertGreater(len(x), 16000)
        self.assertEqual(struct.unpack("<I", raw[40:44])[0], len(raw) - 44)

    def test_recording_reaches_the_disk_while_it_goes(self):
        path, synced, real = paths.RECORDINGS / "long.wav", [], os.fsync
        path.unlink(missing_ok=True)
        os.fsync = lambda f: synced.append(f) or real(f)
        try:
            wav = audio.WavFile(path)
            for _ in range(250):
                wav.write(np.ones(audio.RATE // 10, np.int16))
        finally:
            os.fsync = real
        self.assertEqual(len(synced), 3)  # the header right away and twice 10 s
        raw = path.read_bytes()
        self.assertEqual(struct.unpack("<I", raw[40:44])[0], 20 * audio.RATE * 2)
        with self.assertRaises(FileExistsError):
            audio.WavFile(path)
        wav.close()
        self.assertEqual(struct.unpack("<I", path.read_bytes()[40:44])[0], 25 * audio.RATE * 2)

    def test_no_device_at_all(self):
        def find(kind, wanted):
            raise RuntimeError("no microphone found")
        _, _, done, _ = record(find, .5, "mic")
        self.assertEqual(done, ["no microphone found"])

    @unittest.skipUnless(paths.WINDOWS, "only Windows has this")
    def test_device_with_any_format_is_opened(self):
        """Some USB microphones have a format that soundcard refuses, so the device's own format must not matter."""
        mf, asked = audio.library().mediafoundation, []

        def initialize(this, mode, flags, duration, period, wanted, session):
            sound = bytes(mf._ffi.buffer(mf._ffi.cast("char *", wanted), 18))
            asked.append((mode, flags, duration, struct.unpack("<HHIIHHH", sound)))
            return 0
        client = SimpleNamespace(lpVtbl=SimpleNamespace(Initialize=initialize))  # GetMixFormat is not even asked for
        rec = mf._Recorder([[client]], audio.RATE, 1, audio.RATE * 2, False)
        self.assertEqual((rec.samplerate, rec.channelmap), (16000, [0]))
        self.assertEqual(asked, [(0, 0x88180000, 20_000_000, (3, 1, 16000, 64000, 4, 32, 0))])
        mf._Recorder([[client]], audio.RATE, 1, audio.RATE * 2, True)
        self.assertEqual(asked[1][1], 0x881a0000)

    def test_reason_goes_to_the_log_once(self):
        def find(kind, wanted):
            if kind == "mic":
                raise AssertionError
            return Device(kind, .2)
        with self.assertLogs("audio") as logged:
            _, warnings, _, _ = record(find, 5)
        self.assertEqual([line.splitlines()[0] for line in logged.output if "mic" in line.splitlines()[0]],
                         ["WARNING:audio:cannot record mic: AssertionError"])
        self.assertEqual(warnings, ["Not recording: microphone. Trying to reconnect."])

    def test_silent_microphone_warning(self):
        old, audio.SILENT_AFTER = audio.SILENT_AFTER, 1
        try:
            _, warnings, _, _ = record(lambda k, w: Device(k, 0 if k == "mic" else .2), 3)
            _, quiet, _, _ = record(lambda k, w: Device(k, .001), 3)
        finally:
            audio.SILENT_AFTER = old
        self.assertTrue(any("microphone is silent" in w for w in warnings))
        self.assertEqual(quiet, [])

    def test_stalled_source_never_cuts_the_other(self):
        s = [audio._Source("mic", "", None), audio._Source("desktop", "", None)]
        s[0].chunks, s[0].available = [np.ones(100, np.float32)], 100
        self.assertEqual(len(s[0].take(60)), 60)
        self.assertEqual(s[0].take(60).tolist(), [1.0] * 40 + [0.0] * 20)


if __name__ == "__main__":
    unittest.main()
