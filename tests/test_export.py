import random
import re
import unittest

import common  # noqa: F401  path to app
import export

PIECES = [  # this is how the engine cuts: 80 characters each, with scraps at the ends of phrases
    (0.0, 5.0, "Эта работа была начата в тысяча девятьсот двенадцатом году, то есть она возникла"),
    (5.0, 6.0, "уже задолго до"),
    (6.0, 10.5, "войны, и поэтому многое в ней сегодня выглядит иначе, чем тогда. С одной стороны,"),
    (10.5, 11.2, "это хорошо."),
    (11.2, 12.0, "С другой"),
    (12.0, 16.0, "стороны, читателю придётся нелегко, потому что привычных объяснений здесь нет."),
    (19.0, 20.0, "Да."),
    (23.0, 26.0, "Начнём с первой главы."),
]


class Subtitles(unittest.TestCase):
    def test_no_fragments(self):
        cues = export.cues(PIECES)
        texts = [t for _, _, t in cues]
        self.assertEqual(" ".join(texts), " ".join(t for _, _, t in PIECES))
        self.assertEqual(texts[-2:], ["Да.", "Начнём с первой главы."])  # pauses are not glued together
        for a, b, text in cues:
            self.assertLessEqual(len(text), export.CUE_MAX)
            self.assertLessEqual(b - a, export.CUE_SECONDS + .5)
        for text in texts[:-2]:
            self.assertGreaterEqual(len(text), 20, texts)
        self.assertFalse([t for t in texts if re.search(r"(^|\s)(до|С другой|и|в|с)$", t)], texts)

    def test_random_text_is_kept_and_ordered(self):
        rnd = random.Random(1)
        for _ in range(30):
            t, segments = 0.0, []
            for _ in range(rnd.randint(1, 60)):
                words = ["а" * rnd.randint(1, 14) + rnd.choice(["", "", "", ",", "."]) for _ in range(rnd.randint(1, 12))]
                end = t + rnd.uniform(.2, 6)
                segments.append((t, end, " ".join(words)))
                t = end + rnd.choice([0, 0, 0, .4, 2])
            cues = export.cues(segments)
            self.assertEqual(" ".join(c[2] for c in cues), " ".join(s[2] for s in segments))
            self.assertTrue(all(a <= b for a, b, _ in cues))
            self.assertTrue(all(x[1] <= y[0] + 1e-6 for x, y in zip(cues, cues[1:])))

    def test_long_word_and_empty(self):
        self.assertEqual(export.cues([]), [])
        self.assertEqual(export.srt([]), "")
        self.assertEqual(len(export.cues([(0, 30, "字" * 300)])), 1)  # a language without spaces does not break the splitting


if __name__ == "__main__":
    unittest.main()
