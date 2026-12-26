"""Segment = (start, end, text), time in seconds."""


def stamp(sec, sep=","):
    ms = max(0, round(sec * 1000))
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02}{sep}{ms % 1000:03}"


def clock(sec):
    s = int(max(0, sec))
    return f"{s // 3600}:{s // 60 % 60:02}:{s % 60:02}"


def paragraph_break(prev, seg, length):
    """A new paragraph starts after a pause, or when the paragraph is already long and the phrase is finished."""
    return seg[0] - prev[1] >= 2 or (length > 600 and prev[2].rstrip()[-1:] in ".!?…")


def plain(segments):
    out, length, prev = [], 0, None
    for seg in segments:
        if prev:
            if paragraph_break(prev, seg, length):
                out.append("\n\n")
                length = 0
            else:
                out.append(" ")
        out.append(seg[2])
        length += len(seg[2])
        prev = seg
    return "".join(out) + "\n" if out else ""


def timed(segments):
    return "".join(f"[{clock(a)}] {t}\n" for a, _, t in cues(segments))


CUE_MAX, CUE_SECONDS = 84, 7     # a subtitle: two lines of 42 characters, no longer than 7 s


def _words(segments):
    """Words with approximate times: within a phrase, time is divided by the number of characters."""
    for a, b, text in segments:
        step, pos = (b - a) / max(1, len(text)), 0
        for word in text.split():
            pos = text.index(word, pos)
            yield a + pos * step, a + (pos + len(word)) * step, word
            pos += len(word)


def _cut_cost(word):
    """How bad it is to end a subtitle with this word."""
    end = word.rstrip("\"'»”)")[-1:]
    if end and end in ".!?…。！？":
        return 0
    if end and end in ",;:—–-，、":
        return 0.4
    return 1.8 if len(word) <= 3 else 1.0   # do not separate a preposition or conjunction from the next word


def _group(words):
    """Splits the words between pauses into subtitles with the lowest total penalty."""
    n = len(words)
    best, back = [0.0] + [float("inf")] * n, [0] * (n + 1)
    for end in range(1, n + 1):
        length, inside = -1, 0
        for start in range(end - 1, -1, -1):
            length += len(words[start][2]) + 1
            seconds = words[end - 1][1] - words[start][0]
            if start < end - 1:
                if length > CUE_MAX:
                    break
                inside += _cut_cost(words[start][2]) == 0
            cost = (best[start] + 0.4 + 0.3 * inside + max(0, 25 - length) / 12
                    + max(0, seconds - CUE_SECONDS) + (_cut_cost(words[end - 1][2]) if end < n else 0))
            if cost < best[end]:
                best[end], back[end] = cost, start
    cuts = [n]
    while cuts[-1]:
        cuts.append(back[cuts[-1]])
    cuts.reverse()
    return [(words[i][0], words[j - 1][1], " ".join(w[2] for w in words[i:j])) for i, j in zip(cuts, cuts[1:])]


def cues(segments):
    """Subtitles made from phrases. The engine cuts phrases by character count and leaves two-word scraps,
    so the words are put together again: by sentences, commas and pauses."""
    out, run = [], []
    for word in _words(segments):
        if run and word[0] - run[-1][1] >= 1:
            out += _group(run)
            run = []
        run.append(word)
    return out + _group(run) if run else out


def two_lines(text, width=42):
    """A subtitle is broken in the middle instead of stretching across the whole screen."""
    if len(text) <= width:
        return text
    spaces = [i for i, c in enumerate(text) if c == " "]
    if not spaces:
        return text
    i = min(spaces, key=lambda i: abs(i - len(text) / 2))
    return text[:i] + "\n" + text[i + 1:]


def srt(segments):
    return "".join(f"{i}\n{stamp(a)} --> {stamp(b)}\n{two_lines(t)}\n\n"
                   for i, (a, b, t) in enumerate(cues(segments), 1))


def vtt(segments):
    return "WEBVTT\n\n" + "".join(f"{stamp(a, '.')} --> {stamp(b, '.')}\n{two_lines(t)}\n\n"
                                  for a, b, t in cues(segments))


FORMATS = {"txt": plain, "srt": srt, "vtt": vtt}
