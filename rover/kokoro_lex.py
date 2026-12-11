"""Kokoro's English word list (lexicon-us-en.txt) misses many everyday words ("make", "makes",
"that's"), and sherpa-onnx silently SKIPS any word it can't find. This fills the gaps: every word
of the system dictionary (/usr/share/dict) that the list lacks gets an espeak-ng pronunciation,
converted to Kokoro's phoneme symbols, and the combined list is saved next to the model as
lexicon-us-en-plus.txt (built once, ~1 minute; reused after that).

Numbers are spelled out in words before speaking (the word list has no digits).
"""

import os
import re
import unicodedata

PLUS = "lexicon-us-en-plus.txt"
WORD_LISTS = ["/usr/share/dict/american-english", "/usr/share/dict/words"]
# words people say that dictionaries leave out
EXTRA_WORDS = """okay ok gonna wanna gotta kinda sorta yeah yep nope hmm wow lyra nova rover robot robots
smartphone smartphones online offline email emails website websites app apps homework internet youtube
ai wifi bluetooth recess y'all ain't""".split()

# espeak IPA -> Kokoro (misaki) symbols; longest first
_IPA = [("eɪ", "A"), ("aɪ", "I"), ("aʊ", "W"), ("ɔɪ", "Y"), ("oʊ", "O"), ("əʊ", "O"),
        ("tʃ", "ʧ"), ("dʒ", "ʤ"), ("ɜːɹ", "ɜɹ"), ("ɜː", "ɜɹ"), ("ɚ", "əɹ"), ("ɝ", "ɜɹ"),
        ("n̩", "ᵊn"), ("l̩", "ᵊl"), ("m̩", "ᵊm"), ("ɐ", "ə"), ("r", "ɹ"), ("g", "ɡ"),
        ("ː", ""), ("ˑ", ""), ("̃", ""), ("-", "")]


def ipa_to_kokoro(ipa):
    ipa = unicodedata.normalize("NFC", ipa)
    for a, b in _IPA:
        ipa = ipa.replace(a, b)
    return ipa


def _read_words(path):
    words = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            w, _, ph = line.rstrip("\n").partition(" ")
            if w and ph:
                words.setdefault(w.lower(), ph)
    return words


def ensure_lexicon(model_dir, log=print):
    """Path of the full word list for the model, building it the first time."""
    model_dir = model_dir.rstrip("/")
    base, plus = f"{model_dir}/lexicon-us-en.txt", f"{model_dir}/{PLUS}"
    if os.path.exists(plus) and os.path.getmtime(plus) >= os.path.getmtime(base):
        return plus
    from piper import espeakbridge
    from piper.phonemize_espeak import ESPEAK_DATA_DIR

    known = _read_words(base)
    with open(f"{model_dir}/tokens.txt", encoding="utf-8") as f:
        tokens = {line.rsplit(" ", 1)[0] for line in f if line.strip()}
    want = set(EXTRA_WORDS)
    for path in WORD_LISTS:
        if os.path.exists(path):
            with open(path, encoding="utf-8", errors="ignore") as f:
                want.update(w.strip().lower() for w in f)
    want = {w for w in want if w and w not in known and re.fullmatch(r"[a-z]+(?:'[a-z]+)*", w)}
    log(f"[tts] adding {len(want)} missing words to Kokoro's word list (once)...")
    espeakbridge.initialize(str(ESPEAK_DATA_DIR))
    espeakbridge.set_voice("en-us")
    added = 0
    tmp = plus + ".tmp"
    with open(tmp, "w", encoding="utf-8") as out:
        with open(base, encoding="utf-8") as f:
            out.write(f.read().rstrip("\n") + "\n")
        for w in sorted(want):
            try:
                ph = "".join(p for p, _, _ in espeakbridge.get_phonemes(w))
            except Exception:
                continue
            ph = ipa_to_kokoro(re.sub(r"\([^)]+\)", "", ph)).replace(" ", "")
            if ph and all(c in tokens for c in ph):
                out.write(f"{w} {' '.join(ph)}\n")
                added += 1
    os.replace(tmp, plus)
    log(f"[tts] Kokoro word list ready: {len(known) + added} words")
    return plus


# ---- numbers -> words (Kokoro can't read digits) ---------------------------------------------
_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def _int_words(n):
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + _int_words(n % 100))
    for size, name in ((10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")):
        if n >= size:
            return _int_words(n // size) + " " + name + ("" if n % size == 0 else " " + _int_words(n % size))
    return str(n)


def _num(m):
    raw = m.group(0)
    s = raw.replace(",", "")
    if "." in s:
        a, b = s.split(".", 1)
        return _int_words(int(a or 0)) + " point " + " ".join(_ONES[int(d)] for d in b)
    n = int(s)
    if 1100 <= n <= 2099 and len(raw) == 4 and n % 100 and n // 100 != 20:   # years: 1999 -> nineteen ninety nine
        return _int_words(n // 100) + " " + (("oh " + _ONES[n % 100]) if n % 100 < 10 else _int_words(n % 100))
    return _int_words(n)


def spell_numbers(text):
    text = re.sub(r"(\d)%", r"\1 percent", text)
    text = re.sub(r"(?<=\d)\s*°", " degrees", text)
    return re.sub(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?", _num, text)
