"""
rapforge / syllable.py
======================
Türkçe hece motoru.

Türkçe heceleme kuralları düzenlidir:
  - Her hecede tam olarak bir ünlü vardır  → hece sayısı = ünlü sayısı.
  - Ünlüler arası ünsüz kümesinde SON ünsüz sonraki heceyi başlatır,
    kalanlar önceki heceyi kapatır (TDK kuralı):
        VCV   → V-CV     (a-ta)
        VCCV  → VC-CV    (ar-ka, kap-tan)
        VCCCV → VCC-CV   (sırt-lan, Türk-çe)
    İki ünlü yan yanaysa hece sınırı aralarındadır (sa-at).

Sağladıkları:
  - syllabify(word)        : bir kelimeyi hecelerine ayırır
  - count_syllables(text)  : satır/kelime hece sayısı (= ünlü sayısı)
  - is_long_syllable(syl)  : kapalı hece / uzun ünlü → uzun (True)
  - analyze_line(line)     : hece listesi, sayı, uzun/kısa deseni
  - fit_line(line, bar)    : satırı bar grid'ine oturtur, durum + yerleşim
  - render_fit(fits)       : ASCII grid çizer  |PA-ro-Dİ . me-le-ği-mi| ...
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

# Türkçe ünlüler (küçük + büyük; Türkçe I/İ dahil) ve uzun ünlü (şapkalı) işaretleri
_VOWELS = set("aeıioöuüAEIİOÖUÜâîûÂÎÛ")
_LONG_VOWELS = set("âîûÂÎÛ")


def is_vowel(ch: str) -> bool:
    return ch in _VOWELS


def tr_upper(s: str) -> str:
    """Türkçe-doğru büyük harf: i→İ, ı→I (diğerlerini Unicode upper halleder)."""
    return s.replace("i", "İ").replace("ı", "I").upper()


def _clean_word(word: str) -> str:
    """Heceleme için kelimeyi harflere indirger (apostrof, noktalama at)."""
    return re.sub(r"[^a-zA-ZçğıöşüÇĞİÖŞÜâîûÂÎÛ]", "", word)


# --------------------------------------------------------------------------- #
# Heceleme
# --------------------------------------------------------------------------- #
def syllabify(word: str) -> list[str]:
    """Bir kelimeyi Türkçe kurallarına göre hecelerine ayırır.

    Örnekler:
        syllabify("kaptan")  -> ["kap", "tan"]
        syllabify("saat")    -> ["sa", "at"]
        syllabify("arka")    -> ["ar", "ka"]
        syllabify("melek")   -> ["me", "lek"]
    """
    w = _clean_word(word)
    if not w:
        return [word] if word else []

    vowel_idx = [i for i, ch in enumerate(w) if ch in _VOWELS]
    if not vowel_idx:
        # ünlüsüz (nadir): tek parça
        return [w]

    # Hece sınırları: her ünlü çifti arasında kesme noktası bul.
    bounds = [0]
    for a, b in zip(vowel_idx, vowel_idx[1:]):
        consonants = b - a - 1
        if consonants == 0:
            cut = b            # iki ünlü yan yana: sınır ikinci ünlüden önce
        else:
            cut = b - 1        # son ünsüz sonraki heceyi başlatır
        bounds.append(cut)
    bounds.append(len(w))

    return [w[bounds[k]:bounds[k + 1]] for k in range(len(bounds) - 1)]


def count_syllables(text: str) -> int:
    """Bir kelime veya satırın hece sayısı = toplam ünlü sayısı."""
    return sum(1 for ch in text if ch in _VOWELS)


def is_long_syllable(syl: str) -> bool:
    """Hece uzun mu? Kapalı hece (ünsüzle biter) veya şapkalı ünlü içeriyorsa uzun."""
    core = _clean_word(syl)
    if not core:
        return False
    if any(ch in _LONG_VOWELS for ch in core):
        return True
    # son harf ünsüzse kapalı hece → uzun
    return core[-1] not in _VOWELS


# --------------------------------------------------------------------------- #
# Satır analizi
# --------------------------------------------------------------------------- #
@dataclass
class Syllable:
    text: str
    long: bool
    word_final: bool = False  # kelimenin son hecesi mi (vurgu ipucu)


def _line_syllables(line: str) -> list[Syllable]:
    """Bir satırı kelime kelime heceler, düz bir hece listesi döndürür."""
    out: list[Syllable] = []
    for word in line.split():
        sylls = syllabify(word)
        # gerçek hece olanları al (ünlü içerenler)
        real = [s for s in sylls if count_syllables(s) > 0]
        if not real:
            continue
        for i, s in enumerate(real):
            out.append(Syllable(text=s, long=is_long_syllable(s), word_final=(i == len(real) - 1)))
    return out


def analyze_line(line: str) -> dict:
    """Satır için hece listesi, hece sayısı ve uzun/kısa desenini döndürür."""
    sylls = _line_syllables(line)
    return {
        "line": line,
        "syllables": [s.text for s in sylls],
        "count": len(sylls),
        "pattern": "".join("U" if s.long else "-" for s in sylls),  # U=uzun, -=kısa
        "long_short": [("U" if s.long else "-") for s in sylls],
    }


# --------------------------------------------------------------------------- #
# Bar'a oturtma
# --------------------------------------------------------------------------- #
# Bölüm bazlı rahat hece aralığı (bir bar = 16'lık grid, hard cap 16)
SECTION_TARGETS = {
    "nakarat": (6, 12),
    "drop": (6, 12),
    "verse": (8, 14),
    "bridge": (6, 12),
    "intro": (4, 10),
    "outro": (4, 10),
    "default": (8, 14),
}
HARD_CAP = 16  # bir barda en fazla 16'lık slot


def _target_for(section: Optional[str]) -> tuple[int, int]:
    if not section:
        return SECTION_TARGETS["default"]
    key = re.sub(r"\d+$", "", section.lower())  # verse1 -> verse
    return SECTION_TARGETS.get(key, SECTION_TARGETS["default"])


def _default_bar(slots_per_bar: int = 16) -> dict:
    """beat_map yoksa tipik 4/4 kick/snare pattern'i ile bir bar üretir."""
    slots = [0] * slots_per_bar
    kick, snare = [], []
    for i in (0, 8):            # kick: 1 ve 3. vuruş
        slots[i] = 1
        kick.append(i)
    for i in (4, 12):          # snare: 2 ve 4. vuruş
        slots[i] = 1
        snare.append(i)
    return {"slots": slots, "kick": kick, "snare": snare, "start": 0.0, "bar": 0}


def _place(n: int, slots_per_bar: int) -> list[int]:
    """n heceyi slots_per_bar slot üzerine olabildiğince eşit dağıt."""
    if n <= 0:
        return []
    pos = []
    last = -1
    for i in range(n):
        p = round(i * slots_per_bar / n)
        if p <= last:
            p = last + 1
        p = min(p, slots_per_bar - 1)
        pos.append(p)
        last = p
    return pos


@dataclass
class FitResult:
    line: str
    section: Optional[str]
    count: int
    target: tuple
    status: str            # "fit" | "over" | "overflow" | "under"
    symbol: str            # ✅ / ⚠️ / ❌
    message: str
    syllables: list        # [{"text","long","slot","stressed"}]
    slots_per_bar: int


def fit_line(line: str, bar: Optional[dict] = None, section: Optional[str] = None) -> FitResult:
    """Satırı bir barın 16'lık grid'ine oturtur.

    - Hece sayısını hesaplar, bölüm hedef aralığıyla karşılaştırır.
    - Heceleri slotlara eşit dağıtır; vurgulu (kick/snare) slotlara denk gelen
      heceleri 'stressed' işaretler (ASCII grid'de BÜYÜK harf).
    Döner: FitResult (durum sembolü + mesaj + yerleşim).
    """
    bar = bar or _default_bar()
    slots_per_bar = len(bar["slots"])
    accented = {i for i, v in enumerate(bar["slots"]) if v}

    sylls = _line_syllables(line)
    n = len(sylls)
    lo, hi = _target_for(section)

    positions = _place(min(n, slots_per_bar), slots_per_bar)
    placed = []
    for i, s in enumerate(sylls):
        slot = positions[i] if i < len(positions) else slots_per_bar - 1
        placed.append({
            "text": s.text,
            "long": s.long,
            "slot": slot,
            "stressed": slot in accented,
        })

    # durum belirleme
    if n > HARD_CAP:
        status, symbol = "overflow", "❌"
        message = f"{n} hece — bara sığmıyor (max {HARD_CAP}), taşıyor. {n - HARD_CAP} hece fazla."
    elif n > hi:
        status, symbol = "over", "⚠️"
        message = f"{n} hece — hedef {lo}-{hi}, {n - hi} hece fazla."
    elif n < lo:
        status, symbol = "under", "⚠️"
        message = f"{n} hece — hedef {lo}-{hi}, {lo - n} hece eksik (bar boş kalır)."
    else:
        status, symbol = "fit", "✅"
        message = f"{n} hece — hedef {lo}-{hi} aralığında, oturuyor."

    return FitResult(
        line=line, section=section, count=n, target=(lo, hi),
        status=status, symbol=symbol, message=message,
        syllables=placed, slots_per_bar=slots_per_bar,
    )


def render_bar(fit: FitResult, beats_per_bar: int = 4) -> str:
    """Tek bir fit sonucunu ASCII bar olarak çizer:  |PA-ro-Dİ . me-le-ği-mi|

    Vuruş bazlı gruplar (16 slot -> 4 vuruş). Vurgulu slota denk gelen hece
    BÜYÜK harf, boş vuruş '.' ile gösterilir.
    """
    slots_per_bar = fit.slots_per_bar
    slots_per_beat = slots_per_bar // beats_per_bar

    beats = [[] for _ in range(beats_per_bar)]
    for s in fit.syllables:
        beat = min(s["slot"] // slots_per_beat, beats_per_bar - 1)
        txt = tr_upper(s["text"]) if s["stressed"] else s["text"]
        beats[beat].append(txt)

    cells = []
    for group in beats:
        cells.append("-".join(group) if group else ".")
    return "|" + "  ".join(cells) + "|"


def render_fit(fits, beats_per_bar: int = 4) -> str:
    """Bir veya birden çok fit'i yan yana bar olarak çizer."""
    if isinstance(fits, FitResult):
        fits = [fits]
    bars = [render_bar(f, beats_per_bar).strip("|") for f in fits]
    return "|" + "|".join(bars) + "|"


# --------------------------------------------------------------------------- #
# hızlı test
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    tests = ["kaptan", "saat", "arka", "melek", "meleğimi", "görünce", "promil", "elektrik", "sırtlan"]
    print("Heceleme testi:")
    for t in tests:
        print(f"  {t:<12} -> {'-'.join(syllabify(t))}  ({count_syllables(t)} hece)")

    print("\nSatır analizi:")
    line = "parodi meleğimi görünce yüksek promil"
    a = analyze_line(line)
    print(f"  '{line}'")
    print(f"  hece: {a['count']}, desen: {a['pattern']}")
    print(f"  heceler: {' '.join(a['syllables'])}")

    print("\nfit_line (default bar, nakarat):")
    f = fit_line(line, section="nakarat")
    print(f"  {f.symbol} {f.message}")
    print(f"  {render_fit(f)}")
