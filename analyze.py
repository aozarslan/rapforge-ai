"""
rapforge / analyze.py
=====================
YouTube linkinden sesi indirir, librosa ile analiz eder ve bir beat_map.json
üretir. Çıkarılanlar:

  - BPM (tempo) ve beat grid (her vuruşun zaman damgası)
  - Bar yapısı (4/4 varsayımı ile bar başlangıç zamanları)
  - Onset strength ile bar içi vurgu (kick/snare) pattern'i
  - RMS energy ile bölüm tespiti (intro / verse / nakarat / bridge / outro)

Kullanım:
    from analyze import analyze_track
    beat_map = analyze_track("https://youtu.be/LgS91RB_BDk", out="beat_map.json")

CLI olarak da çalışır:
    python analyze.py <youtube_url>
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np

# librosa ağır bir import; sadece gerektiğinde yükle diye modül seviyesinde
# tutuyoruz ama fonksiyon içinde de kullanılabilir.
import librosa


# --------------------------------------------------------------------------- #
# 1) Ses indirme
# --------------------------------------------------------------------------- #
def download_audio(url: str, out_dir: Optional[str] = None) -> str:
    """yt-dlp ile verilen YouTube linkinden sesi mp3 olarak indirir.

    Geriye indirilen mp3 dosyasının yolunu döndürür. Zaten indirilmişse
    (aynı video id) tekrar indirmez.
    """
    out_dir = out_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "downloads")
    os.makedirs(out_dir, exist_ok=True)

    # Önce video id'yi öğren ki cache kontrolü yapabilelim.
    try:
        vid = subprocess.check_output(
            ["yt-dlp", "--get-id", "--no-warnings", url],
            text=True,
        ).strip().splitlines()[0]
    except Exception:
        vid = "audio"

    target = os.path.join(out_dir, f"{vid}.mp3")
    if os.path.exists(target):
        print(f"[download] cache hit: {target}")
        return target

    print(f"[download] indiriliyor: {url}")
    # -x: audio çıkar, mp3'e çevir. Çıktı adını video id ile sabitle.
    try:
        subprocess.run(
            [
                "yt-dlp",
                "-x",
                "--audio-format", "mp3",
                "--audio-quality", "0",
                "--no-warnings",
                "--socket-timeout", "30",
                "-o", os.path.join(out_dir, "%(id)s.%(ext)s"),
                url,
            ],
            check=True,
            timeout=300,  # 5 dk üstü takılma sayılır
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError("İndirme 5 dakikayı aştı — bağlantı yavaş veya video çok uzun. Tek şarkı linki dene.")
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"yt-dlp indirme hatası (kod {e.returncode}). Link geçerli/erişilebilir mi?")
    if not os.path.exists(target):
        # yt-dlp bazen farklı isim verebilir; dizinde en yeni mp3'ü bul.
        mp3s = [os.path.join(out_dir, f) for f in os.listdir(out_dir) if f.endswith(".mp3")]
        if not mp3s:
            raise RuntimeError("İndirme başarısız: mp3 bulunamadı.")
        target = max(mp3s, key=os.path.getmtime)
    print(f"[download] tamam: {target}")
    return target


# --------------------------------------------------------------------------- #
# Veri modeli
# --------------------------------------------------------------------------- #
@dataclass
class Section:
    name: str
    start_bar: int
    bar_count: int
    energy: float  # o bölümün ortalama normalize enerjisi (0-1)


@dataclass
class BarSlots:
    bar: int              # bar index (0-based)
    start: float          # bar başlangıç zamanı (sn)
    slots: list           # 16 elemanlı 0/1 listesi: hangi 16'lık slotlar vurgulu
    kick: list            # kick'e denk gelen slot indexleri
    snare: list           # snare'e denk gelen slot indexleri


# --------------------------------------------------------------------------- #
# 2) Analiz
# --------------------------------------------------------------------------- #
def _estimate_bar_starts(beat_times: np.ndarray, beats_per_bar: int = 4) -> np.ndarray:
    """Beat zaman damgalarından bar başlangıçlarını üretir (4/4 varsayımı)."""
    if len(beat_times) == 0:
        return np.array([])
    # Her `beats_per_bar` vuruşta bir yeni bar başlar.
    return beat_times[::beats_per_bar]


def _bar_grid(
    y: np.ndarray,
    sr: int,
    bar_starts: np.ndarray,
    bar_dur: float,
    slots_per_bar: int = 16,
) -> list:
    """Her bar için 16'lık slot yapısını ve vurgulu (kick/snare) slotları çıkarır.

    Yöntem:
      - Tüm parça için onset strength envelope'u hesaplanır.
      - Kick/snare ayrımı için düşük ve yüksek frekans bantlarında ayrı ayrı
        onset envelope üretilir (kick = bas, snare = tiz/orta).
      - Her barın süresi 16 eşit slota bölünür; her slot penceresindeki en
        yüksek onset gücü, o slotun vurgulu olup olmadığını belirler.
    """
    hop = 512
    # Genel onset envelope
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    times = librosa.times_like(onset_env, sr=sr, hop_length=hop)

    # Frekans-bantlı onset: kick (bas) vs snare (orta/tiz)
    S = np.abs(librosa.stft(y, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr)
    low_band = freqs < 150          # kick bölgesi
    high_band = (freqs >= 1500)     # snare/hi-hat tiz bölgesi
    onset_low = librosa.onset.onset_strength(S=librosa.amplitude_to_db(S[low_band], ref=np.max), sr=sr, hop_length=hop)
    onset_high = librosa.onset.onset_strength(S=librosa.amplitude_to_db(S[high_band], ref=np.max), sr=sr, hop_length=hop)

    def slot_value(env, t0, t1):
        mask = (times >= t0) & (times < t1)
        if not np.any(mask):
            # en yakın frame'e düş
            idx = int(np.argmin(np.abs(times - (t0 + t1) / 2)))
            return env[idx]
        return float(np.max(env[mask]))

    # Global taban: parçanın genel onset gürültü zemini (bunun altı asla vurgu değil).
    global_floor = float(np.median(onset_env) + 0.5 * np.std(onset_env))

    grid = []
    for bi, b0 in enumerate(bar_starts):
        slot_dur = bar_dur / slots_per_bar
        # Önce barın 16 slotunun onset değerlerini topla.
        gen = np.array([slot_value(onset_env, b0 + s * slot_dur, b0 + (s + 1) * slot_dur) for s in range(slots_per_bar)])
        low = np.array([slot_value(onset_low, b0 + s * slot_dur, b0 + (s + 1) * slot_dur) for s in range(slots_per_bar)])
        high = np.array([slot_value(onset_high, b0 + s * slot_dur, b0 + (s + 1) * slot_dur) for s in range(slots_per_bar)])

        # Bar-içi eşik: en güçlü ~%40'lık slotları al ama global tabanın da üstünde olsun.
        # Böylece bar başına tipik 5-8 anlamlı vurgu kalır (okunur bir grid).
        bar_thresh = max(global_floor, float(np.percentile(gen, 60)))

        slots, kick, snare = [0] * slots_per_bar, [], []
        for s in range(slots_per_bar):
            if gen[s] >= bar_thresh and gen[s] > 0:
                slots[s] = 1
                # kick vs snare: karşılıklı dışlayıcı — hangi bant baskınsa o.
                if low[s] >= high[s]:
                    kick.append(s)
                else:
                    snare.append(s)
        grid.append(BarSlots(bar=bi, start=round(float(b0), 3), slots=slots, kick=kick, snare=snare))
    return grid


def _detect_sections(
    y: np.ndarray,
    sr: int,
    bar_starts: np.ndarray,
    bar_dur: float,
) -> list:
    """RMS energy değişimlerinden bölüm (intro/verse/nakarat/bridge/outro) tespiti.

    Yaklaşım:
      - Her bar için ortalama RMS enerjisi hesaplanır ve 0-1 normalize edilir.
      - Enerji seviyesi düşük/orta/yüksek olarak sınıflandırılır (terciles).
      - Ardışık aynı seviyedeki barlar segment olarak birleştirilir.
      - Segmentler konum + enerjiye göre isimlendirilir:
          düşük & baştaysa -> intro, düşük & sondaysa -> outro,
          yüksek -> nakarat (drop), orta -> verse,
          yüksekler arasında kalan farklı (genelde düşük) segment -> bridge.
    """
    hop = 512
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    rms_times = librosa.times_like(rms, sr=sr, hop_length=hop)

    n_bars = len(bar_starts)
    bar_energy = np.zeros(n_bars)
    for bi, b0 in enumerate(bar_starts):
        t1 = b0 + bar_dur
        mask = (rms_times >= b0) & (rms_times < t1)
        bar_energy[bi] = float(np.mean(rms[mask])) if np.any(mask) else 0.0

    # normalize
    e = bar_energy.copy()
    if e.max() > e.min():
        e = (e - e.min()) / (e.max() - e.min())
    # yumuşat (bölümler bar ölçeğinde; ~4 barlık pencereyle yumuşat)
    if n_bars >= 5:
        win = 5
        kernel = np.ones(win) / win
        e = np.convolve(e, kernel, mode="same")

    # seviyeler: terciles
    lo_t, hi_t = np.percentile(e, [40, 70])

    def level(v):
        if v <= lo_t:
            return "low"
        if v >= hi_t:
            return "high"
        return "mid"

    levels = [level(v) for v in e]

    # ardışık aynı seviyeleri birleştir; çok kısa segmentleri (<2 bar) komşuya kat
    segments = []  # (level, start_bar, count, mean_energy)
    i = 0
    while i < n_bars:
        j = i
        while j < n_bars and levels[j] == levels[i]:
            j += 1
        segments.append([levels[i], i, j - i, float(np.mean(e[i:j]))])
        i = j

    # Kısa segmentleri (<4 bar) komşuya kat — şarkı bölümleri bar ölçeğinde uzundur.
    # Birden çok tur: her turda en kısa <4 barlık segmenti enerjice en yakın komşuya birleştir.
    MIN_BARS = 4
    def _merge_pass(segs):
        if len(segs) <= 1:
            return segs, False
        # en kısa kısa-segmenti bul
        short = [k for k, s in enumerate(segs) if s[2] < MIN_BARS]
        if not short:
            return segs, False
        k = min(short, key=lambda k: segs[k][2])
        # enerjisi en yakın komşuya birleştir
        left = segs[k - 1] if k > 0 else None
        right = segs[k + 1] if k < len(segs) - 1 else None
        if left and (not right or abs(left[3] - segs[k][3]) <= abs(right[3] - segs[k][3])):
            tgt = k - 1
        else:
            tgt = k + 1
        a, b = (tgt, k) if tgt < k else (k, tgt)
        total = segs[a][2] + segs[b][2]
        # birleşmiş segmentin seviyesi: daha uzun olanınki
        lvl = segs[a][0] if segs[a][2] >= segs[b][2] else segs[b][0]
        en = (segs[a][3] * segs[a][2] + segs[b][3] * segs[b][2]) / total
        new = segs[:a] + [[lvl, segs[a][1], total, en]] + segs[b + 1:]
        return new, True

    changed = True
    while changed:
        segments, changed = _merge_pass(segments)

    # isimlendirme
    high_segs = [s for s in segments if s[0] == "high"]
    sections = []
    verse_no = 0
    nakarat_no = 0
    for idx, (lvl, sb, cnt, en) in enumerate(segments):
        is_first = idx == 0
        is_last = idx == len(segments) - 1
        if lvl == "high":
            nakarat_no += 1
            name = f"nakarat{nakarat_no}"
        elif lvl == "low" and is_first:
            name = "intro"
        elif lvl == "low" and is_last:
            name = "outro"
        elif lvl == "low" and 0 < idx < len(segments) - 1 and len(high_segs) >= 2:
            # yüksekler arasında kalan düşük => bridge
            name = "bridge"
        else:
            verse_no += 1
            name = f"verse{verse_no}"
        sections.append(Section(name=name, start_bar=int(sb), bar_count=int(cnt), energy=round(float(en), 3)))
    return sections


def analyze_track(url_or_path: str, out: str = "beat_map.json", beats_per_bar: int = 4) -> dict:
    """Bir YouTube linkini (veya yerel ses dosyasını) analiz edip beat_map üretir."""
    if os.path.exists(url_or_path):
        audio_path = url_or_path
    else:
        audio_path = download_audio(url_or_path)

    print(f"[analyze] yükleniyor: {audio_path}")
    y, sr = librosa.load(audio_path, sr=None, mono=True)
    dur = librosa.get_duration(y=y, sr=sr)
    print(f"[analyze] süre: {dur:.1f}s, sr: {sr}")

    # BPM + beat grid. trim=False: baştaki/sondaki zayıf-onset vuruşları kırpma,
    # tüm şarkıyı haritala (intro dahil) — böylece zaman damgaları şarkının tamamını kapsar.
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, units="frames", trim=False)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)
    bpm = float(np.atleast_1d(tempo)[0])

    # Baş taraf: ilk beat 0'dan büyükse, aynı tempoda geriye doğru beat ekle
    # (intro'da davul zayıf olsa da grid 0'dan başlasın ki saniye damgaları doğru olsun).
    if len(beat_times) >= 2:
        beat_period = float(np.median(np.diff(beat_times)))
        while beat_times[0] - beat_period > 0.05:
            beat_times = np.insert(beat_times, 0, beat_times[0] - beat_period)
    print(f"[analyze] BPM: {bpm:.1f}, beat sayısı: {len(beat_times)}, ilk beat: {beat_times[0]:.2f}s")

    # Bar yapısı
    bar_starts = _estimate_bar_starts(beat_times, beats_per_bar)
    # Bar süresi: BPM'den türet (beats_per_bar vuruş)
    bar_dur = (60.0 / bpm) * beats_per_bar if bpm > 0 else (dur / max(len(bar_starts), 1))
    print(f"[analyze] bar sayısı: {len(bar_starts)}, bar süresi: {bar_dur:.2f}s")

    # Bölümler
    sections = _detect_sections(y, sr, bar_starts, bar_dur)
    # Bar grid (vurgular)
    grid = _bar_grid(y, sr, bar_starts, bar_dur)

    beat_map = {
        "source": url_or_path,
        "audio_path": audio_path,
        "duration": round(dur, 2),
        "sample_rate": int(sr),
        "bpm": round(bpm, 2),
        "beats_per_bar": beats_per_bar,
        "bar_duration": round(bar_dur, 3),
        "bar_count": len(bar_starts),
        "beat_times": [round(float(t), 3) for t in beat_times],
        "bar_starts": [round(float(t), 3) for t in bar_starts],
        "sections": [asdict(s) for s in sections],
        "bar_grid": [asdict(b) for b in grid],
    }

    with open(out, "w", encoding="utf-8") as f:
        json.dump(beat_map, f, ensure_ascii=False, indent=2)
    print(f"[analyze] kaydedildi: {out}")
    return beat_map


def _print_summary(bm: dict) -> None:
    """analyze özetini yazdırır: BPM, bar sayısı, bölümler, hece aralığı önerisi."""
    print("\n" + "=" * 48)
    print(f"  BPM            : {bm['bpm']}")
    print(f"  Süre           : {bm['duration']}s")
    print(f"  Bar sayısı     : {bm['bar_count']}  ({bm['beats_per_bar']}/4)")
    print(f"  Bar süresi     : {bm['bar_duration']}s")
    print("-" * 48)
    print("  Bölümler:")
    for s in bm["sections"]:
        print(f"    {s['name']:<10} bar {s['start_bar']:>3} → +{s['bar_count']:<3} (enerji {s['energy']})")
    print("-" * 48)
    # Bar başına önerilen hece aralığı: 16'lık slot mantığı
    # tipik rap: bar başına ~8-16 hece (yoğunluğa göre)
    # ortalama vurgu sayısından türetelim
    avg_acc = np.mean([sum(b["slots"]) for b in bm["bar_grid"]]) if bm["bar_grid"] else 0
    print(f"  Bar başına ortalama vurgu: {avg_acc:.1f}/16")
    print(f"  Önerilen hece aralığı    : {max(4, int(avg_acc)) }–16 hece/bar")
    print("=" * 48 + "\n")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Kullanım: python analyze.py <youtube_url veya ses_dosyası> [out.json]")
        sys.exit(1)
    out = sys.argv[2] if len(sys.argv) > 2 else "beat_map.json"
    bm = analyze_track(sys.argv[1], out=out)
    _print_summary(bm)
