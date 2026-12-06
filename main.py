"""
rapforge / main.py  —  CLI
==========================
Beat analiz + Türkçe söz uydurma sistemi.

Komutlar:
  rapforge analyze <youtube_url>
      → beat_map.json üretir, özeti yazdırır (BPM, bar sayısı, bölümler,
        bar başına önerilen hece aralığı).

  rapforge fit "<söz satırı>" --section nakarat
      → satırı heceleyip bar grid'ine oturup oturmadığını gösterir
        (✅ / ⚠️ x fazla / ❌ taşıyor) ve ASCII grid çizer.

  rapforge write --section nakarat --theme "..." --keywords "a,b,c"
      → beat_map slot yapısına göre Claude API ile söz üretir, her satırı
        fit_line ile doğrular, oturmayanı yeniden yazdırır (max 3 iterasyon),
        sonucu vurgu işaretleriyle verir.

Çalıştırma:
  python main.py analyze <url>
  python main.py fit "..." --section nakarat
  python main.py write --section nakarat --theme "..." --keywords "..."
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Optional

import analyze as A
import syllable as S


DEFAULT_BEATMAP = "beat_map.json"
DEFAULT_MODEL = "claude-sonnet-5"      # anthropic varsayılanı
DEFAULT_OPENAI_MODEL = "gpt-4o"        # --provider openai için varsayılan

# Hazır sağlayıcı preset'leri (hepsi OpenAI-uyumlu endpoint). base_url + varsayılan
# model + anahtarın hangi env değişkenlerinden okunacağı. Ollama key istemez.
PROVIDER_PRESETS = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-2.0-flash",
        "key_env": ["GEMINI_API_KEY", "OPENAI_API_KEY"],
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        # OpenRouter ücretsiz model listesi zaman zaman değişir; müsait değilse
        # --model ile güncel bir ':free' model geç (bkz. openrouter.ai/models?max_price=0).
        "model": "google/gemma-4-31b-it:free",
        # Birincil model rate-limit/uygun değilse otomatik denenecek ücretsiz alternatifler.
        "fallbacks": [
            "nvidia/nemotron-3-super-120b-a12b:free",
            "openai/gpt-oss-20b:free",
            "google/gemma-4-26b-a4b-it:free",
        ],
        "key_env": ["OPENROUTER_API_KEY", "OPENAI_API_KEY"],
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "model": "llama3.1",
        "key_env": [],
    },
}


# --------------------------------------------------------------------------- #
# yardımcılar
# --------------------------------------------------------------------------- #
def _load_beatmap(path: str = DEFAULT_BEATMAP) -> Optional[dict]:
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _find_section(bm: dict, section: str) -> Optional[dict]:
    """İsimle (verse / nakarat / verse1 ...) bölüm bulur; sayı yoksa ilk eşleşen tip."""
    if not bm:
        return None
    section = section.lower()
    # tam eşleşme
    for s in bm["sections"]:
        if s["name"].lower() == section:
            return s
    # tip eşleşmesi (verse -> verse1)
    for s in bm["sections"]:
        if s["name"].lower().rstrip("0123456789") == section.rstrip("0123456789"):
            return s
    return None


def _section_bar(bm: Optional[dict], section: Optional[str], bar_index: Optional[int] = None) -> dict:
    """Bir bölüm için temsili bar grid'ini döndürür (yoksa default 4/4 bar)."""
    if bm is None:
        return S._default_bar()
    grid = bm.get("bar_grid", [])
    if bar_index is not None and 0 <= bar_index < len(grid):
        return grid[bar_index]
    if section:
        sec = _find_section(bm, section)
        if sec:
            # bölümün ortasındaki bar'ı temsili al (intro vuruşlarından kaçın)
            idx = sec["start_bar"] + sec["bar_count"] // 2
            if 0 <= idx < len(grid):
                return grid[idx]
    return grid[0] if grid else S._default_bar()


def _suggested_syllables(bm: Optional[dict], section: Optional[str]) -> tuple[int, int]:
    """Bölüm için hedef hece aralığı (SECTION_TARGETS + bar'daki vurgu yoğunluğu)."""
    lo, hi = S._target_for(section)
    if bm and section:
        sec = _find_section(bm, section)
        grid = bm.get("bar_grid", [])
        if sec and grid:
            bars = grid[sec["start_bar"]: sec["start_bar"] + sec["bar_count"]]
            if bars:
                avg_acc = sum(sum(b["slots"]) for b in bars) / len(bars)
                # vurgu yoğunluğuna göre üst sınırı hafif ayarla
                hi = int(min(S.HARD_CAP, max(hi, round(avg_acc))))
    return lo, hi


# --------------------------------------------------------------------------- #
# komut: analyze
# --------------------------------------------------------------------------- #
def cmd_analyze(args) -> None:
    bm = A.analyze_track(args.url, out=args.out)
    A._print_summary(bm)


# --------------------------------------------------------------------------- #
# komut: fit
# --------------------------------------------------------------------------- #
def cmd_fit(args) -> None:
    bm = _load_beatmap(args.beatmap)
    bar = _section_bar(bm, args.section, args.bar)
    fit = S.fit_line(args.line, bar=bar, section=args.section)

    a = S.analyze_line(args.line)
    print(f"\nSatır   : {args.line}")
    print(f"Heceler : {' '.join(a['syllables'])}  ({a['count']} hece)")
    print(f"Desen   : {a['pattern']}   (U=uzun/kapalı, -=kısa/açık)")
    if bm is None:
        print("Not     : beat_map.json yok → tipik 4/4 kick/snare bar kullanıldı.")
    print(f"\n{fit.symbol} {fit.message}")
    print(f"Grid    : {S.render_fit(fit)}")
    print("          (BÜYÜK harf = vurgulu slota (kick/snare) denk gelen hece)\n")


# --------------------------------------------------------------------------- #
# komut: write  (Claude API)
# --------------------------------------------------------------------------- #
def _build_prompt(section, theme, keywords, n_lines, lo, hi, bar) -> str:
    accents = [i for i, v in enumerate(bar["slots"]) if v]
    beats_per_bar = 4
    spb = len(bar["slots"]) // beats_per_bar
    accent_beats = sorted({a // spb + 1 for a in accents})
    return f"""Sen Türkçe rap sözü yazan bir söz yazarısın. Aşağıdaki beat yapısına birebir oturan sözler yazacaksın.

BÖLÜM: {section}
TEMA: {theme}
GEÇMESİ İSTENEN KELİMELER: {keywords}

BEAT KURALLARI:
- Her satır TAM olarak bir bar (4/4). Bar başına {lo}-{hi} hece hedefle; {hi} heceyi ASLA geçme.
- Vurgulu vuruşlar bu barın {', '.join(map(str, accent_beats))}. vuruşlarında (kick/snare). Kafiyeli/vurgulu heceleri bu vuruşlara denk getir.
- {n_lines} satır yaz. Satırlar kendi aralarında kafiyeli olsun (aabb ya da abab).
- Doğal, akıcı Türkçe; zorlama kafiye ve anlamsız dolgu yok.
- İstenen kelimeleri doğal biçimde serpiştir.

ÇIKTI BİÇİMİ: Sadece söz satırlarını ver, her satır ayrı bir satırda, numara/başlık/açıklama YOK."""


def _rewrite_prompt(bad_lines, lo, hi) -> str:
    items = "\n".join(f'- "{ln}" ({cnt} hece, {reason})' for ln, cnt, reason in bad_lines)
    return f"""Aşağıdaki rap satırları hece sayısına oturmuyor. Her birini {lo}-{hi} hece olacak şekilde,
anlamı ve kafiyeyi koruyarak yeniden yaz. {hi} heceyi geçme.

{items}

ÇIKTI: Sadece düzeltilmiş satırları ver, aynı sırada, her biri ayrı satırda, açıklama YOK."""


def _infer_provider(model: str) -> str:
    """Model adından sağlayıcı çıkar: gpt-*/o1/o3/o4 → openai, diğerleri → anthropic."""
    m = model.lower()
    if m.startswith(("gpt", "o1", "o3", "o4", "chatgpt")):
        return "openai"
    return "anthropic"


def _parse_lines(text: str) -> list[str]:
    return [ln.strip(" -•\t") for ln in text.splitlines() if ln.strip()]


class LLMError(Exception):
    """Sağlayıcı/anahtar/kurulum hatalarını CLI ve web'de ortak taşımak için."""


def _is_transient(err_str: str) -> bool:
    s = err_str.lower()
    return any(k in s for k in ("429", "rate", "temporar", "503", "overloaded", "timeout", "unavailable"))


def _make_caller(provider: str, model: str, base_url: Optional[str] = None,
                 api_key: Optional[str] = None, fallbacks: Optional[list] = None):
    """Seçilen sağlayıcı için 'prompt -> list[str]' döndüren bir çağırıcı üretir.

    provider == "openai" iken base_url verilirse OpenAI-uyumlu herhangi bir
    endpoint (OpenRouter, Google Gemini OpenAI-compat, yerel Ollama vb.) kullanılır.
    429/geçici hatada kısa bekleyip tekrar dener; olmuyorsa fallbacks listesindeki
    modellere sırayla düşer. Hata durumunda LLMError fırlatır.
    """
    if provider == "openai":
        is_local = bool(base_url) and ("localhost" in base_url or "127.0.0.1" in base_url)
        api_key = api_key or os.environ.get("OPENAI_API_KEY") or ("ollama" if is_local else None)
        if not api_key:
            raise LLMError("API anahtarı tanımlı değil (GEMINI_API_KEY / OPENROUTER_API_KEY / OPENAI_API_KEY).")
        try:
            from openai import OpenAI
        except ImportError:
            raise LLMError("openai paketi kurulu değil (pip install openai).")
        client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
        models = [model] + [m for m in (fallbacks or []) if m != model]

        def call(prompt: str) -> list[str]:
            last_err = None
            for mi, mdl in enumerate(models):
                for attempt in range(3):
                    try:
                        # max_tokens paramı model ailelerine göre değiştiğinden set etmiyoruz.
                        resp = client.chat.completions.create(
                            model=mdl, messages=[{"role": "user", "content": prompt}],
                        )
                        return _parse_lines(resp.choices[0].message.content or "")
                    except Exception as e:
                        last_err = e
                        # geçici hata + aynı modelde deneme hakkı varsa: kısa bekle, tekrar
                        if _is_transient(str(e)) and attempt < 2:
                            time.sleep(3 * (attempt + 1))
                            continue
                        break  # kalıcı hata veya deneme bitti → sıradaki modele düş
            raise last_err
        return call

    # anthropic
    api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise LLMError("ANTHROPIC_API_KEY tanımlı değil.")
    try:
        import anthropic
    except ImportError:
        raise LLMError("anthropic paketi kurulu değil (pip install anthropic).")
    client = anthropic.Anthropic(api_key=api_key)

    def call(prompt: str) -> list[str]:
        msg = client.messages.create(
            model=model,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(b.text for b in msg.content if getattr(b, "type", None) == "text")
        return _parse_lines(text)
    return call


def resolve_caller(provider_arg=None, model_arg=DEFAULT_MODEL, base_url_arg=None):
    """--provider/--model/--base-url (veya web parametrelerini) çözüp
    (call_fn, label, model) döndürür. Preset'leri ve env anahtarlarını halleder."""
    base_url = base_url_arg or os.environ.get("OPENAI_BASE_URL")
    api_key = None
    model = model_arg
    user_set_model = model != DEFAULT_MODEL
    label = provider_arg or ""
    fallbacks = None

    if provider_arg in PROVIDER_PRESETS:
        preset = PROVIDER_PRESETS[provider_arg]
        base_url = base_url or preset["base_url"]
        if not user_set_model:
            model = preset["model"]
        fallbacks = preset.get("fallbacks")
        for env in preset["key_env"]:
            if os.environ.get(env):
                api_key = os.environ[env]
                break
        provider = "openai"
    else:
        provider = provider_arg or ("openai" if base_url else _infer_provider(model))
        if provider == "openai" and not user_set_model:
            model = DEFAULT_OPENAI_MODEL
        label = provider

    call_fn = _make_caller(provider, model, base_url=base_url, api_key=api_key, fallbacks=fallbacks)
    return call_fn, (label or provider), model


def generate_lyrics(bm, section, theme, keywords, n_lines, call_fn, max_iter=3, on_progress=None):
    """Söz üretim çekirdeği (CLI + web ortak).

    beat_map (bm), bölüm, tema, kelimeler ve bir call_fn (prompt->list[str]) alır;
    üretir → her satırı fit_line ile doğrular → oturmayanı max_iter kez yeniden
    yazdırır. FitResult listesi döndürür. on_progress(msg) opsiyonel geri bildirim.
    """
    bar = _section_bar(bm, section, None)
    lo, hi = _suggested_syllables(bm, section)

    lines = call_fn(_build_prompt(section, theme, keywords, n_lines, lo, hi, bar))
    lines = lines[:n_lines] if len(lines) >= n_lines else lines

    for iteration in range(max_iter):
        fits = [S.fit_line(ln, bar=bar, section=section) for ln in lines]
        bad_idx = [i for i, f in enumerate(fits) if f.status in ("over", "overflow", "under")]
        if not bad_idx:
            break
        if on_progress:
            on_progress(f"iter {iteration + 1}: {len(bad_idx)} satır oturmuyor, yeniden yazılıyor…")
        bad = [(fits[i].line, fits[i].count, fits[i].status) for i in bad_idx]
        fixed = call_fn(_rewrite_prompt(bad, lo, hi))
        for k, idx in enumerate(bad_idx):
            if k < len(fixed):
                lines[idx] = fixed[k]

    return [S.fit_line(ln, bar=bar, section=section) for ln in lines]


def _suggest_prompt(block_lines, target_idx, lo, hi, theme, keywords):
    numbered = "\n".join(
        (">> " if i == target_idx else "   ") + f"{i+1}. {ln}"
        for i, ln in enumerate(block_lines)
    )
    tk = f"Tema/kelimeler: {theme} {keywords}".strip()
    return f"""Sen Türkçe rap söz yazarısın. Aşağıda bir söz bloğu var. Sadece '>>' ile işaretli
satırı yeniden yaz. Kurallar:
- Diğer satırlarla KAFİYELİ olsun (özellikle son ses/hece uyumu).
- {lo}-{hi} hece olsun; {hi} heceyi geçme.
- Anlamı ve akışı koru, zorlama yapma. {tk}
- 5 farklı alternatif ver.

Blok:
{numbered}

ÇIKTI: sadece 5 alternatif satır, her biri ayrı satırda, numara/açıklama YOK."""


def suggest_alternatives(bm, section, block_lines, target_idx, keywords, theme, call_fn, n=5):
    """Bir bloktaki tek bir satır için, kafiyeyi koruyan + hece hedefine oturan
    alternatifler üretir. Her alternatifi fit_line ile ölçüp FitResult döndürür."""
    bar = _section_bar(bm, section, None)
    lo, hi = _suggested_syllables(bm, section)
    raw = call_fn(_suggest_prompt(block_lines, target_idx, lo, hi, theme, keywords))
    alts = raw[:n] if raw else []
    fits = [S.fit_line(a, bar=bar, section=section) for a in alts]
    # oturanları öne al
    fits.sort(key=lambda f: {"fit": 0, "under": 1, "over": 2, "overflow": 3}.get(f.status, 4))
    return fits


def cmd_write(args) -> None:
    bm = _load_beatmap(args.beatmap)
    sec = _find_section(bm, args.section) if bm else None
    n_lines = args.lines or (min(sec["bar_count"], 8) if sec else 4)
    lo, hi = _suggested_syllables(bm, args.section)

    if bm is None:
        print("Not: beat_map.json yok → tipik 4/4 bar ve varsayılan hece hedefi kullanılıyor.\n")

    try:
        call_fn, label, model = resolve_caller(args.provider, args.model, args.base_url)
    except LLMError as e:
        print(f"HATA: {e}")
        sys.exit(1)

    print(f"Bölüm: {args.section} | hedef {lo}-{hi} hece/bar | {n_lines} satır | {label}:{model}\n")

    try:
        fits = generate_lyrics(bm, args.section, args.theme, args.keywords, n_lines, call_fn,
                               on_progress=lambda m: print(f"[{m}]"))
    except LLMError as e:
        print(f"HATA: {e}")
        sys.exit(1)
    except Exception as e:
        _print_api_error(label, model, e)
        sys.exit(1)

    print("\n" + "=" * 60)
    print(f"  {args.section.upper()} — \"{args.theme}\"")
    print("=" * 60)
    for fit in fits:
        print(f"\n{fit.symbol} {fit.line}")
        print(f"   {S.render_fit(fit)}  ({fit.count} hece)")
    print("\n" + "=" * 60)
    print("(BÜYÜK harf = kick/snare vurgusuna denk gelen hece)\n")


def _print_api_error(label, model, e) -> None:
    msg = str(e).lower()
    print(f"\nHATA: {label} ({model}) API çağrısı başarısız — {type(e).__name__}")
    print(f"  {e}")
    billing_links = {
        "openai": "platform.openai.com/account/billing",
        "anthropic": "console.anthropic.com → Billing",
        "gemini": "aistudio.google.com (free tier bazı ülkelerde limit=0; alternatif: OpenRouter)",
        "openrouter": "openrouter.ai/credits (ücretsiz modeller günlük limitli)",
    }
    if any(k in msg for k in ("quota", "insufficient", "credit", "billing", "429", "exhausted")):
        print(f"\n  → Kota/bakiye yetersiz. İlgili sayfa: {billing_links.get(label, 'sağlayıcının billing sayfası')}")
    elif any(k in msg for k in ("auth", "api key", "401", "invalid")):
        print("\n  → API anahtarı geçersiz görünüyor.")
    elif "connection" in msg:
        print("\n  → Bağlantı kurulamadı (yerel sunucu kapalı olabilir).")


# --------------------------------------------------------------------------- #
# argparse
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rapforge", description="Beat analiz + Türkçe söz uydurma")
    sub = p.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("analyze", help="YouTube linkinden beat_map.json üret")
    pa.add_argument("url", help="YouTube linki veya yerel ses dosyası")
    pa.add_argument("--out", default=DEFAULT_BEATMAP, help="çıktı json (default beat_map.json)")
    pa.set_defaults(func=cmd_analyze)

    pf = sub.add_parser("fit", help="bir söz satırını bar grid'ine oturt")
    pf.add_argument("line", help="söz satırı")
    pf.add_argument("--section", default=None, help="bölüm adı (nakarat/verse/...)")
    pf.add_argument("--bar", type=int, default=None, help="belirli bar index'i")
    pf.add_argument("--beatmap", default=DEFAULT_BEATMAP)
    pf.set_defaults(func=cmd_fit)

    pw = sub.add_parser("write", help="Claude API ile bölüme sözü üret + doğrula")
    pw.add_argument("--section", required=True, help="bölüm adı (nakarat/verse/...)")
    pw.add_argument("--theme", required=True, help="tema")
    pw.add_argument("--keywords", default="", help="virgülle ayrılmış anahtar kelimeler")
    pw.add_argument("--lines", type=int, default=None, help="satır sayısı (default: bölüm bar sayısı)")
    pw.add_argument("--beatmap", default=DEFAULT_BEATMAP)
    pw.add_argument("--model", default=DEFAULT_MODEL, help="model (claude-* veya gpt-*)")
    pw.add_argument("--provider",
                    choices=["anthropic", "openai", "gemini", "openrouter", "ollama"],
                    default=None,
                    help="sağlayıcı (gemini/openrouter/ollama hazır preset; "
                         "verilmezse model adından çıkarılır)")
    pw.add_argument("--base-url", default=None,
                    help="OpenAI-uyumlu endpoint (OpenRouter/Gemini/Ollama). "
                         "OPENAI_BASE_URL env ile de verilebilir.")
    pw.set_defaults(func=cmd_write)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
