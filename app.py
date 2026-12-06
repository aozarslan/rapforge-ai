"""
rapforge / app.py  —  Dashboard (Flask)
=======================================
Yerel web arayüzü:
  - Beat ekle (YouTube linki) → analiz → kütüphaneye kaydet
  - Beat sayfası: BPM, bölümler, bar grid görselleştirmesi
  - Bölüm seç + tema/kelime gir → söz üret → grid üstünde hece hizasıyla gör
  - Üretilen sözler beat'e kaydedilir (tekrar açınca durur)

Çalıştırma:
  export OPENROUTER_API_KEY=...      # (söz üretimi için)
  python app.py                      # http://127.0.0.1:5001
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from datetime import datetime

from flask import Flask, jsonify, request, send_from_directory

import analyze as A
import syllable as S
import main as M

BASE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(BASE, "library")
os.makedirs(LIB, exist_ok=True)

app = Flask(__name__, static_folder=None)

# Basit iş durumu takibi (analiz uzun sürdüğü için arka planda çalışır)
_jobs: dict[str, dict] = {}


# --------------------------------------------------------------------------- #
# Kütüphane depolama (her beat = library/<id>.json)
# --------------------------------------------------------------------------- #
def _beat_path(beat_id: str) -> str:
    return os.path.join(LIB, f"{beat_id}.json")


def _load_beat(beat_id: str) -> dict | None:
    p = _beat_path(beat_id)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _save_beat(beat: dict) -> None:
    with open(_beat_path(beat["id"]), "w", encoding="utf-8") as f:
        json.dump(beat, f, ensure_ascii=False, indent=2)


def _list_beats() -> list[dict]:
    out = []
    for fn in os.listdir(LIB):
        if not fn.endswith(".json"):
            continue
        try:
            with open(os.path.join(LIB, fn), encoding="utf-8") as f:
                b = json.load(f)
            bm = b["beat_map"]
            out.append({
                "id": b["id"],
                "title": b.get("title", b["id"]),
                "url": b.get("url", ""),
                "bpm": bm.get("bpm"),
                "bar_count": bm.get("bar_count"),
                "sections": len(bm.get("sections", [])),
                "lyric_sets": len(b.get("lyrics", [])),
                "created": b.get("created", ""),
            })
        except Exception:
            continue
    out.sort(key=lambda x: x.get("created", ""), reverse=True)
    return out


# --------------------------------------------------------------------------- #
# Serileştirme: fit sonucunu grid çizimi için JSON'a çevir
# --------------------------------------------------------------------------- #
def _fmt_time(sec) -> str:
    """Saniyeyi m:ss.d biçimine çevirir (ör. 2.517 -> '0:02.5')."""
    if sec is None:
        return ""
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m}:{s:04.1f}"


def _augment_sections(bm: dict) -> list:
    """Her bölüme zaman aralığı ekler (bar_starts'tan)."""
    starts = bm.get("bar_starts", [])
    dur = bm.get("duration")
    out = []
    for s in bm.get("sections", []):
        sb, cnt = s["start_bar"], s["bar_count"]
        t0 = starts[sb] if sb < len(starts) else None
        end_bar = sb + cnt
        t1 = starts[end_bar] if end_bar < len(starts) else dur
        out.append({**s, "start_t": t0, "end_t": t1,
                    "start_str": _fmt_time(t0), "end_str": _fmt_time(t1)})
    return out


def _section_repeats(bm: dict, section: str) -> list:
    """Aynı tip bölümün (nakarat1, nakarat2…) tüm tekrarlarının başlangıç zamanları."""
    import re as _re
    base = _re.sub(r"\d+$", "", section.lower())
    starts = bm.get("bar_starts", [])
    reps = []
    for s in bm.get("sections", []):
        if _re.sub(r"\d+$", "", s["name"].lower()) == base:
            sb = s["start_bar"]
            t = starts[sb] if sb < len(starts) else None
            reps.append({"name": s["name"], "start_bar": sb, "t": t, "t_str": _fmt_time(t)})
    return reps


def _serialize_fit(fit: S.FitResult, bar: dict) -> dict:
    accents = [i for i, v in enumerate(bar["slots"]) if v]
    return {
        "line": fit.line,
        "count": fit.count,
        "status": fit.status,
        "symbol": fit.symbol,
        "message": fit.message,
        "target": list(fit.target),
        "slots_per_bar": fit.slots_per_bar,
        "accents": accents,
        "kick": bar.get("kick", []),
        "snare": bar.get("snare", []),
        "syllables": fit.syllables,   # [{text,long,slot,stressed}]
        "ascii": S.render_fit(fit),
    }


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #
@app.get("/")
def index():
    return send_from_directory(os.path.join(BASE, "templates"), "index.html")


@app.get("/api/config")
def config():
    """Hangi sağlayıcı anahtarları mevcut + preset listesi."""
    presets = list(M.PROVIDER_PRESETS.keys())
    keys = {
        "openrouter": bool(os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY")),
        "gemini": bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("OPENAI_API_KEY")),
        "openai": bool(os.environ.get("OPENAI_API_KEY")),
        "anthropic": bool(os.environ.get("ANTHROPIC_API_KEY")),
        "ollama": True,
    }
    return jsonify({"presets": presets, "keys_present": keys})


@app.get("/api/beats")
def beats():
    return jsonify(_list_beats())


@app.get("/api/beat/<beat_id>")
def beat(beat_id):
    b = _load_beat(beat_id)
    if not b:
        return jsonify({"error": "bulunamadı"}), 404
    # bölümlere zaman aralığı ekle (kalıcı dosyayı bozmadan, yanıt için)
    b = {**b, "sections_timed": _augment_sections(b["beat_map"])}
    return jsonify(b)


@app.delete("/api/beat/<beat_id>")
def delete_beat(beat_id):
    p = _beat_path(beat_id)
    if os.path.exists(p):
        os.remove(p)
    return jsonify({"ok": True})


def _run_analyze(job_id: str, url: str):
    """Arka planda: indir → (uzunluk kontrolü) → analiz → kaydet. Adım adım durum."""
    try:
        _jobs[job_id] = {"status": "running", "step": "ses indiriliyor…"}
        audio_path = A.download_audio(url)

        # Çok uzun video koruması (mix/podcast yanlışlıkla verilirse)
        import librosa as _lb
        dur = _lb.get_duration(path=audio_path)
        if dur > 15 * 60:
            _jobs[job_id] = {"status": "error",
                             "error": f"Ses {int(dur/60)} dk — çok uzun. Tek bir şarkı/beat linki ver (≤15 dk)."}
            return

        _jobs[job_id] = {"status": "running", "step": f"analiz ediliyor… ({int(dur)}s ses)"}
        bm = A.analyze_track(audio_path, out=os.path.join(BASE, "_last_beatmap.json"))
        beat_id = re.sub(r"[^a-zA-Z0-9_-]", "", (os.path.splitext(os.path.basename(bm.get("audio_path", "")))[0] or uuid.uuid4().hex[:8]))
        title = bm.get("audio_path", "").split("/")[-1].replace(".mp3", "") or beat_id
        beat = {
            "id": beat_id,
            "title": title,
            "url": url,
            "created": datetime.now().isoformat(timespec="seconds"),
            "beat_map": bm,
            "lyrics": [],
        }
        _save_beat(beat)
        _jobs[job_id] = {"status": "done", "beat_id": beat_id}
    except Exception as e:
        _jobs[job_id] = {"status": "error", "error": str(e)}


@app.post("/api/analyze")
def api_analyze():
    url = (request.json or {}).get("url", "").strip()
    if not url:
        return jsonify({"error": "url gerekli"}), 400
    job_id = uuid.uuid4().hex[:12]
    _jobs[job_id] = {"status": "running", "step": "başlatılıyor…"}
    threading.Thread(target=_run_analyze, args=(job_id, url), daemon=True).start()
    return jsonify({"job_id": job_id})


@app.get("/api/job/<job_id>")
def job_status(job_id):
    return jsonify(_jobs.get(job_id, {"status": "unknown"}))


@app.post("/api/beat/<beat_id>/fit")
def api_fit(beat_id):
    b = _load_beat(beat_id)
    if not b:
        return jsonify({"error": "bulunamadı"}), 404
    data = request.json or {}
    line = data.get("line", "")
    section = data.get("section")
    bar = M._section_bar(b["beat_map"], section, None)
    fit = S.fit_line(line, bar=bar, section=section)
    return jsonify(_serialize_fit(fit, bar))


@app.post("/api/beat/<beat_id>/generate")
def api_generate(beat_id):
    b = _load_beat(beat_id)
    if not b:
        return jsonify({"error": "bulunamadı"}), 404
    data = request.json or {}
    section = data.get("section", "nakarat")
    theme = data.get("theme", "")
    keywords = data.get("keywords", "")
    provider = data.get("provider") or "openrouter"
    model = data.get("model") or M.DEFAULT_MODEL
    bm = b["beat_map"]
    sec = M._find_section(bm, section)
    n_lines = int(data.get("lines") or (min(sec["bar_count"], 8) if sec else 4))

    try:
        call_fn, label, used_model = M.resolve_caller(provider, model, None)
    except M.LLMError as e:
        return jsonify({"error": str(e), "kind": "setup"}), 400

    bar = M._section_bar(bm, section, None)
    try:
        fits = M.generate_lyrics(bm, section, theme, keywords, n_lines, call_fn)
    except M.LLMError as e:
        return jsonify({"error": str(e), "kind": "setup"}), 400
    except Exception as e:
        return jsonify({"error": str(e), "kind": "api", "provider": label}), 502

    # her satıra zaman damgası: bölüm başlangıç barı + satır sırası → bar_starts
    starts = bm.get("bar_starts", [])
    bar_dur = bm.get("bar_duration")
    sb = sec["start_bar"] if sec else 0
    lines = []
    for i, f in enumerate(fits):
        d = _serialize_fit(f, bar)
        bi = sb + i
        t = starts[bi] if bi < len(starts) else None
        d["bar_index"] = bi
        d["t"] = t
        d["t_str"] = _fmt_time(t)
        d["t_end_str"] = _fmt_time(t + bar_dur if (t is not None and bar_dur) else None)
        lines.append(d)

    reps = _section_repeats(bm, section)
    sec_t0 = starts[sb] if sb < len(starts) else None
    sec_t1 = starts[sb + (sec["bar_count"] if sec else n_lines)] if sec and sb + sec["bar_count"] < len(starts) else bm.get("duration")
    lyric_set = {
        "id": uuid.uuid4().hex[:8],
        "section": section,
        "theme": theme,
        "keywords": keywords,
        "model": f"{label}:{used_model}",
        "created": datetime.now().isoformat(timespec="seconds"),
        "start_str": _fmt_time(sec_t0),
        "end_str": _fmt_time(sec_t1),
        "repeats": reps,
        "lines": lines,
    }
    b.setdefault("lyrics", []).insert(0, lyric_set)
    _save_beat(b)
    return jsonify(lyric_set)


@app.post("/api/beat/<beat_id>/check")
def api_check(beat_id):
    """Kullanıcının kendi yazdığı satır bloğunu ölç: her satır fit + zaman damgası."""
    b = _load_beat(beat_id)
    if not b:
        return jsonify({"error": "bulunamadı"}), 404
    data = request.json or {}
    section = data.get("section", "nakarat")
    lines = [l for l in (data.get("lines") or []) if l.strip()]
    bm = b["beat_map"]
    bar = M._section_bar(bm, section, None)
    sec = M._find_section(bm, section)
    starts = bm.get("bar_starts", [])
    bar_dur = bm.get("bar_duration")
    sb = sec["start_bar"] if sec else 0
    out = []
    for i, ln in enumerate(lines):
        d = _serialize_fit(S.fit_line(ln, bar=bar, section=section), bar)
        bi = sb + i
        t = starts[bi] if bi < len(starts) else None
        d["t_str"] = _fmt_time(t)
        out.append(d)
    return jsonify({"lines": out})


@app.post("/api/beat/<beat_id>/suggest")
def api_suggest(beat_id):
    """Bir bloktaki tek satır için kafiyeli + oturan alternatifler öner."""
    b = _load_beat(beat_id)
    if not b:
        return jsonify({"error": "bulunamadı"}), 404
    data = request.json or {}
    section = data.get("section", "nakarat")
    block = data.get("block") or []
    idx = int(data.get("index", 0))
    keywords = data.get("keywords", "")
    theme = data.get("theme", "")
    provider = data.get("provider") or "openrouter"
    model = data.get("model") or M.DEFAULT_MODEL
    bm = b["beat_map"]
    bar = M._section_bar(bm, section, None)
    try:
        call_fn, label, used = M.resolve_caller(provider, model, None)
    except M.LLMError as e:
        return jsonify({"error": str(e), "kind": "setup"}), 400
    try:
        fits = M.suggest_alternatives(bm, section, block, idx, keywords, theme, call_fn)
    except M.LLMError as e:
        return jsonify({"error": str(e), "kind": "setup"}), 400
    except Exception as e:
        return jsonify({"error": str(e), "kind": "api", "provider": label}), 502
    return jsonify({"alternatives": [_serialize_fit(f, bar) for f in fits], "model": f"{label}:{used}"})


@app.delete("/api/beat/<beat_id>/lyrics/<lyric_id>")
def api_delete_lyric(beat_id, lyric_id):
    b = _load_beat(beat_id)
    if not b:
        return jsonify({"error": "bulunamadı"}), 404
    b["lyrics"] = [l for l in b.get("lyrics", []) if l.get("id") != lyric_id]
    _save_beat(b)
    return jsonify({"ok": True})


# --------------------------------------------------------------------------- #
# İlk açılışta: kökteki beat_map.json varsa kütüphaneye tohumla
# --------------------------------------------------------------------------- #
def _seed_from_root():
    root_bm = os.path.join(BASE, "beat_map.json")
    if not os.path.exists(root_bm) or _list_beats():
        return
    try:
        with open(root_bm, encoding="utf-8") as f:
            bm = json.load(f)
        title = os.path.basename(bm.get("audio_path", "beat")).replace(".mp3", "")
        beat_id = re.sub(r"[^a-zA-Z0-9_-]", "", os.path.splitext(os.path.basename(bm.get("audio_path", "seed")))[0]) or "seed"
        _save_beat({
            "id": beat_id, "title": title, "url": bm.get("source", ""),
            "created": datetime.now().isoformat(timespec="seconds"),
            "beat_map": bm, "lyrics": [],
        })
    except Exception:
        pass


if __name__ == "__main__":
    _seed_from_root()
    port = int(os.environ.get("PORT", 5001))
    print(f"rapforge dashboard → http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
