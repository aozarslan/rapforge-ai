# rapforge

> **English:** rapforge analyses a beat (YouTube link) — BPM, bar structure, kick/snare pattern and sections — then checks whether a lyric line fits that grid (syllable-aware) and generates grid-fitting Turkish rap lyrics with Claude or OpenAI.

Beat analiz + Türkçe rap sözü uydurma sistemi.

Bir beat'i (YouTube linki) analiz eder; BPM, bar yapısı, kick/snare pattern'i ve
bölümleri (intro/verse/nakarat/bridge/outro) çıkarır. Sonra bir söz satırının
bu grid'e oturup oturmadığını hesaplar ve Claude API ile grid'e uygun söz üretir.

## Kurulum

```bash
python3 -m venv .venv
source .venv/bin/activate       # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
```

`ffmpeg` gerekli (yt-dlp ses çıkarımı için): `brew install ffmpeg`

Söz üretimi (`write`) için Anthropic **veya** OpenAI anahtarı:
```bash
export ANTHROPIC_API_KEY=sk-ant-...   # claude-* modelleri için
export OPENAI_API_KEY=sk-...          # gpt-* modelleri için
```
Sağlayıcı model adından otomatik seçilir (`gpt-*` → OpenAI, `claude-*` → Anthropic)
ya da `--provider openai|anthropic` ile açıkça verilir.

## Kullanım

**1) Beat analizi** — `beat_map.json` üretir, özet yazar:
```bash
python main.py analyze "https://youtu.be/LgS91RB_BDk"
```

**2) Satır oturuyor mu?** — heceleyip bar grid'ine yerleştirir:
```bash
python main.py fit "parodi meleğimi görünce yüksek promil" --section nakarat
```
Çıktı:
```
⚠️ 14 hece — hedef 6-12, 2 hece fazla.
Grid : |PA-ro-di-ME  LE-Ğİ-Mİ  GÖ-RÜN-ce-YÜK  SEK-pro-MİL|
       (BÜYÜK harf = kick/snare vurgusuna denk gelen hece)
```

**3) Söz üret** — grid'e uygun, doğrulanmış (max 3 iterasyon) sözler:
```bash
# Anthropic (varsayılan)
python main.py write --section nakarat --theme "gece şehrin ışıkları" --keywords "parodi,promil,profil"

# OpenAI ile
python main.py write --section nakarat --theme "..." --keywords "..." --model gpt-4o
```

### Ücretsiz sağlayıcılar (kart gerektirmez)

`--base-url` ile OpenAI-uyumlu herhangi bir endpoint kullanılabilir:

```bash
# Google Gemini (ücretsiz tier — aistudio.google.com/apikey)
export OPENAI_API_KEY=<gemini_key>
python main.py write --section nakarat --theme "..." --keywords "..." \
  --model gemini-2.0-flash \
  --base-url https://generativelanguage.googleapis.com/v1beta/openai/

# OpenRouter (ücretsiz modeller — openrouter.ai/keys)
export OPENAI_API_KEY=<openrouter_key>
python main.py write --section nakarat --theme "..." --keywords "..." \
  --model "meta-llama/llama-3.3-70b-instruct:free" \
  --base-url https://openrouter.ai/api/v1

# Yerel Ollama (tamamen ücretsiz, key yok — ollama.com)
python main.py write --section nakarat --theme "..." --keywords "..." \
  --model llama3.1 --base-url http://localhost:11434/v1
```

## Modüller

| Dosya | İş |
|-------|----|
| `analyze.py`  | yt-dlp indirme + librosa analizi → `beat_map.json` (BPM, beat/bar grid, kick/snare, bölümler) |
| `syllable.py` | Türkçe heceleme, uzun/kısa hece, `fit_line()` bar oturtma, ASCII grid |
| `main.py`     | `analyze` / `fit` / `write` CLI komutları |

## beat_map.json yapısı

```jsonc
{
  "bpm": 95.34,
  "bar_duration": 2.517,
  "sections": [{ "name": "nakarat1", "start_bar": 0, "bar_count": 7, "energy": 0.72 }, ...],
  "bar_grid": [{ "bar": 0, "start": 0.0, "slots": [16'lık 0/1], "kick": [...], "snare": [...] }, ...]
}
```

## Notlar

- Heceleme TDK kuralına dayanır (son ünsüz sonraki heceyi başlatır). Hece **sayısı**
  = ünlü sayısı olduğundan her zaman kesindir; loanword'lerde bölünme yeri (ör.
  `elektrik → e-lekt-rik`) sözlükten farklı olabilir, sayı değişmez.
- Bölüm etiketleri enerji tabanlı sezgiseldir: yüksek enerji → nakarat, düşük →
  bridge/verse. Trap tarzı beatlerde nakarat genelde verse'ten daha yüksek enerjilidir.
