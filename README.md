# Style-preserving translation of manga sound effects

This repository replaces the Japanese sound effects (SFX, onomatopoeia) in manga with English while keeping the original hand-lettered style.

It is a course project for COMP4471 at HKUST (2026). Author: Muhammad Osman MUSA.

The core step uses [Calligrapher](https://github.com/Calligrapher2025/Calligrapher), a FLUX.1-Fill model with a style adapter. Inside the original SFX polygon it does two things in one pass:
- erases the Japanese
- writes the English word, using the original lettering as the style reference

A letter-layout prompt from the [TextFLUX](https://github.com/yyyyyxie/textflux) LoRA ("glyph mode") keeps the spelling stable. The result is pasted back inside the mask only; nothing outside the polygon is changed and no post-processing is applied.

```
Manga109 page
 ├─ 1. SFX polygons + Japanese text   (input; COO ground truth here. Not included: a detector/recognizer such as DBNet++ + TRBA)
 ├─ 2. English word per SFX           (page-aware VLM translation, translate_sfx.py --cond PAGE)
 ├─ 3. Calligrapher, glyph mode       (polygon mask; erase + write in one pass)
 └─ 4. paste back inside the mask
```

## Contents
| path | what |
|---|---|
| `src/run_calligrapher_sfx.py` | Main renderer. Builds the crop, mask, style reference and glyph layout per SFX, runs Calligrapher and pastes the result back. |
| `src/run_shards.sh` | Runs one renderer process per GPU. |
| `src/coo_to_manifest.py` | Turns Manga109 COO annotations into a JSON-lines manifest (one SFX per line). |
| `src/make_bench_manifest.py` | Builds the bench384 manifest from the ids and English targets. |
| `src/naive_overlay.py` | Baseline: plain Arial text over the original, with the Japanese kept. |
| `src/judge_sfx.py` | VLM judge (NED, JPDet), automatic seed selection, accept/reject filter, summary table with bootstrap CIs. |
| `src/make_study.py` | User-study images: shuffled, blind, original next to each result. |
| `src/translate_sfx.py`, `src/sfx_context.py`, `src/apply_translations.py` | Page-aware SFX translation. Follows Lippmann et al., COLING 2025. |
| `src/sfx_glossary.py`, `src/compare_runs.py` | Small hand glossary (fallback), and side-by-side comparison sheets. |
| `src/trans_check.py`, `src/build_translation_form.gs.in` | Translator check: picks the SFX, builds the rater images and form, analyses the answers. |
| `data/bench384_ids.txt` | The 384 benchmark SFX. |
| `data/bench384_translations.tsv` | English targets, written from the Japanese text only. |
| `data/bench384_manifest.jsonl` | Polygons, Japanese and English for the 384 SFX. |
| `data/trans50_ids.txt` | The 50 SFX of the translator check. |
| `results/bench384/` | Every judge reading (`items.csv`) and the summary table. |
| `results/user_study/` | Answer key, the three questions, and the Google Apps Script that builds the form. |
| `results/human_check/` | Judge validation: answer key, two humans' transcriptions summarised, form script, analysis script. |
| `results/translation_check/` | Translator check: page-aware words vs text-only targets, rated by two people (names removed); key, answers, summary, the translator's raw outputs. |

**Not included:** Manga109 images and any of our outputs, since every output contains Manga109 art. Manga109's license does not allow redistributing images, so get the dataset from [manga109.org](https://manga109.org) and regenerate the outputs with the scripts here.

## Setup
1. **Manga109 and COO.** Get Manga109 (images + `annotations_COO`) from manga109.org. COO itself is at <https://github.com/ku21fan/COO-Comic-Onomatopoeia>.
2. **Calligrapher.** Clone it and create its environment:
   ```bash
   git clone https://github.com/Calligrapher2025/Calligrapher.git
   cd Calligrapher && conda env create -f env.yml && conda activate calligrapher
   pip install -r /path/to/this/repo/requirements.txt
   ```
3. **Weights.** FLUX.1-Fill-dev is gated, so accept its license on Hugging Face first. Then download:
   ```python
   from huggingface_hub import snapshot_download, hf_hub_download
   M = "/path/to/models"
   snapshot_download("black-forest-labs/FLUX.1-Fill-dev", local_dir=f"{M}/FLUX.1-Fill-dev")
   snapshot_download("google/siglip-so400m-patch14-384", local_dir=f"{M}/siglip")
   snapshot_download("Calligrapher2025/Calligrapher", local_dir=f"{M}/Calligrapher")
   hf_hub_download("yyyyyxie/textflux-lora", "pytorch_lora_weights.safetensors", local_dir=f"{M}/textflux")
   ```
4. **Paths and font.** Write `Calligrapher/path_dict.json` with:
   - `base_model_path`, `image_encoder_path`, `calligrapher_path`: the paths above
   - `textflux_path`: the LoRA file
   
   Copy `Arial-Unicode-Regular.ttf` (from the TextFLUX repo) to `Calligrapher/resources/`.

**Hardware.** 12 GB cards work with sequential CPU offload (`--memory seq`). Glyph mode takes about 17 GB of RAM per process; on a 125 GB machine run at most 4 processes. Speed is about 171 s per image at 512 px and 20 steps on an RTX 3080 Ti.

## Reproducing bench384
```bash
cd src
# manifest of all COO SFX, then the 384-SFX benchmark manifest (or use data/bench384_manifest.jsonl)
python coo_to_manifest.py /path/to/Manga109 sfx_manifest.jsonl
python make_bench_manifest.py sfx_manifest.jsonl ../data/bench384_ids.txt ../data/bench384_translations.tsv bench384_manifest.jsonl

# ours: glyph mode, 2 seeds, 4 GPUs
REPO=/path/to/Calligrapher OUT=/path/to/out/bench IDS=../data/bench384_ids.txt SEEDS=2 \
  bash run_shards.sh bench384_manifest.jsonl /path/to/Manga109/images glyph 4

# baseline
python naive_overlay.py --manifest bench384_manifest.jsonl --image-root /path/to/Manga109/images \
  --ids ../data/bench384_ids.txt --out /path/to/out/bench_naive \
  --font /path/to/Calligrapher/resources/Arial-Unicode-Regular.ttf

# judge via OpenRouter (judge openai/gpt-4o, selector google/gemini-3.8-flash)
export OPENROUTER_API_KEY=...
python judge_sfx.py --out /path/to/out/eval --run calligrapher=/path/to/out/bench \
  --run naive=/path/to/out/bench_naive --original --judge-rpm 18
```

**How bench384 was built.** OnomatoBridge released no test ids, outputs or judge prompts, so we rebuilt its set with its own rule:
- 384 SFX whose bounding box is at least 300 px on both sides
- sampled with seed 4471 from the 944 COO polygons that are not linked fragments and contain kana; 83 books
- English targets written from the Japanese text only, the same condition as OnomatoBridge's GPT-4o targets

**Judge prompts** (fixed, `src/judge_sfx.py`):
- **NED** uses the SFX bounding box plus 10%: *"This is a crop of a manga page around a sound effect. Transcribe the English (Latin-alphabet) sound-effect lettering exactly as it is written, letter by letter, even if it is not a real word. Reply with the letters only. If there are no Latin letters, reply NONE."*
- **JPDet** uses the same crop with everything outside the SFX mask whited out: *"This is a region cut out of a manga page (everything outside it is blanked white). Are any Japanese characters (hiragana, katakana or kanji) visible in this image? Answer with exactly one word: True or False."*

## Results (bench384, judge GPT-4o)
| method | n | NED ↑ | JPDet ↓ |
|---|---|---|---|
| ours, seed 0 | 384 | 0.814 | 0.049 |
| ours, best of 2 (auto-selected) | 384 | 0.847 | 0.044 |
| ours, accepted only (75% yield) | 288 | 0.919 | 0.000 |
| ours without glyph layout (plain Calligrapher), seed 0 | 384 | 0.822 | 0.091 |
| naive Arial overlay | 384 | 0.963 | 0.359 |
| untouched originals | 384 | 0.017 | 0.768 |

95% bootstrap CIs are in `results/bench384/summary.md`.

**User study.** 5 raters scored 20 bench384 SFX, drawn at random from all 384 rather than only the accepted ones, on a 1–5 scale. Ours vs the naive overlay:

| | ours | naive |
|---|---|---|
| Style | 4.38 | 1.25 |
| Residual | 4.35 | 1.13 |
| Readability | 3.90 | 4.81 |

## Credits and licenses
- **Code:** MIT (see `LICENSE`).
- **`data/bench384_manifest.jsonl`:** derived from COO annotations, CC BY 4.0.
- **Builds on:**
  - Calligrapher (Ma et al., 2025)
  - TextFLUX (Xie et al., 2025)
  - FLUX.1-Fill-dev (Black Forest Labs), under its non-commercial license
  - COO (Baek et al., ECCV 2022)
  - Manga109 (Matsui et al., 2017; Aizawa et al., 2020)
  - Lippmann et al., *Context-Informed Machine Translation of Manga using Multimodal Large Language Models*, COLING 2025
