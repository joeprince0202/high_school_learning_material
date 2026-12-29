#!/usr/bin/env python3
"""
Daily 25-Question High School English Quiz Generator
- 20 Vocabulary questions (Level 3-5 from CEEC 111 Reference Vocabulary PDF)
- 3 High-school common idioms/phrases questions
- 2 Preposition application questions

Supports dual AI engines:
1. Google Gemini API (priority when GEMINI_API_KEY is set)
2. GitHub Models API (automatic fallback using GITHUB_TOKEN)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from pypdf import PdfReader

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from sync_wrong_pool import (  # noqa: E402
    DEFAULT_DAILY_MAX,
    WRONG_POOL_PATH,
    load_wrong_pool,
    save_wrong_pool,
)

REPO_ROOT = SCRIPT_DIR.parent
PDF_PATH = REPO_ROOT / "english" / "reference" / "高中英文參考詞彙表(111學年度起適用).pdf"
DAILY_DIR = REPO_ROOT / "english" / "daily"
MANIFEST_PATH = DAILY_DIR / "manifest.json"

TAIPEI_TZ = dt.timezone(dt.timedelta(hours=8))

GEMINI_FALLBACK_MODELS = [
    "gemini-flash-latest",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
]
_DISCOVERED_GEMINI_MODELS: list[str] | None = None
GITHUB_MODELS_ENDPOINTS = [
    ("https://models.github.ai/inference/chat/completions", "openai/gpt-4o-mini"),
    ("https://models.github.ai/inference/chat/completions", "openai/gpt-4.1-mini"),
    ("https://models.inference.ai.azure.com/chat/completions", "gpt-4o-mini"),
]


def parse_vocab_pdf(pdf_path: Path, levels: tuple[int, ...] = (3, 4, 5)) -> list[dict[str, Any]]:
    """Extract (word, raw_word, pos, level) entries from the alphabetical section of the CEEC PDF."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"Reference PDF not found: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    in_alpha = False
    lines: list[str] = []

    for page in reader.pages:
        text = page.extract_text() or ""
        raw = [line.strip() for line in text.splitlines() if line.strip()]
        if not raw:
            continue

        first = raw[0]
        if first.startswith("附錄"):
            if in_alpha:
                break
            continue
        if first.startswith("依字母排序"):
            in_alpha = True

        if not in_alpha:
            continue

        start = 0
        if first.startswith("依字母排序") or first == "高中英文參考詞彙表":
            start = 1
            if len(raw) > 1 and re.fullmatch(r"\d+", raw[1]):
                start = 2

        for line in raw[start:]:
            if line == "依字母排序" or re.fullmatch(r"[A-Z]", line):
                continue
            lines.append(line)

    # Join wrapped lines: every entry terminates with a level digit 1-6.
    entries: list[str] = []
    buf = ""
    for line in lines:
        buf = f"{buf} {line}".strip() if buf else line
        if re.search(r"\s[1-6]$", buf):
            entries.append(re.sub(r"/\s+", "/", buf))
            buf = ""

    pos_pattern = re.compile(r"^(.+?)\s+((?:\(?[a-z]+\.?\)?(?:/\(?[a-z]+\.?\)?)*))\s+([1-6])$")
    words: list[dict[str, Any]] = []
    seen: set[str] = set()

    for entry in entries:
        match = pos_pattern.match(entry)
        if not match:
            continue
        raw_word = match.group(1).strip()
        pos = match.group(2).strip()
        level = int(match.group(3))
        if level not in levels:
            continue

        # Clean base word for testing: e.g., "accomplish(ment)" -> "accomplish", "adviser/advisor" -> "adviser"
        primary = raw_word.split("/")[0].strip()
        base_word = re.sub(r"\([^)]*\)", "", primary).strip()
        base_word = re.sub(r"\s+", " ", base_word)

        if not base_word or not re.fullmatch(r"[A-Za-z][A-Za-z\-']*", base_word):
            continue
        key = base_word.lower()
        if key in seen:
            continue
        seen.add(key)

        words.append(
            {
                "word": base_word,
                "raw": raw_word,
                "pos": pos,
                "level": level,
            }
        )

    return words


def load_recent_history(daily_dir: Path, lookback_days: int = 30) -> tuple[set[str], list[str], list[str]]:
    """Return recently tested vocab words, phrases, and preposition grammar points to avoid repeats."""
    used_words: set[str] = set()
    used_phrases: list[str] = []
    used_preps: list[str] = []

    if not daily_dir.exists():
        return used_words, used_phrases, used_preps

    json_files = sorted(
        [p for p in daily_dir.glob("????-??-??.json")],
        reverse=True,
    )[:lookback_days]

    for path in json_files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        for q in data.get("questions", []):
            cat = q.get("category")
            target = str(q.get("target", "")).strip()
            if not target:
                continue
            if cat == "vocab":
                used_words.add(target.lower())
            elif cat == "phrase":
                used_phrases.append(target)
            elif cat == "preposition":
                used_preps.append(target)

    return used_words, used_phrases[:45], used_preps[:30]


def select_review_items(
    wrong_pool: dict[str, Any],
    quiz_date: str,
) -> dict[str, list[dict[str, Any]]]:
    """Select review items from wrong_pool respecting dailyMax caps (vocab<=5, phrase<=2, prep<=1)."""
    rules = wrong_pool.get("rules", {})
    daily_max = rules.get("dailyMax", DEFAULT_DAILY_MAX)
    items = wrong_pool.get("items", [])

    picked: dict[str, list[dict[str, Any]]] = {"vocab": [], "phrase": [], "preposition": []}
    for cat in ("vocab", "phrase", "preposition"):
        cap = int(daily_max.get(cat, DEFAULT_DAILY_MAX[cat]))
        if cap <= 0:
            continue
        cat_items = [it for it in items if it.get("category") == cat and it.get("target")]
        # Rotate fairly: prefer items not tested today, oldest lastQuizDate first, lowest correctCount, highest wrongCount
        cat_items.sort(
            key=lambda it: (
                it.get("lastQuizDate") == quiz_date,
                it.get("lastQuizDate") or "",
                int(it.get("correctCount", 0)),
                -int(it.get("wrongCount", 1)),
            )
        )
        picked[cat] = cat_items[:cap]
    return picked


def select_vocab_words(
    pool: list[dict[str, Any]],
    used_words: set[str],
    rng: random.Random,
    review_vocab: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Select 20 vocab words: up to 5 from wrong_pool + remaining fresh Level 3-5 words from PDF."""
    review_vocab = review_vocab or []
    pool_by_lower = {w["word"].lower(): w for w in pool}

    selected: list[dict[str, Any]] = []
    chosen_lower: set[str] = set()

    for rv in review_vocab:
        target = str(rv.get("target", "")).strip()
        if not target or target.lower() in chosen_lower:
            continue
        pdf_entry = pool_by_lower.get(target.lower())
        selected.append(
            {
                "word": pdf_entry["word"] if pdf_entry else target,
                "raw": pdf_entry["raw"] if pdf_entry else target,
                "pos": (pdf_entry["pos"] if pdf_entry else rv.get("pos")) or "n./v.",
                "level": (pdf_entry["level"] if pdf_entry else rv.get("level")) or 4,
                "isReview": True,
                "reviewProgress": int(rv.get("correctCount", 0)),
            }
        )
        chosen_lower.add(target.lower())

    remaining = 20 - len(selected)
    # Distribute remaining fresh slots across L3 (30%), L4 (40%), L5 (30%)
    q3 = round(remaining * 0.3)
    q5 = round(remaining * 0.3)
    q4 = remaining - q3 - q5
    quotas = {3: q3, 4: q4, 5: q5}

    for level, quota in quotas.items():
        if quota <= 0:
            continue
        level_pool = [w for w in pool if w["level"] == level and w["word"].lower() not in chosen_lower]
        fresh = [w for w in level_pool if w["word"].lower() not in used_words]
        candidates = fresh if len(fresh) >= quota else level_pool
        picks = rng.sample(candidates, quota)
        for p in picks:
            entry = dict(p)
            entry["isReview"] = False
            entry["reviewProgress"] = None
            selected.append(entry)
            chosen_lower.add(p["word"].lower())

    rng.shuffle(selected)
    return selected


def http_get_json(url: str, headers: dict[str, str] | None = None, timeout: int = 30) -> dict[str, Any]:
    req = urllib.request.Request(url, headers=headers or {}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"HTTP {exc.code} {exc.reason}: {body}") from exc


def http_post_json(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: int = 90) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"HTTP {exc.code} {exc.reason}: {body}") from exc


def discover_gemini_models(api_key: str) -> list[str]:
    """Query Gemini models.list to automatically pick currently available flash models."""
    global _DISCOVERED_GEMINI_MODELS
    if _DISCOVERED_GEMINI_MODELS is not None:
        return _DISCOVERED_GEMINI_MODELS

    override = os.environ.get("GEMINI_MODEL", "").strip()
    candidates: list[str] = []
    if override:
        candidates.append(override.removeprefix("models/"))

    candidates.append("gemini-flash-latest")

    excluded_tokens = ("tts", "image", "audio", "live", "native", "robotics", "computer-use", "embedding", "aqa", "vision")
    try:
        data = http_get_json(f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}")
        discovered: list[tuple[tuple[int, int, int], str]] = []
        for item in data.get("models", []):
            methods = item.get("supportedGenerationMethods", [])
            if "generateContent" not in methods:
                continue
            name = str(item.get("name", "")).removeprefix("models/")
            low = name.lower()
            if not low.startswith("gemini-") or "flash" not in low:
                continue
            if any(tok in low for tok in excluded_tokens):
                continue
            # Sort key: prefer higher version number, prefer non-lite/non-preview slightly within same version
            ver_match = re.search(r"gemini-(\d+)(?:\.(\d+))?", low)
            major = int(ver_match.group(1)) if ver_match else 0
            minor = int(ver_match.group(2)) if (ver_match and ver_match.group(2)) else 0
            stability = 2 if ("preview" not in low and "exp" not in low and "lite" not in low) else (1 if "lite" in low else 0)
            discovered.append(((major, minor, stability), name))

        discovered.sort(key=lambda x: x[0], reverse=True)
        for _, name in discovered:
            if name not in candidates:
                candidates.append(name)
        print(f"[info] Discovered Gemini models: {candidates[:6]}", file=sys.stderr)
    except Exception as exc:
        print(f"[warn] Could not list Gemini models ({exc}); using fallback list.", file=sys.stderr)

    for fb in GEMINI_FALLBACK_MODELS:
        if fb not in candidates:
            candidates.append(fb)

    _DISCOVERED_GEMINI_MODELS = candidates[:8]
    return _DISCOVERED_GEMINI_MODELS


def strip_code_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def call_gemini(prompt: str, api_key: str) -> tuple[dict[str, Any], str]:
    models = discover_gemini_models(api_key)
    last_err: Exception | None = None
    for model in models:
        clean_model = model.removeprefix("models/")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{clean_model}:generateContent?key={api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.7,
                "responseMimeType": "application/json",
            },
        }
        try:
            res = http_post_json(url, {"Content-Type": "application/json"}, payload)
            text = res["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(strip_code_fences(text)), f"Gemini ({clean_model})"
        except Exception as exc:
            last_err = exc
            print(f"[warn] Gemini model {clean_model} failed: {exc}", file=sys.stderr)
    raise RuntimeError(f"All Gemini models failed: {last_err}")


def call_github_models(prompt: str, token: str) -> tuple[dict[str, Any], str]:
    last_err: Exception | None = None
    for url, model in GITHUB_MODELS_ENDPOINTS:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
        }
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a senior Taiwanese high school English exam writer specializing in GSAT (學測) "
                        "multiple-choice questions. Always reply with strictly valid JSON only."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.7,
            "response_format": {"type": "json_object"},
        }
        try:
            res = http_post_json(url, headers, payload)
            text = res["choices"][0]["message"]["content"]
            return json.loads(strip_code_fences(text)), f"GitHub Models ({model})"
        except Exception as exc:
            last_err = exc
            print(f"[warn] GitHub Models {model} at {url} failed: {exc}", file=sys.stderr)
    raise RuntimeError(f"All GitHub Models endpoints failed: {last_err}")


def call_ai(prompt: str, engine_pref: str = "auto") -> tuple[dict[str, Any], str]:
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    github_token = os.environ.get("GITHUB_TOKEN", "").strip()

    if engine_pref == "gemini":
        if not gemini_key:
            raise RuntimeError("GEMINI_API_KEY is required when --engine gemini is specified.")
        return call_gemini(prompt, gemini_key)

    if engine_pref == "github":
        if not github_token:
            raise RuntimeError("GITHUB_TOKEN is required when --engine github is specified.")
        return call_github_models(prompt, github_token)

    # Auto mode: prioritize GEMINI_API_KEY, fall back to GitHub Models
    errors: list[str] = []
    if gemini_key:
        try:
            return call_gemini(prompt, gemini_key)
        except Exception as exc:
            errors.append(f"Gemini: {exc}")
            print(f"[info] Falling back to GitHub Models after Gemini failure...", file=sys.stderr)

    if github_token:
        try:
            return call_github_models(prompt, github_token)
        except Exception as exc:
            errors.append(f"GitHub Models: {exc}")

    raise RuntimeError(
        "No AI engine succeeded. Set GEMINI_API_KEY or GITHUB_TOKEN. Errors: " + " | ".join(errors)
    )


def build_vocab_batch_prompt(words: list[dict[str, Any]]) -> str:
    word_lines = "\n".join(
        f"{i + 1}. {w['word']} ({w['pos']}, Level {w['level']})"
        + (" [錯題複習：請撰寫全新語境例句]" if w.get("isReview") else "")
        for i, w in enumerate(words)
    )
    return f"""請為台灣高中生（學測程度）出 {len(words)} 題「英文核心單字語境選擇題」。

指定的 {len(words)} 個目標單字如下（每一題必須對應其中一個指定單字，順序一致）：
{word_lines}

出題規範（非常重要，請嚴格遵守）：
1. 每題皆為單句語境克漏字，空格用 `______` 表示，句子長度 14～28 字，語境自然明確，有清楚的線索可以選出唯一正解。
2. 每題提供 4 個選項 `options`（字串陣列），4 個選項必須詞性與文法形態完全一致（例如皆為動詞過去式、皆為單數名詞、皆為形容詞），且干擾選項必須是合理的高中常見單字。
3. 正解可以依照句子文法需要進行時態或單複數變化（例如 target 是 `eliminate`，選項裡可以是 `eliminated` 或 `eliminate`，其餘 3 個干擾項也必須同樣形態）。
4. `answer` 為正解在 `options` 中的索引（0～3 整數）。
5. `optionNotes` 為長度 4 的字串陣列，依序對應 4 個選項的簡短繁體中文釋義（例如 `"消除、淘汰"`），不要在開頭寫 (A)(B)(C)(D)。
6. `explanation` 用繁體中文說明解題關鍵線索與語境邏輯，**不要寫死 (A)/(B)/(C)/(D)**（因為系統會自動重排選項順序），請直接寫出正確單字。
7. `keyPoint` 提供一句重點整理（單字＋詞性＋中文＋常見搭配詞）。
8. 全程使用繁體中文（台灣用語）。

請只回傳以下 JSON 結構：
{{
  "questions": [
    {{
      "category": "vocab",
      "level": 4,
      "target": "指定的原形單字",
      "pos": "本題測驗的詞性如 v. / n. / adj. / adv.",
      "stem": "包含 ______ 的完整英文題幹",
      "options": ["opt0", "opt1", "opt2", "opt3"],
      "optionNotes": ["中文釋義0", "中文釋義1", "中文釋義2", "中文釋義3"],
      "answer": 0,
      "translation": "完整題幹填入正解後的流暢繁體中文翻譯",
      "explanation": "繁體中文解題思路（不含 A/B/C/D 字母）",
      "keyPoint": "核心單字與高頻搭配整理"
    }}
  ]
}}"""


def build_mixed_batch_prompt(
    words: list[dict[str, Any]],
    recent_phrases: list[str],
    recent_preps: list[str],
    review_phrases: list[dict[str, Any]] | None = None,
    review_preps: list[dict[str, Any]] | None = None,
) -> str:
    review_phrases = review_phrases or []
    review_preps = review_preps or []

    word_lines = "\n".join(
        f"{i + 1}. {w['word']} ({w['pos']}, Level {w['level']})"
        + (" [錯題複習：請撰寫全新語境例句]" if w.get("isReview") else "")
        for i, w in enumerate(words)
    )
    avoid_phrases = ", ".join(recent_phrases) if recent_phrases else "無"
    avoid_preps = ", ".join(recent_preps) if recent_preps else "無"

    phrase_review_block = ""
    if review_phrases:
        rp_lines = "\n".join(f"  - 第 {i + 1} 題必考錯題複習片語：{rp['target']}" for i, rp in enumerate(review_phrases))
        phrase_review_block = (
            f"- **前 {len(review_phrases)} 題必須依序測驗以下錯題池片語（請撰寫全新語境例句，勿重複舊題幹）**：\n"
            f"{rp_lines}\n"
            f"- 其餘 {3 - len(review_phrases)} 題請挑選新的高中高頻片語。\n"
        )

    prep_review_block = ""
    if review_preps:
        pr_lines = "\n".join(f"  - 第 {i + 1} 題必考錯題複習介係詞考點：{pr['target']}" for i, pr in enumerate(review_preps))
        prep_review_block = (
            f"- **前 {len(review_preps)} 題必須依序測驗以下錯題池介係詞考點（請撰寫全新語境例句）**：\n"
            f"{pr_lines}\n"
            f"- 其餘 {2 - len(review_preps)} 題請挑選新的高中必考介係詞考點。\n"
        )

    return f"""請為台灣高中生（學測程度）一次產出共 {len(words) + 5} 題英文選擇題，包含三個部分：

【第一部分：{len(words)} 題核心單字測驗（category = "vocab"）】
必須依序對應以下 {len(words)} 個目標單字：
{word_lines}

【第二部分：3 題高中常用片語測驗（category = "phrase"）】
{phrase_review_block}- 挑選台灣高中／學測高頻動詞片語或介係詞片語（例如 account for, put off, come across, make up for, live up to, take ... for granted, in terms of, on behalf of, regardless of 等）。
- 新出題請盡量避開近期已考過的片語：{avoid_phrases}
- 每題 4 個選項皆為常見高中片語，文法結構一致。`level` 請填 `null`，`pos` 填 `"phr."`，`target` 填該正確片語原形。

【第三部分：2 題介係詞應用測驗（category = "preposition"）】
{prep_review_block}- 測驗高中必考介係詞用法（例如動詞／形容詞固定搭配介係詞如 be absorbed in, consist of, result in, be accustomed to, prevent ... from；或容易混淆的介係詞如 despite vs. in spite of, during vs. for, by vs. until, through vs. throughout, beyond, beneath, among vs. between 等）。
- 新出題請盡量避開近期已考過的介係詞考點：{avoid_preps}
- 每題 4 個選項皆為介係詞（或介係詞片語）。`level` 請填 `null`，`pos` 填 `"prep."`，`target` 填本題核心介係詞考點（例如 `"be accustomed to"` 或 `"despite"`）。

共同出題規範（請嚴格遵守）：
1. 題幹空格一律使用 `______`，句子自然道地、具明確上下文線索，僅有唯一正解。
2. 每題 `options` 與 `optionNotes` 皆為長度 4 的字串陣列，`optionNotes` 為各選項簡短繁體中文釋義或用法說明（**不要**寫 (A)(B)(C)(D)）。
3. `answer` 為正解在 `options` 中的索引（0～3）。
4. `explanation` 用繁體中文清楚說明為何選該正解與語意／文法關鍵，**不要寫死 (A)/(B)/(C)/(D)**（系統會自動隨機排列選項）。
5. `keyPoint` 提供一句重點筆記（片語搭配、介係詞公式或易混淆比較）。
6. 全程使用繁體中文（台灣用語）。

請只回傳以下 JSON 結構，陣列 `questions` 總長度必須剛好為 {len(words) + 5} 題（前 {len(words)} 題 vocab、接著 3 題 phrase、最後 2 題 preposition）：
{{
  "questions": [
    {{
      "category": "vocab | phrase | preposition",
      "level": 4,
      "target": "核心單字／片語／介係詞考點",
      "pos": "v. / n. / adj. / adv. / phr. / prep.",
      "stem": "包含 ______ 的完整英文題幹",
      "options": ["opt0", "opt1", "opt2", "opt3"],
      "optionNotes": ["中文說明0", "中文說明1", "中文說明2", "中文說明3"],
      "answer": 0,
      "translation": "完整繁體中文翻譯",
      "explanation": "繁體中文詳解（不含 A/B/C/D）",
      "keyPoint": "重點筆記"
    }}
  ]
}}"""


def validate_and_normalize_questions(
    raw_questions: list[dict[str, Any]],
    expected_categories: list[str],
    expected_vocab_words: list[dict[str, Any]],
    rng: random.Random,
    expected_phrase_reviews: list[dict[str, Any]] | None = None,
    expected_prep_reviews: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    if not isinstance(raw_questions, list) or len(raw_questions) != len(expected_categories):
        raise ValueError(
            f"Expected {len(expected_categories)} questions, got {len(raw_questions) if isinstance(raw_questions, list) else type(raw_questions)}"
        )

    expected_phrase_reviews = expected_phrase_reviews or []
    expected_prep_reviews = expected_prep_reviews or []

    cat_labels = {
        "vocab": "核心單字",
        "phrase": "常用片語",
        "preposition": "介係詞應用",
    }

    vocab_idx = 0
    phrase_idx = 0
    prep_idx = 0
    normalized: list[dict[str, Any]] = []

    for i, (q, expected_cat) in enumerate(zip(raw_questions, expected_categories)):
        if not isinstance(q, dict):
            raise ValueError(f"Question {i+1} is not an object")

        options = q.get("options")
        notes = q.get("optionNotes")
        answer = q.get("answer")
        stem = str(q.get("stem", "")).strip()
        translation = str(q.get("translation", "")).strip()
        explanation = str(q.get("explanation", "")).strip()
        key_point = str(q.get("keyPoint", "")).strip()

        if not stem or "____" not in stem:
            raise ValueError(f"Question {i+1} missing blank in stem: {stem}")
        if not isinstance(options, list) or len(options) != 4 or any(not str(o).strip() for o in options):
            raise ValueError(f"Question {i+1} must have 4 non-empty options")
        if len({str(o).strip().lower() for o in options}) != 4:
            raise ValueError(f"Question {i+1} has duplicate options: {options}")
        if not isinstance(notes, list) or len(notes) != 4:
            notes = [""] * 4
        if not isinstance(answer, int) or not (0 <= answer <= 3):
            raise ValueError(f"Question {i+1} invalid answer index: {answer}")

        # Shuffle options and notes together so answer positions are unbiased
        paired = [(str(options[j]).strip(), str(notes[j]).strip(), j == answer) for j in range(4)]
        rng.shuffle(paired)
        new_options = [p[0] for p in paired]
        new_notes = [p[1] for p in paired]
        new_answer = next(idx for idx, p in enumerate(paired) if p[2])

        level = q.get("level")
        target = str(q.get("target", "")).strip()
        pos = str(q.get("pos", "")).strip()
        is_review = False
        review_progress: int | None = None

        if expected_cat == "vocab":
            vw = expected_vocab_words[vocab_idx]
            vocab_idx += 1
            level = vw["level"]
            target = vw["word"]
            if not pos:
                pos = vw["pos"]
            is_review = bool(vw.get("isReview", False))
            review_progress = vw.get("reviewProgress")
        elif expected_cat == "phrase":
            level = None
            pos = pos or "phr."
            if phrase_idx < len(expected_phrase_reviews):
                rv = expected_phrase_reviews[phrase_idx]
                target = str(rv["target"])
                is_review = True
                review_progress = int(rv.get("correctCount", 0))
            else:
                target = target or new_options[new_answer]
            phrase_idx += 1
        else:
            level = None
            pos = pos or "prep."
            if prep_idx < len(expected_prep_reviews):
                rv = expected_prep_reviews[prep_idx]
                target = str(rv["target"])
                is_review = True
                review_progress = int(rv.get("correctCount", 0))
            else:
                target = target or new_options[new_answer]
            prep_idx += 1

        normalized.append(
            {
                "category": expected_cat,
                "categoryLabel": cat_labels[expected_cat],
                "level": level,
                "target": target,
                "pos": pos,
                "isReview": is_review,
                "reviewProgress": review_progress,
                "stem": stem,
                "options": new_options,
                "optionNotes": new_notes,
                "answer": new_answer,
                "translation": translation,
                "explanation": explanation,
                "keyPoint": key_point,
            }
        )

    return normalized


def generate_batch_with_retry(
    prompt: str,
    expected_categories: list[str],
    expected_vocab_words: list[dict[str, Any]],
    engine_pref: str,
    rng: random.Random,
    max_retries: int = 3,
    expected_phrase_reviews: list[dict[str, Any]] | None = None,
    expected_prep_reviews: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            raw_data, used_engine = call_ai(prompt, engine_pref=engine_pref)
            questions = validate_and_normalize_questions(
                raw_data.get("questions", []),
                expected_categories,
                expected_vocab_words,
                rng,
                expected_phrase_reviews=expected_phrase_reviews,
                expected_prep_reviews=expected_prep_reviews,
            )
            return questions, used_engine
        except Exception as exc:
            last_err = exc
            print(f"[warn] Batch attempt {attempt}/{max_retries} failed: {exc}", file=sys.stderr)
            if attempt < max_retries:
                time.sleep(2 * attempt)
    raise RuntimeError(f"Batch generation failed after {max_retries} attempts: {last_err}")


def rebuild_manifest(daily_dir: Path, manifest_path: Path) -> None:
    entries = []
    for path in sorted(daily_dir.glob("????-??-??.json"), reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        date_str = data.get("date") or path.stem
        qs = data.get("questions", [])
        entries.append(
            {
                "date": date_str,
                "title": data.get("title", f"每日英文 25 題特訓｜{date_str}"),
                "file": path.name,
                "questionCount": len(qs),
                "engine": data.get("engine", "AI"),
                "generatedAt": data.get("generatedAt", ""),
            }
        )

    manifest = {
        "updatedAt": dt.datetime.now(TAIPEI_TZ).isoformat(timespec="seconds"),
        "count": len(entries),
        "latest": entries[0]["date"] if entries else None,
        "quizzes": entries,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate daily 25-question English quiz.")
    parser.add_argument("--date", help="Quiz date in YYYY-MM-DD (default: today in Asia/Taipei)")
    parser.add_argument("--engine", choices=["auto", "gemini", "github"], default="auto")
    parser.add_argument("--force", action="store_true", help="Overwrite if quiz for date already exists")
    parser.add_argument("--seed", type=int, help="Optional random seed for reproducibility")
    parser.add_argument("--manifest-only", action="store_true", help="Only rebuild manifest.json")
    args = parser.parse_args()

    DAILY_DIR.mkdir(parents=True, exist_ok=True)

    if args.manifest_only:
        rebuild_manifest(DAILY_DIR, MANIFEST_PATH)
        print(f"Rebuilt manifest at {MANIFEST_PATH}")
        return 0

    now_taipei = dt.datetime.now(TAIPEI_TZ)
    quiz_date = args.date or now_taipei.strftime("%Y-%m-%d")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", quiz_date):
        raise ValueError(f"Invalid --date format: {quiz_date} (expected YYYY-MM-DD)")

    out_path = DAILY_DIR / f"{quiz_date}.json"
    if out_path.exists() and not args.force:
        print(f"Quiz for {quiz_date} already exists at {out_path}. Use --force to overwrite.")
        rebuild_manifest(DAILY_DIR, MANIFEST_PATH)
        return 0

    rng = random.Random(args.seed if args.seed is not None else f"{quiz_date}-{time.time_ns()}")

    print(f"[1/4] Parsing reference vocabulary PDF (Level 3-5)...")
    vocab_pool = parse_vocab_pdf(PDF_PATH, levels=(3, 4, 5))
    print(f"      Loaded {len(vocab_pool)} Level 3-5 entries from PDF.")

    used_words, recent_phrases, recent_preps = load_recent_history(DAILY_DIR, lookback_days=30)
    wrong_pool = load_wrong_pool(WRONG_POOL_PATH)
    review_picks = select_review_items(wrong_pool, quiz_date)
    review_vocab = review_picks["vocab"]
    review_phrases = review_picks["phrase"]
    review_preps = review_picks["preposition"]

    selected_words = select_vocab_words(vocab_pool, used_words, rng, review_vocab=review_vocab)
    print(
        f"      Selected 20 words (L3={sum(w['level']==3 for w in selected_words)}, "
        f"L4={sum(w['level']==4 for w in selected_words)}, "
        f"L5={sum(w['level']==5 for w in selected_words)}; "
        f"review={len(review_vocab)} vocab, {len(review_phrases)} phrase, {len(review_preps)} prep)."
    )

    batch1_words = selected_words[:10]
    batch2_words = selected_words[10:]

    print("[2/4] Generating Batch 1 (10 vocabulary questions)...")
    q_batch1, engine1 = generate_batch_with_retry(
        build_vocab_batch_prompt(batch1_words),
        expected_categories=["vocab"] * 10,
        expected_vocab_words=batch1_words,
        engine_pref=args.engine,
        rng=rng,
    )

    print("[3/4] Generating Batch 2 (10 vocabulary + 3 phrase + 2 preposition questions)...")
    q_batch2, engine2 = generate_batch_with_retry(
        build_mixed_batch_prompt(
            batch2_words,
            recent_phrases,
            recent_preps,
            review_phrases=review_phrases,
            review_preps=review_preps,
        ),
        expected_categories=(["vocab"] * 10) + (["phrase"] * 3) + (["preposition"] * 2),
        expected_vocab_words=batch2_words,
        engine_pref=args.engine,
        rng=rng,
        expected_phrase_reviews=review_phrases,
        expected_prep_reviews=review_preps,
    )

    all_questions = q_batch1 + q_batch2
    for idx, q in enumerate(all_questions, start=1):
        q["id"] = idx

    quiz_payload = {
        "date": quiz_date,
        "title": f"每日英文 25 題特訓｜{quiz_date}",
        "generatedAt": dt.datetime.now(TAIPEI_TZ).isoformat(timespec="seconds"),
        "engine": engine1 if engine1 == engine2 else f"{engine1} / {engine2}",
        "source": "大學入學考試中心《高中英文參考詞彙表（111學年度起適用）》Level 3–5",
        "summary": {
            "total": len(all_questions),
            "vocab": sum(1 for q in all_questions if q["category"] == "vocab"),
            "phrase": sum(1 for q in all_questions if q["category"] == "phrase"),
            "preposition": sum(1 for q in all_questions if q["category"] == "preposition"),
            "review": sum(1 for q in all_questions if q.get("isReview")),
        },
        "questions": all_questions,
    }

    print(f"[4/4] Writing {out_path} and updating manifest...")
    out_path.write_text(json.dumps(quiz_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rebuild_manifest(DAILY_DIR, MANIFEST_PATH)

    # Record lastQuizDate on picked review items so large pools rotate fairly day by day
    picked_keys = {it.get("key") for cat_list in review_picks.values() for it in cat_list if it.get("key")}
    if picked_keys:
        for it in wrong_pool.get("items", []):
            if it.get("key") in picked_keys:
                it["lastQuizDate"] = quiz_date
        save_wrong_pool(wrong_pool, WRONG_POOL_PATH)

    print(f"Done! Generated 25 questions ({quiz_payload['summary']['review']} review) for {quiz_date} using {quiz_payload['engine']}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
