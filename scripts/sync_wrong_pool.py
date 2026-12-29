#!/usr/bin/env python3
"""
Wrong-Question Pool Manager & GitHub Issue Sync Script.

Rules:
- Wrong answers (or manually pinned items) enter `items` with `correctCount = 0`.
  If an item is already in `items` and missed again, `correctCount` resets to `0`.
- Answering a wrong-pool item correctly increments `correctCount` by 1 (idempotent per quizDate).
- Once `correctCount >= 2`, the item automatically graduates out of `items` into `graduated`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
WRONG_POOL_PATH = REPO_ROOT / "english" / "daily" / "wrong_pool.json"
TAIPEI_TZ = dt.timezone(dt.timedelta(hours=8))

DEFAULT_DAILY_MAX = {"vocab": 5, "phrase": 2, "preposition": 1}
GRADUATE_AFTER_CORRECT = 2


def make_item_key(category: str, target: str) -> str:
    return f"{category.strip().lower()}:{target.strip().lower()}"


def default_pool() -> dict[str, Any]:
    return {
        "version": 1,
        "updatedAt": dt.datetime.now(TAIPEI_TZ).isoformat(timespec="seconds"),
        "rules": {
            "graduateAfterCorrect": GRADUATE_AFTER_CORRECT,
            "dailyMax": dict(DEFAULT_DAILY_MAX),
        },
        "items": [],
        "graduated": [],
    }


def load_wrong_pool(path: Path = WRONG_POOL_PATH) -> dict[str, Any]:
    if not path.exists():
        return default_pool()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return default_pool()
        data.setdefault("version", 1)
        data.setdefault("rules", {"graduateAfterCorrect": GRADUATE_AFTER_CORRECT, "dailyMax": dict(DEFAULT_DAILY_MAX)})
        data.setdefault("items", [])
        data.setdefault("graduated", [])
        return data
    except Exception:
        return default_pool()


def save_wrong_pool(pool: dict[str, Any], path: Path = WRONG_POOL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pool["updatedAt"] = dt.datetime.now(TAIPEI_TZ).isoformat(timespec="seconds")
    path.write_text(json.dumps(pool, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def apply_feedback(pool: dict[str, Any], feedback: dict[str, Any]) -> dict[str, Any]:
    """
    Merge user feedback payload into wrong_pool in-place and return a summary dict.

    Expected feedback format:
    {
      "quizDate": "2026-12-29",
      "wrong": [{"category": "vocab", "target": "eliminate", "pos": "v.", "level": 4}, ...],
      "correct": [{"category": "vocab", "target": "abrupt", "pos": "adj.", "level": 5}, ...]
    }
    """
    quiz_date = str(feedback.get("quizDate") or dt.datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d")).strip()
    grad_threshold = int(pool.get("rules", {}).get("graduateAfterCorrect", GRADUATE_AFTER_CORRECT))

    items_by_key: dict[str, dict[str, Any]] = {}
    for item in pool.get("items", []):
        k = item.get("key") or make_item_key(item.get("category", "vocab"), item.get("target", ""))
        item["key"] = k
        items_by_key[k] = item

    grad_by_key: dict[str, dict[str, Any]] = {}
    for item in pool.get("graduated", []):
        k = item.get("key") or make_item_key(item.get("category", "vocab"), item.get("target", ""))
        item["key"] = k
        grad_by_key[k] = item

    added: list[str] = []
    reset_items: list[str] = []
    progressed: list[str] = []
    graduated_now: list[str] = []

    # 1. Process wrong / manually pinned items
    wrong_keys_this_sync: set[str] = set()
    for raw in feedback.get("wrong", []) or []:
        cat = str(raw.get("category", "")).strip().lower()
        target = str(raw.get("target", "")).strip()
        if cat not in ("vocab", "phrase", "preposition") or not target:
            continue
        key = make_item_key(cat, target)
        wrong_keys_this_sync.add(key)

        pos = str(raw.get("pos") or "").strip()
        level = raw.get("level")
        if cat != "vocab":
            level = None

        if key in items_by_key:
            existing = items_by_key[key]
            if existing.get("lastWrongDate") != quiz_date:
                existing["wrongCount"] = int(existing.get("wrongCount", 1)) + 1
                existing["lastWrongDate"] = quiz_date
            if existing.get("correctCount", 0) > 0:
                reset_items.append(target)
            existing["correctCount"] = 0
            if pos and not existing.get("pos"):
                existing["pos"] = pos
            if level is not None and existing.get("level") is None:
                existing["level"] = level
        else:
            prev_wrong = 0
            if key in grad_by_key:
                prev_wrong = int(grad_by_key[key].get("wrongCount", 0))
                del grad_by_key[key]
            items_by_key[key] = {
                "key": key,
                "category": cat,
                "target": target,
                "pos": pos,
                "level": level,
                "wrongCount": prev_wrong + 1,
                "correctCount": 0,
                "addedDate": quiz_date,
                "lastWrongDate": quiz_date,
                "lastCorrectDate": None,
                "lastQuizDate": quiz_date,
            }
            added.append(target)

    # 2. Process correct answers (only affects items currently in wrong pool)
    for raw in feedback.get("correct", []) or []:
        cat = str(raw.get("category", "")).strip().lower()
        target = str(raw.get("target", "")).strip()
        if cat not in ("vocab", "phrase", "preposition") or not target:
            continue
        key = make_item_key(cat, target)
        if key in wrong_keys_this_sync or key not in items_by_key:
            continue

        existing = items_by_key[key]
        if existing.get("lastCorrectDate") == quiz_date:
            # Idempotent: already counted for this quiz date
            continue

        existing["correctCount"] = int(existing.get("correctCount", 0)) + 1
        existing["lastCorrectDate"] = quiz_date

        if existing["correctCount"] >= grad_threshold:
            grad_entry = {
                "key": key,
                "category": existing["category"],
                "target": existing["target"],
                "pos": existing.get("pos", ""),
                "level": existing.get("level"),
                "wrongCount": existing.get("wrongCount", 1),
                "correctCount": existing["correctCount"],
                "addedDate": existing.get("addedDate", quiz_date),
                "graduatedDate": quiz_date,
            }
            grad_by_key[key] = grad_entry
            del items_by_key[key]
            graduated_now.append(existing["target"])
        else:
            progressed.append(f"{existing['target']} ({existing['correctCount']}/{grad_threshold})")

    pool["items"] = sorted(
        items_by_key.values(),
        key=lambda x: (x.get("category", ""), x.get("addedDate", ""), x.get("target", "").lower()),
    )
    pool["graduated"] = sorted(
        grad_by_key.values(),
        key=lambda x: x.get("graduatedDate", ""),
        reverse=True,
    )

    return {
        "quizDate": quiz_date,
        "added": added,
        "reset": reset_items,
        "progressed": progressed,
        "graduated": graduated_now,
        "activeTotal": len(pool["items"]),
        "graduatedTotal": len(pool["graduated"]),
    }


def extract_json_from_issue_body(body: str) -> dict[str, Any]:
    """Extract JSON payload from a GitHub Issue body (fenced ```json block or raw JSON)."""
    text = (body or "").strip()
    fence_match = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text)
    if fence_match:
        return json.loads(fence_match.group(1))
    brace_match = re.search(r"(\{[\s\S]*\})", text)
    if brace_match:
        return json.loads(brace_match.group(1))
    raise ValueError("No valid JSON payload found in issue body.")


def format_summary_markdown(summary: dict[str, Any]) -> str:
    lines = [
        f"### ✅ 錯題池已自動同步（測驗日期：`{summary['quizDate']}`）",
        "",
        f"- 🆕 **新加入錯題池**：{len(summary['added'])} 題"
        + (f"（{', '.join(summary['added'])}）" if summary["added"] else ""),
        f"- 🔁 **再次答錯重設進度**：{len(summary['reset'])} 題"
        + (f"（{', '.join(summary['reset'])}）" if summary["reset"] else ""),
        f"- 📈 **錯題答對進度 +1**：{len(summary['progressed'])} 題"
        + (f"（{', '.join(summary['progressed'])}）" if summary["progressed"] else ""),
        f"- 🎉 **答對滿 2 次畢業移出**：{len(summary['graduated'])} 題"
        + (f"（{', '.join(summary['graduated'])}）" if summary["graduated"] else ""),
        "",
        f"目前錯題池共有 **{summary['activeTotal']}** 題待複習，累計已征服 **{summary['graduatedTotal']}** 題。明天早上 06:00 的 25 題測驗將自動安排複習！",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync user feedback into english/daily/wrong_pool.json")
    parser.add_argument("--issue-body-env", help="Environment variable name containing GitHub Issue body")
    parser.add_argument("--payload-file", help="Path to a JSON feedback file")
    parser.add_argument("--comment-out", help="Optional path to write Markdown summary comment")
    args = parser.parse_args()

    if args.issue_body_env:
        raw_body = os.environ.get(args.issue_body_env, "")
        feedback = extract_json_from_issue_body(raw_body)
    elif args.payload_file:
        feedback = json.loads(Path(args.payload_file).read_text(encoding="utf-8"))
    else:
        feedback = json.loads(sys.stdin.read())

    pool = load_wrong_pool(WRONG_POOL_PATH)
    summary = apply_feedback(pool, feedback)
    save_wrong_pool(pool, WRONG_POOL_PATH)

    md = format_summary_markdown(summary)
    print(md)
    if args.comment_out:
        Path(args.comment_out).write_text(md + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
