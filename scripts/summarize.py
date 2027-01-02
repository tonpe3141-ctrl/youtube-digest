#!/usr/bin/env python3
"""Fetch new videos (last N hours) from watched YouTube channels via RSS
and summarize them in parallel via Gemini Interactions API.

Features:
- Zero third-party dependencies (Python 3.10+ standard library only)
- Transcript-first summarization with fast fallback to audio (and low-res video)
- Multi-tier model fallback on daily quotas, 5xx errors, or timeouts
- Token usage tracking per video and per run (logged and saved in meta.json)
- Automatically skips YouTube Shorts (/shorts/)
- Soft time budget (default: 35 minutes) so completed summaries are always saved
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHANNELS_PATH = ROOT / "channels.json"
FEED_PATH = ROOT / "feed.json"
META_PATH = ROOT / "meta.json"
ARCHIVE_DIR = ROOT / "archive"
ARCHIVE_INDEX_PATH = ARCHIVE_DIR / "index.json"
DEFAULT_KEEP_DAYS = 30
MONTH_FILE_RE = re.compile(r"^\d{4}-\d{2}$")

JST = dt.timezone(dt.timedelta(hours=9))
UTC = dt.timezone.utc

ATOM_NS = "{http://www.w3.org/2005/Atom}"
YT_NS = "{http://www.youtube.com/xml/schemas/2015}"
MEDIA_NS = "{http://search.yahoo.com/mrss/}"

GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1/interactions"
DEFAULT_MODEL = "gemini-helium"
FALLBACK_MODELS = [
    "gemini-helium",
    "gemini-3.6-flash",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]
DEFAULT_THINKING_LEVEL = "auto"
MODEL_THINKING_LEVELS: dict[str, str] = {
    "gemini-helium": "low",
    "gemini-4-hydrogen": "low",
    "gemini-3.8-flash": "low",
    "gemini-3.6-flash": "minimal",
    "gemini-3.5-flash-lite": "minimal",
    "gemini-3.1-flash-lite": "minimal",
}
AUDIO_DIRECT_DEFAULT_MODEL = "gemini-3.6-flash"
DEFAULT_MAX_AUDIO_MINUTES = 90
DEFAULT_FAST_AUDIO_HOURS = 12.0
DEFAULT_FRESH_TRANSCRIPT_TIMEOUT = 25
LIVE_OR_MARATHON_RE = re.compile(
    r"生配信|ライブ配信|イッキ見|一気見|傑作選|ノーカット|総集編|カウントダウン",
    re.IGNORECASE,
)
ISO8601_DURATION_RE = re.compile(
    r"^P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?$"
)
SUMMARY_HEAD_RE = re.compile(r"(?:^|\n)(\*\*要は\*\*[:：]?)", re.MULTILINE)
DEFAULT_TRANSCRIPT_TIMEOUT = 40
DEFAULT_AUDIO_TIMEOUT = 120
MODEL_FAIL_THRESHOLD = 3
MODEL_FAIL_WINDOW_SIZE = 6
MODEL_FAIL_WINDOW_THRESHOLD = 4
MODEL_COOLDOWN_SEC = 600.0
TRANSCRIPT_TIMEOUT_THRESHOLD = 3
AUDIO_TOKENS_PER_SEC_BY_PREFIX: tuple[tuple[str, int], ...] = (
    ("gemini-3.", 25),
)
DEFAULT_AUDIO_TOKENS_PER_SEC = 32
AUDIO_CLIP_DETECT_RATIO = 0.98


def _audio_tokens_per_sec(model_name: str) -> int:
    name = (model_name or "").strip().lower()
    for prefix, rate in AUDIO_TOKENS_PER_SEC_BY_PREFIX:
        if name.startswith(prefix):
            return rate
    return DEFAULT_AUDIO_TOKENS_PER_SEC

SUMMARY_PROMPT = """\
このYouTube動画の内容を日本語でわかりやすく要約してください。
以下のMarkdown形式で簡潔かつ具体的に出力してください（余計な前置きは不要です）：

**要は**: 動画全体の結論・主張を2〜3文でまとめる。

**主なポイント**
- [MM:SS] トピックや具体的な数字・固有名詞・主張を箇条書きでまとめる（タイムスタンプが分かる場合は各箇条書きの先頭に [MM:SS] 形式で付ける。音声や字幕にタイムスタンプ情報が無い場合は無理に [00:00] を付けず省略してよい）

**実践・メモ**
- 視聴者が活かせるポイントや注意点を1〜3点にまとめる
"""


def _resolve_thinking_level(model_name: str, requested: str) -> str:
    req = (requested or "").strip().lower()
    if req in ("", "none", "off"):
        return ""
    if req == "auto":
        return MODEL_THINKING_LEVELS.get(model_name, "low")
    return req


def build_summary_prompt(title: str = "", channel: str = "", published: str = "") -> str:
    meta_lines: list[str] = []
    if channel.strip():
        meta_lines.append(f"- チャンネル: {channel.strip()}")
    if title.strip():
        meta_lines.append(f"- タイトル: {title.strip()}")
    if published.strip():
        meta_lines.append(f"- 公開日: {published.strip()}")
    if not meta_lines:
        return SUMMARY_PROMPT
    return (
        "動画情報:\n"
        + "\n".join(meta_lines)
        + "\n※音声や字幕の認識に固有名詞・人名・銘柄名などの誤りがある場合は、"
        "動画タイトルや文脈から自然な表記に補正し、年号・時期は公開日を基準に要約してください。\n\n"
        + SUMMARY_PROMPT
    )


def clean_summary_text(text: str) -> str:
    cleaned = (text or "").strip()
    m = SUMMARY_HEAD_RE.search(cleaned)
    if m and m.start(1) > 0:
        prefix = cleaned[: m.start(1)].strip()
        if (
            len(prefix) <= 160
            and len(prefix.splitlines()) <= 4
            and not re.search(r"^\s*(?:[-*]\s|•)", prefix, re.MULTILINE)
        ):
            return cleaned[m.start(1) :].strip()
    return cleaned

class TimeBudgetExceeded(Exception):
    """Raised when the soft time budget deadline is reached during summarization."""


print_lock = threading.Lock()
exhausted_models: set[str] = set()
exhausted_lock = threading.Lock()
model_consec_failures: dict[str, int] = {}
model_recent_outcomes: dict[str, list[bool]] = {}
model_cooldown_until: dict[str, float] = {}
model_transcript_consec_timeouts: dict[str, int] = {}
model_transcript_cooldown_until: dict[str, float] = {}
model_request_counts: dict[str, int] = {}
model_failure_counts: dict[str, int] = {}


def reset_model_runtime_state() -> None:
    with exhausted_lock:
        exhausted_models.clear()
        model_consec_failures.clear()
        model_recent_outcomes.clear()
        model_cooldown_until.clear()
        model_transcript_consec_timeouts.clear()
        model_transcript_cooldown_until.clear()
        model_request_counts.clear()
        model_failure_counts.clear()


def _is_model_unavailable(model_name: str, now_mono: float | None = None) -> tuple[bool, str]:
    now = time.monotonic() if now_mono is None else now_mono
    with exhausted_lock:
        if model_name in exhausted_models:
            return True, "daily_quota"
        until = model_cooldown_until.get(model_name)
        if until is not None:
            if now < until:
                return True, "cooldown"
            model_cooldown_until.pop(model_name, None)
            model_consec_failures[model_name] = 0
            model_recent_outcomes.pop(model_name, None)
        return False, ""


def _is_model_transcript_unavailable(model_name: str, now_mono: float | None = None) -> bool:
    now = time.monotonic() if now_mono is None else now_mono
    with exhausted_lock:
        until = model_transcript_cooldown_until.get(model_name)
        if until is not None:
            if now < until:
                return True
            model_transcript_cooldown_until.pop(model_name, None)
            model_transcript_consec_timeouts[model_name] = 0
        return False


def _record_model_request(model_name: str) -> None:
    with exhausted_lock:
        model_request_counts[model_name] = model_request_counts.get(model_name, 0) + 1


def _record_model_success(model_name: str, mode_name: str = "") -> None:
    with exhausted_lock:
        model_consec_failures[model_name] = 0
        model_cooldown_until.pop(model_name, None)
        outcomes = model_recent_outcomes.setdefault(model_name, [])
        outcomes.append(True)
        if len(outcomes) > MODEL_FAIL_WINDOW_SIZE:
            del outcomes[: len(outcomes) - MODEL_FAIL_WINDOW_SIZE]
        if mode_name == "transcript":
            model_transcript_consec_timeouts[model_name] = 0
            model_transcript_cooldown_until.pop(model_name, None)


def _record_model_failure(model_name: str, count_for_circuit: bool = False) -> tuple[bool, str]:
    now = time.monotonic()
    with exhausted_lock:
        model_failure_counts[model_name] = model_failure_counts.get(model_name, 0) + 1
        if not count_for_circuit:
            return False, ""
        if now < model_cooldown_until.get(model_name, 0.0):
            return False, ""
        cnt = model_consec_failures.get(model_name, 0) + 1
        outcomes = model_recent_outcomes.setdefault(model_name, [])
        outcomes.append(False)
        if len(outcomes) > MODEL_FAIL_WINDOW_SIZE:
            del outcomes[: len(outcomes) - MODEL_FAIL_WINDOW_SIZE]
        recent_fails = sum(1 for ok in outcomes if not ok)
        if cnt >= MODEL_FAIL_THRESHOLD:
            model_cooldown_until[model_name] = now + MODEL_COOLDOWN_SEC
            model_consec_failures[model_name] = 0
            model_recent_outcomes.pop(model_name, None)
            return True, f"{MODEL_FAIL_THRESHOLD} consecutive failures"
        if len(outcomes) >= MODEL_FAIL_WINDOW_THRESHOLD and recent_fails >= MODEL_FAIL_WINDOW_THRESHOLD:
            model_cooldown_until[model_name] = now + MODEL_COOLDOWN_SEC
            model_consec_failures[model_name] = 0
            model_recent_outcomes.pop(model_name, None)
            return True, f"{recent_fails}/{len(outcomes)} recent failures"
        model_consec_failures[model_name] = cnt
        return False, ""


def _record_transcript_timeout(model_name: str) -> tuple[bool, bool]:
    now = time.monotonic()
    with exhausted_lock:
        if now < model_transcript_cooldown_until.get(model_name, 0.0):
            return False, True
        cnt = model_transcript_consec_timeouts.get(model_name, 0) + 1
        if cnt >= TRANSCRIPT_TIMEOUT_THRESHOLD:
            model_transcript_cooldown_until[model_name] = now + MODEL_COOLDOWN_SEC
            model_transcript_consec_timeouts[model_name] = 0
            return True, True
        model_transcript_consec_timeouts[model_name] = cnt
        return False, False


def _snapshot_model_counters() -> tuple[dict[str, int], dict[str, int]]:
    with exhausted_lock:
        return dict(model_request_counts), dict(model_failure_counts)


def _has_other_available_model(
    remaining_models: list[str],
    now_mono: float | None = None,
    for_transcript: bool = False,
) -> bool:
    now = time.monotonic() if now_mono is None else now_mono
    for m in remaining_models:
        unavail, _ = _is_model_unavailable(m, now_mono=now)
        if unavail:
            continue
        if for_transcript and _is_model_transcript_unavailable(m, now_mono=now):
            continue
        return True
    return False


def log(msg: str) -> None:
    with print_lock:
        print(msg, flush=True)


def load_json(path: Path, default: dict) -> dict:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    tmp.replace(path)


def extract_pub_date(video: dict) -> str:
    raw = (video.get("published") or "")[:10]
    if len(raw) != 10:
        return ""
    try:
        dt.date.fromisoformat(raw)
    except ValueError:
        return ""
    return raw


def collect_archive_ids(min_month: str) -> set[str]:
    ids: set[str] = set()
    if not ARCHIVE_DIR.exists():
        return ids
    for path in ARCHIVE_DIR.glob("*.json"):
        if not MONTH_FILE_RE.match(path.stem):
            continue
        if min_month and path.stem < min_month:
            continue
        try:
            data = load_json(path, {"videos": []})
        except Exception as e:
            log(f"[WARN] Failed reading archive {path.name}: {e}")
            continue
        for v in data.get("videos", []):
            vid = v.get("id")
            if vid:
                ids.add(vid)
    return ids


def rebuild_archive_index(now_iso: str, keep_days: int) -> dict:
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    months: list[dict] = []
    for path in sorted(ARCHIVE_DIR.glob("*.json"), reverse=True):
        if not MONTH_FILE_RE.match(path.stem):
            continue
        data = load_json(path, {"videos": []})
        vids = data.get("videos", [])
        dates = [d for d in (extract_pub_date(v) for v in vids) if d]
        months.append(
            {
                "month": path.stem,
                "count": len(vids),
                "file": f"archive/{path.stem}.json",
                "from": min(dates) if dates else "",
                "to": max(dates) if dates else "",
            }
        )
    months.sort(key=lambda m: m["month"], reverse=True)
    index_data = {
        "updatedAt": now_iso,
        "keepDays": keep_days,
        "months": months,
    }
    save_json(ARCHIVE_INDEX_PATH, index_data)
    return index_data


def _enrich_video_meta(video: dict, ch_by_name: dict[str, dict]) -> dict:
    item = dict(video)
    if item.get("channelId") and item.get("category"):
        return item
    ch_name = (item.get("channel") or "").strip()
    ch = ch_by_name.get(ch_name)
    if ch:
        if not item.get("channelId") and ch.get("id"):
            item["channelId"] = ch["id"].strip()
        if not item.get("category"):
            item["category"] = (ch.get("category") or "未分類").strip() or "未分類"
    return item


def archive_old_videos(
    videos: list[dict],
    keep_days: int,
    now_jst: dt.datetime,
    ch_by_name: dict[str, dict],
    dry_run: bool = False,
) -> tuple[list[dict], int, dict]:
    now_iso = now_jst.isoformat(timespec="seconds")
    default_index = {"updatedAt": None, "keepDays": keep_days, "months": []}

    if keep_days <= 0:
        if not dry_run and not ARCHIVE_INDEX_PATH.exists():
            return videos, 0, rebuild_archive_index(now_iso, keep_days)
        existing_idx = load_json(ARCHIVE_INDEX_PATH, default_index) if ARCHIVE_INDEX_PATH.exists() else default_index
        return videos, 0, existing_idx

    cutoff_date = (now_jst.date() - dt.timedelta(days=keep_days)).strftime("%Y-%m-%d")
    recent: list[dict] = []
    by_month: dict[str, list[dict]] = {}
    for v in videos:
        pub_date = extract_pub_date(v)
        if not pub_date or pub_date >= cutoff_date:
            recent.append(v)
        else:
            month = pub_date[:7]
            by_month.setdefault(month, []).append(_enrich_video_meta(v, ch_by_name))

    moved_count = sum(len(items) for items in by_month.values())
    if dry_run:
        existing_idx = load_json(ARCHIVE_INDEX_PATH, default_index) if ARCHIVE_INDEX_PATH.exists() else default_index
        return recent, moved_count, existing_idx

    if by_month:
        ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
        for month, items in sorted(by_month.items()):
            month_path = ARCHIVE_DIR / f"{month}.json"
            existing_month = load_json(month_path, {"month": month, "videos": []})
            merged_by_id: dict[str, dict] = {}
            no_id: list[dict] = []
            for v in items + existing_month.get("videos", []):
                vid = v.get("id")
                if vid:
                    if vid not in merged_by_id:
                        merged_by_id[vid] = v
                else:
                    no_id.append(v)
            merged_vids = list(merged_by_id.values()) + no_id
            merged_vids.sort(key=lambda v: v.get("published", ""), reverse=True)
            save_json(
                month_path,
                {
                    "month": month,
                    "updatedAt": now_iso,
                    "videos": merged_vids,
                },
            )
            log(f"[archive] Moved {len(items)} video(s) into archive/{month}.json (total {len(merged_vids)})")
        index_data = rebuild_archive_index(now_iso, keep_days)
    elif not ARCHIVE_INDEX_PATH.exists():
        index_data = rebuild_archive_index(now_iso, keep_days)
    else:
        index_data = load_json(ARCHIVE_INDEX_PATH, default_index)

    return recent, moved_count, index_data


def parse_iso8601_duration(raw: str) -> int | None:
    m = ISO8601_DURATION_RE.match((raw or "").strip())
    if not m or all(g is None for g in m.groups()):
        return None
    days, hours, mins, secs = (int(g or 0) for g in m.groups())
    return days * 86400 + hours * 3600 + mins * 60 + secs


def extract_max_timestamp_sec(description: str) -> int:
    text = description or ""
    # Only accept line-leading chapter lists starting near 0:00 (avoids clock times
    # like "20:00生配信" and marathon PBs like "100km 2026年 10:53:07").
    line_secs: list[int] = []
    for line in text.splitlines():
        m = re.match(r"^\s*\[?(\d{1,2}):([0-5]\d)(?::([0-5]\d))?\]?(?:\s|[-–—]|$)", line)
        if not m:
            continue
        a, b, c = int(m.group(1)), int(m.group(2)), m.group(3)
        sec = (a * 3600 + b * 60 + int(c)) if c is not None else (a * 60 + b)
        if 0 <= sec <= 12 * 3600:
            line_secs.append(sec)
    if len(line_secs) >= 3 and min(line_secs) <= 60:
        return max(line_secs)
    return 0


def fetch_channel_rss(channel_id: str, timeout: int = 15) -> list[dict]:
    """Fetch recent uploads from YouTube public RSS feed for a channel."""
    url = f"https://www.youtube.com/feeds/videos.xml?channel_id={channel_id}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "youtube-digest-bot/1.0"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        xml_bytes = resp.read()

    root = ET.fromstring(xml_bytes)
    entries: list[dict] = []
    for entry in root.findall(f"{ATOM_NS}entry"):
        vid_el = entry.find(f"{YT_NS}videoId")
        title_el = entry.find(f"{ATOM_NS}title")
        pub_el = entry.find(f"{ATOM_NS}published")
        author_el = entry.find(f"{ATOM_NS}author/{ATOM_NS}name")
        link_el = entry.find(f"{ATOM_NS}link")
        if vid_el is None or pub_el is None or not vid_el.text or not pub_el.text:
            continue

        href = (link_el.attrib.get("href", "") if link_el is not None else "").lower()
        is_short = "/shorts/" in href

        pub_raw = pub_el.text.strip()
        try:
            pub_dt = dt.datetime.fromisoformat(pub_raw.replace("Z", "+00:00"))
        except ValueError:
            continue

        views: int | None = None
        stat_el = entry.find(f"{MEDIA_NS}group/{MEDIA_NS}community/{MEDIA_NS}statistics")
        if stat_el is not None and "views" in stat_el.attrib:
            try:
                views = int(stat_el.attrib["views"])
            except ValueError:
                views = None
        desc_el = entry.find(f"{MEDIA_NS}group/{MEDIA_NS}description")
        description = (desc_el.text or "") if desc_el is not None else ""
        desc_max_sec = extract_max_timestamp_sec(description)

        entries.append(
            {
                "id": vid_el.text.strip(),
                "title": (title_el.text or "").strip() if title_el is not None else "",
                "channel": (author_el.text or "").strip() if author_el is not None else "",
                "published_dt": pub_dt,
                "is_short": is_short,
                "views": views,
                "desc_max_sec": desc_max_sec,
            }
        )
    return entries


def check_video_oembed(video_id: str, timeout: int = 8) -> tuple[bool, str]:
    target = urllib.parse.quote(f"https://www.youtube.com/watch?v={video_id}", safe="")
    url = f"https://www.youtube.com/oembed?url={target}&format=json"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "youtube-digest-bot/1.0"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                if isinstance(data, dict) and not (data.get("title") or "").strip():
                    return False, "oembed_empty_title"
            return True, ""
    except urllib.error.HTTPError as e:
        if e.code in (401, 403, 404):
            return False, f"oembed_http_{e.code}"
        return True, ""
    except Exception:
        return True, ""


def fetch_youtube_api_metadata(
    video_ids: list[str], api_key: str, timeout: int = 15
) -> dict[str, dict]:
    if not api_key or not video_ids:
        return {}
    result: dict[str, dict] = {}
    for i in range(0, len(video_ids), 50):
        chunk = video_ids[i : i + 50]
        params = urllib.parse.urlencode(
            {
                "part": "contentDetails,status,snippet",
                "id": ",".join(chunk),
                "key": api_key,
            }
        )
        url = f"https://www.googleapis.com/youtube/v3/videos?{params}"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "youtube-digest-bot/1.0"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception as e:
            err_msg = str(e).replace(api_key, "***")
            log(f"[WARN] YouTube Data API metadata fetch failed: {err_msg}")
            continue
        for item in data.get("items") or []:
            vid = item.get("id")
            if not vid:
                continue
            cd = item.get("contentDetails") or {}
            st = item.get("status") or {}
            sn = item.get("snippet") or {}
            cap_raw = cd.get("caption")
            has_caption = True if cap_raw == "true" else (False if cap_raw == "false" else None)
            result[vid] = {
                "duration_sec": parse_iso8601_duration(cd.get("duration") or ""),
                "has_caption": has_caption,
                "privacy_status": (st.get("privacyStatus") or "").lower(),
                "live_status": (sn.get("liveBroadcastContent") or "").lower(),
            }
    return result


def precheck_candidates(
    candidates: list[dict], youtube_api_key: str = ""
) -> tuple[list[dict], list[dict]]:
    if not candidates:
        return [], []
    api_meta: dict[str, dict] = {}
    if youtube_api_key:
        api_meta = fetch_youtube_api_metadata([c["id"] for c in candidates], youtube_api_key)

    skip_reasons: dict[str, str] = {}
    oembed_targets: list[str] = []
    for c in candidates:
        vid = c["id"]
        meta = api_meta.get(vid)
        if meta is not None:
            c["duration_sec"] = meta.get("duration_sec")
            c["has_caption"] = meta.get("has_caption")
            live_status = meta.get("live_status") or ""
            privacy_status = meta.get("privacy_status") or ""
            if live_status in ("upcoming", "live") or (
                privacy_status and privacy_status != "public"
            ):
                skip_reasons[vid] = f"yt_api_{live_status or privacy_status}"
        elif c.get("views") == 0 or c.get("views") is None:
            oembed_targets.append(vid)

    if oembed_targets:
        def _probe(vid: str) -> tuple[str, bool, str]:
            ok, reason = check_video_oembed(vid)
            return vid, ok, reason

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            for vid, ok, reason in pool.map(_probe, oembed_targets):
                if not ok:
                    skip_reasons[vid] = reason

    runnable: list[dict] = []
    pre_skipped: list[dict] = []
    for c in candidates:
        reason = skip_reasons.get(c["id"])
        if reason:
            item = dict(c)
            item["skip_reason"] = reason
            pre_skipped.append(item)
            log(f"  [pre-skip] {c['id']} ({reason}): {c['title']}")
        else:
            runnable.append(c)
    return runnable, pre_skipped


def _short_err(err_body: str, limit: int = 180) -> str:
    msg = err_body
    try:
        parsed = json.loads(err_body)
        if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
            msg = str(parsed["error"].get("message") or err_body)
    except Exception:
        pass
    msg = re.sub(r"\s+", " ", msg).strip()
    return msg[:limit]


def _is_daily_quota_error(err_body: str) -> bool:
    low = err_body.lower()
    if any(k in low for k in ("per minute", "tokens per minute", "requests per minute", "tpm", "rpm")):
        return False
    return any(
        k in low
        for k in ("per day", "requests per day", "rpd", "daily", "limit: 0", "not available on free tier")
    )


def _extract_retry_delay(err: urllib.error.HTTPError, err_body: str) -> float | None:
    hdr = err.headers.get("Retry-After") if err.headers else None
    if hdr:
        try:
            return float(hdr.strip())
        except ValueError:
            pass
    m = re.search(r"retry in\s+(\d+(?:\.\d+)?)\s*s", err_body, re.IGNORECASE)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass
    return None


def _is_token_limit_error(err_body: str) -> bool:
    low = err_body.lower()
    return "exceeds the maximum number of tokens" in low or ("token" in low and "maximum" in low)


def should_skip_already_done(meta: dict, now_jst: dt.datetime, after_hour: int = 6) -> tuple[bool, str]:
    last_raw = meta.get("lastRun")
    if not last_raw or not isinstance(last_raw, str):
        return False, ""
    try:
        last_dt = dt.datetime.fromisoformat(last_raw.replace("Z", "+00:00"))
    except ValueError:
        return False, ""
    if last_dt.tzinfo is None:
        last_dt = last_dt.replace(tzinfo=JST)
    last_jst = last_dt.astimezone(JST)
    if last_jst.date() != now_jst.date() or last_jst.hour < after_hour:
        return False, ""
    found = int(meta.get("lastFound") or 0)
    added = int(meta.get("lastAdded") or 0)
    errs = int(meta.get("lastErrors") or 0)
    raw_deferred = meta.get("lastDeferred")
    if raw_deferred is not None:
        deferred = int(raw_deferred)
    else:
        deferred = max(0, found - added - errs)
    if deferred > 0:
        return False, ""
    if found > 0 and added == 0 and errs > 0:
        return False, ""
    return True, f"already completed at {last_raw} (added={added}, deferred={deferred}, errors={errs})"


def _is_timeout_error(exc: Exception) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    if isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, TimeoutError):
        return True
    return "timed out" in str(exc).lower()


def aggregate_run_usage(
    records: list[dict],
    requests_by_model: dict[str, int] | None = None,
    failures_by_model: dict[str, int] | None = None,
) -> dict:
    total_in = 0
    total_thought = 0
    total_out = 0
    total_tool_use = 0
    total_all = 0
    audio_clipped = 0
    by_model: dict[str, int] = {}
    by_mode: dict[str, int] = {}
    for rec in records:
        u = rec.get("usage") or {}
        total_in += int(u.get("input") or 0)
        total_thought += int(u.get("thought") or 0)
        total_out += int(u.get("output") or 0)
        total_tool_use += int(u.get("tool_use") or 0)
        total_all += int(u.get("total") or 0)
        if rec.get("audioClipped"):
            audio_clipped += 1
        m = str(rec.get("model") or "")
        if m:
            by_model[m] = by_model.get(m, 0) + 1
        mode = str(rec.get("mode") or "")
        if mode:
            by_mode[mode] = by_mode.get(mode, 0) + 1
    result: dict = {
        "inputTokens": total_in,
        "thoughtTokens": total_thought,
        "outputTokens": total_out,
        "toolUseTokens": total_tool_use,
        "totalTokens": total_all,
        "byModel": by_model,
        "byMode": by_mode,
    }
    if audio_clipped > 0:
        result["audioClipped"] = audio_clipped
    if requests_by_model:
        result["requestsByModel"] = dict(requests_by_model)
    if failures_by_model:
        result["failuresByModel"] = dict(failures_by_model)
    return result


def plan_video_strategy(
    cand: dict,
    now_utc: dt.datetime,
    base_model: str,
    transcript_timeout_sec: int,
    max_audio_minutes: int,
    fast_audio_hours: float = DEFAULT_FAST_AUDIO_HOURS,
) -> dict:
    age_hours = max(0.0, (now_utc - cand["published_dt"]).total_seconds() / 3600.0)
    duration_sec = cand.get("duration_sec") or (cand.get("desc_max_sec") or None)
    has_caption = cand.get("has_caption")
    is_live_or_marathon = bool(LIVE_OR_MARATHON_RE.search(cand.get("title") or ""))

    eff_transcript_timeout = transcript_timeout_sec
    if has_caption is False:
        start_mode = "audio"
        reason = "no_caption"
    elif (
        max_audio_minutes > 0
        and duration_sec is not None
        and duration_sec >= max_audio_minutes * 60
    ):
        start_mode = "audio"
        reason = f"long_{duration_sec // 60}m"
    elif is_live_or_marathon and fast_audio_hours > 0 and age_hours < fast_audio_hours:
        start_mode = "audio"
        reason = f"live_or_marathon_{age_hours:.1f}h"
    else:
        start_mode = "transcript"
        reason = ""
        if age_hours < 4.0 or is_live_or_marathon:
            eff_transcript_timeout = min(transcript_timeout_sec, DEFAULT_FRESH_TRANSCRIPT_TIMEOUT)
            reason = f"fast_to_{eff_transcript_timeout}s"

    start_model = base_model
    model_chain: list[str] | None = None
    if (
        start_mode == "audio"
        and base_model == DEFAULT_MODEL
        and AUDIO_DIRECT_DEFAULT_MODEL in FALLBACK_MODELS
    ):
        idx = FALLBACK_MODELS.index(AUDIO_DIRECT_DEFAULT_MODEL)
        start_model = AUDIO_DIRECT_DEFAULT_MODEL
        model_chain = (
            [AUDIO_DIRECT_DEFAULT_MODEL]
            + FALLBACK_MODELS[idx + 1 :]
            + list(reversed(FALLBACK_MODELS[:idx]))
        )

    return {
        "start_mode": start_mode,
        "transcript_timeout": eff_transcript_timeout,
        "model": start_model,
        "model_chain": model_chain,
        "duration_sec": duration_sec,
        "reason": reason,
    }


def summarize_video_with_gemini(
    video_id: str,
    api_key: str,
    model: str = DEFAULT_MODEL,
    title: str = "",
    channel: str = "",
    published: str = "",
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    start_mode: str = "transcript",
    max_audio_minutes: int = DEFAULT_MAX_AUDIO_MINUTES,
    known_duration_sec: int | None = None,
    model_chain_override: list[str] | None = None,
    preserve_primary_on_audio_fallback: bool = True,
    max_rate_retries: int = 3,
    max_transient_retries: int = 1,
    transcript_timeout_sec: int = DEFAULT_TRANSCRIPT_TIMEOUT,
    audio_timeout_sec: int = DEFAULT_AUDIO_TIMEOUT,
    deadline_mono: float | None = None,
) -> dict:
    """Call Gemini Interactions API directly with a public YouTube URL.
    Uses transcript-first mode with fast timeout/400 fallback to audio (optionally
    clipped via end_offset, and low-res video as a last resort), resolves per-model
    thinking_level, preserves primary model quota when falling back to audio,
    retries per-minute 429s, trips a cooldown circuit breaker on consecutive
    transient failures, falls back immediately on 5xx/timeouts when another model
    is healthy, and returns usage.
    """
    model_chain = (
        list(model_chain_override)
        if model_chain_override
        else ([model] + [m for m in FALLBACK_MODELS if m != model])
    )
    yt_url = f"https://www.youtube.com/watch?v={video_id}"
    prompt_text = build_summary_prompt(title=title, channel=channel, published=published)
    audio_processing: dict = {"type": "static", "content_layers": ["audio"]}
    if max_audio_minutes > 0:
        audio_processing["end_offset"] = f"{int(max_audio_minutes * 60)}s"
    video_modes = [
        (
            "transcript",
            {
                "type": "video",
                "uri": yt_url,
                "processing": {"type": "static", "content_layers": ["transcript"]},
            },
            transcript_timeout_sec,
        ),
        (
            "audio",
            {
                "type": "video",
                "uri": yt_url,
                "processing": audio_processing,
            },
            audio_timeout_sec,
        ),
        (
            "low",
            {"type": "video", "uri": yt_url, "resolution": "low"},
            audio_timeout_sec,
        ),
    ]
    mode_idx = 1 if start_mode == "audio" else 0
    transcript_handoffs = 0
    stripped_audio_clip = False
    stripped_res = False
    last_err: Exception | None = None

    def _try_model(current_model: str, remaining_models: list[str]) -> dict | None:
        nonlocal mode_idx, transcript_handoffs, stripped_audio_clip, stripped_res, last_err
        if deadline_mono is not None and time.monotonic() >= deadline_mono:
            raise TimeBudgetExceeded("Time budget reached")

        current_thinking = _resolve_thinking_level(current_model, thinking_level)
        rate_attempts = 0
        transient_attempts = 0
        backoff = 5.0
        guard = 0
        max_guard = max_rate_retries + max_transient_retries + 8

        while guard < max_guard:
            if deadline_mono is not None and time.monotonic() >= deadline_mono:
                raise TimeBudgetExceeded("Time budget reached")
            guard += 1
            mode_name, base_part, mode_timeout = video_modes[mode_idx]
            if mode_idx == 1 and stripped_audio_clip:
                video_part = {
                    "type": "video",
                    "uri": yt_url,
                    "processing": {"type": "static", "content_layers": ["audio"]},
                }
            elif mode_idx == 2 and stripped_res:
                video_part = {"type": "video", "uri": yt_url}
            else:
                video_part = base_part
            payload: dict = {
                "model": current_model,
                "input": [
                    video_part,
                    {
                        "type": "text",
                        "text": prompt_text,
                    },
                ],
                "store": False,
            }
            if current_thinking:
                payload["generation_config"] = {"thinking_level": current_thinking}
            data = json.dumps(payload).encode("utf-8")

            req = urllib.request.Request(
                GEMINI_ENDPOINT,
                data=data,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key,
                },
                method="POST",
            )
            _record_model_request(current_model)
            try:
                with urllib.request.urlopen(req, timeout=mode_timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                parts: list[str] = []
                for step in body.get("steps", []):
                    if step.get("type") == "model_output":
                        for item in step.get("content", []):
                            if item.get("type") == "text" and item.get("text"):
                                parts.append(item["text"])
                text = clean_summary_text("\n".join(parts))
                if not text:
                    raise RuntimeError(f"Empty summary returned (status={body.get('status')})")
                _record_model_success(current_model, mode_name=mode_name)
                usage_raw = body.get("usage") or {}
                in_tokens = int(usage_raw.get("total_input_tokens") or 0)
                audio_clipped = False
                if mode_name == "audio" and max_audio_minutes > 0 and not stripped_audio_clip:
                    audio_tps = _audio_tokens_per_sec(current_model)
                    est_cap_tokens = int(max_audio_minutes * 60 * audio_tps * AUDIO_CLIP_DETECT_RATIO)
                    if (
                        known_duration_sec is not None
                        and known_duration_sec > max_audio_minutes * 60 + 60
                    ) or in_tokens >= est_cap_tokens:
                        audio_clipped = True
                        text = (
                            f"{text}\n\n"
                            f"> ※長尺動画のため、冒頭約{max_audio_minutes}分間の音声をもとに要約しています。"
                        )
                return {
                    "summary": text,
                    "model": current_model,
                    "mode": mode_name,
                    "audioClipped": audio_clipped,
                    "usage": {
                        "input": in_tokens,
                        "thought": int(usage_raw.get("total_thought_tokens") or 0),
                        "output": int(usage_raw.get("total_output_tokens") or 0),
                        "tool_use": int(usage_raw.get("total_tool_use_tokens") or 0),
                        "total": int(usage_raw.get("total_tokens") or 0),
                    },
                }
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="replace")
                short = _short_err(err_body)
                last_err = RuntimeError(f"HTTP {e.code} ({current_model}/{mode_name}): {short}")
                if e.code == 400:
                    _record_model_failure(current_model, count_for_circuit=False)
                    if current_thinking and "thinking" in err_body.lower():
                        if current_thinking == "minimal":
                            current_thinking = "low"
                            log(
                                f"  [compact] {video_id} ({current_model}) thinking_level=minimal rejected -> "
                                f"retrying with low..."
                            )
                        else:
                            prev_t = current_thinking
                            current_thinking = ""
                            log(
                                f"  [compact] {video_id} ({current_model}) thinking_level={prev_t} rejected -> "
                                f"retrying without thinking_level..."
                            )
                        continue
                    if mode_idx == 0:
                        mode_idx = 1
                        log(
                            f"  [fallback-mode] {video_id} ({current_model}) transcript unavailable/rejected -> "
                            f"switching to audio..."
                        )
                        continue
                    if mode_idx == 1:
                        if _is_token_limit_error(err_body):
                            raise last_err
                        if max_audio_minutes > 0 and not stripped_audio_clip:
                            stripped_audio_clip = True
                            log(
                                f"  [compact] {video_id} ({current_model}) audio end_offset rejected -> "
                                f"retrying audio without end_offset..."
                            )
                            continue
                        mode_idx = 2
                        log(
                            f"  [fallback-mode] {video_id} ({current_model}) audio unavailable/rejected -> "
                            f"switching to low..."
                        )
                        continue
                    if mode_idx == 2 and not stripped_res and "resolution" in err_body.lower():
                        stripped_res = True
                        log(
                            f"  [compact] {video_id} ({current_model}) resolution rejected -> "
                            f"retrying without resolution..."
                        )
                        continue
                    raise last_err
                if e.code == 429:
                    _record_model_failure(current_model, count_for_circuit=False)
                    if _is_daily_quota_error(err_body):
                        with exhausted_lock:
                            exhausted_models.add(current_model)
                        log(
                            f"  [fallback] {video_id} ({current_model}) hit daily/zero quota ({short}) -> "
                            f"switching model..."
                        )
                        return None
                    rate_attempts += 1
                    retry_after = _extract_retry_delay(e, err_body)
                    wait = min(max((retry_after + 1.5) if retry_after is not None else backoff, 5.0), 65.0)
                    if rate_attempts <= max_rate_retries and (
                        deadline_mono is None or time.monotonic() + wait < deadline_mono
                    ):
                        log(
                            f"  [retry {rate_attempts}/{max_rate_retries}] {video_id} ({current_model}) "
                            f"HTTP 429 rate-limit, waiting {wait:.1f}s..."
                        )
                        time.sleep(wait)
                        backoff = min(backoff * 2.0, 45.0)
                        continue
                    log(f"  [fallback] {video_id} ({current_model}) rate-limited after retries -> trying next model...")
                    return None
                if e.code in (500, 502, 503, 504):
                    opened, open_reason = _record_model_failure(current_model, count_for_circuit=True)
                    if opened:
                        log(
                            f"  [circuit-open] {video_id} ({current_model}) hit {open_reason} "
                            f"(HTTP {e.code}) -> cooling down {int(MODEL_COOLDOWN_SEC)}s"
                        )
                        return None
                    if _has_other_available_model(remaining_models):
                        log(
                            f"  [fallback] {video_id} ({current_model}) HTTP {e.code} -> "
                            f"switching to next model..."
                        )
                        return None
                    transient_attempts += 1
                    if transient_attempts <= max_transient_retries and (
                        deadline_mono is None or time.monotonic() + backoff < deadline_mono
                    ):
                        log(
                            f"  [retry {transient_attempts}/{max_transient_retries}] {video_id} ({current_model}) "
                            f"HTTP {e.code}, waiting {backoff:.1f}s..."
                        )
                        time.sleep(backoff)
                        backoff = min(backoff * 2.0, 45.0)
                        continue
                    log(f"  [fallback] {video_id} ({current_model}) HTTP {e.code} after retries -> trying next model...")
                    return None
                _record_model_failure(current_model, count_for_circuit=False)
                raise last_err
            except Exception as e:
                last_err = e
                if mode_idx == 0 and _is_timeout_error(e):
                    _record_model_failure(current_model, count_for_circuit=False)
                    tr_opened_now, tr_in_cooldown = _record_transcript_timeout(current_model)
                    if (
                        tr_in_cooldown
                        and transcript_handoffs == 0
                        and _has_other_available_model(remaining_models, for_transcript=True)
                    ):
                        transcript_handoffs += 1
                        if tr_opened_now:
                            log(
                                f"  [circuit-open-transcript] {video_id} ({current_model}) hit "
                                f"{TRANSCRIPT_TIMEOUT_THRESHOLD} consecutive transcript timeouts ({mode_timeout}s) -> "
                                f"cooling down transcript {int(MODEL_COOLDOWN_SEC)}s & retrying transcript on next model..."
                            )
                        else:
                            log(
                                f"  [fallback-mode] {video_id} ({current_model}) transcript timed out ({mode_timeout}s, "
                                f"model transcript in cooldown) -> retrying transcript on next model..."
                            )
                        return None
                    if tr_opened_now:
                        log(
                            f"  [circuit-open-transcript] {video_id} ({current_model}) hit "
                            f"{TRANSCRIPT_TIMEOUT_THRESHOLD} consecutive transcript timeouts ({mode_timeout}s) -> "
                            f"cooling down transcript {int(MODEL_COOLDOWN_SEC)}s"
                        )
                    mode_idx = 1
                    if (
                        preserve_primary_on_audio_fallback
                        and current_model == DEFAULT_MODEL
                        and _has_other_available_model(remaining_models)
                    ):
                        log(
                            f"  [fallback-mode] {video_id} ({current_model}) transcript timed out ({mode_timeout}s) -> "
                            f"switching to audio on next model (preserving {current_model} quota)..."
                        )
                        return None
                    log(
                        f"  [fallback-mode] {video_id} ({current_model}) transcript timed out ({mode_timeout}s) -> "
                        f"switching to audio..."
                    )
                    continue
                opened, open_reason = _record_model_failure(current_model, count_for_circuit=True)
                if opened:
                    log(
                        f"  [circuit-open] {video_id} ({current_model}) hit {open_reason} "
                        f"({e}) -> cooling down {int(MODEL_COOLDOWN_SEC)}s"
                    )
                    return None
                if _has_other_available_model(remaining_models):
                    if _is_timeout_error(e):
                        log(
                            f"  [fallback] {video_id} ({current_model}) timed out ({mode_timeout}s) -> "
                            f"switching to next model..."
                        )
                    else:
                        log(
                            f"  [fallback] {video_id} ({current_model}) error ({e}) -> "
                            f"switching to next model..."
                        )
                    return None
                transient_attempts += 1
                if transient_attempts <= max_transient_retries and (
                    deadline_mono is None or time.monotonic() + backoff < deadline_mono
                ):
                    log(
                        f"  [retry {transient_attempts}/{max_transient_retries}] {video_id} ({current_model}) "
                        f"{e}, waiting {backoff:.1f}s..."
                    )
                    time.sleep(backoff)
                    backoff = min(backoff * 2.0, 45.0)
                    continue
                log(f"  [fallback] {video_id} ({current_model}) error ({e}) after retries -> trying next model...")
                return None

        return None

    attempted_any = False
    cooldown_skipped: list[str] = []
    transcript_skipped: list[str] = []
    for idx_m, current_model in enumerate(model_chain):
        unavail, reason = _is_model_unavailable(current_model)
        if unavail:
            if reason == "cooldown":
                cooldown_skipped.append(current_model)
            continue
        remaining_after = model_chain[idx_m + 1 :]
        if mode_idx == 0 and _is_model_transcript_unavailable(current_model):
            if _has_other_available_model(remaining_after, for_transcript=True):
                transcript_skipped.append(current_model)
                continue
            log(
                f"  [fallback-mode] {video_id} ({current_model}) all available models in transcript cooldown -> "
                f"switching to audio..."
            )
            mode_idx = 1
        if deadline_mono is not None and time.monotonic() >= deadline_mono:
            raise TimeBudgetExceeded("Time budget reached")
        attempted_any = True
        res = _try_model(current_model, remaining_after)
        if res is not None:
            return res

    if transcript_skipped:
        mode_idx = max(mode_idx, 1)
        for idx_s, current_model in enumerate(transcript_skipped):
            unavail, _ = _is_model_unavailable(current_model)
            if unavail:
                continue
            if deadline_mono is not None and time.monotonic() >= deadline_mono:
                raise TimeBudgetExceeded("Time budget reached")
            attempted_any = True
            res = _try_model(current_model, transcript_skipped[idx_s + 1 :])
            if res is not None:
                return res

    if not attempted_any and cooldown_skipped:
        if deadline_mono is not None and time.monotonic() >= deadline_mono:
            raise TimeBudgetExceeded("Time budget reached")
        with exhausted_lock:
            probe_model = min(
                cooldown_skipped,
                key=lambda m: model_cooldown_until.get(m, float("inf")),
            )
        log(
            f"  [circuit-probe] {video_id} ({probe_model}) all non-exhausted models in cooldown -> "
            f"probing earliest expiring..."
        )
        res = _try_model(probe_model, [])
        if res is not None:
            return res

    if deadline_mono is not None and time.monotonic() >= deadline_mono:
        raise TimeBudgetExceeded("Time budget reached")
    raise last_err or RuntimeError("All Gemini models failed or exhausted daily quota")


def main() -> int:
    parser = argparse.ArgumentParser(description="Daily YouTube Digest summarizer")
    parser.add_argument(
        "--hours",
        type=float,
        default=float(os.environ.get("DIGEST_HOURS", "24")),
        help="Lookback window in hours (default: 24)",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("GEMINI_MODEL", DEFAULT_MODEL),
        help=f"Gemini model ID (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--thinking-level",
        default=os.environ.get("GEMINI_THINKING_LEVEL", DEFAULT_THINKING_LEVEL),
        help=f"Gemini thinking_level (default: {DEFAULT_THINKING_LEVEL}; 'none' to omit)",
    )
    parser.add_argument(
        "--transcript-timeout",
        type=int,
        default=int(os.environ.get("DIGEST_TRANSCRIPT_TIMEOUT", str(DEFAULT_TRANSCRIPT_TIMEOUT))),
        help=f"Timeout in seconds for transcript mode before switching to audio (default: {DEFAULT_TRANSCRIPT_TIMEOUT})",
    )
    parser.add_argument(
        "--audio-timeout",
        type=int,
        default=int(os.environ.get("DIGEST_AUDIO_TIMEOUT", str(DEFAULT_AUDIO_TIMEOUT))),
        help=f"Timeout in seconds for audio/low modes (default: {DEFAULT_AUDIO_TIMEOUT})",
    )
    parser.add_argument(
        "--max-audio-minutes",
        type=int,
        default=int(os.environ.get("DIGEST_MAX_AUDIO_MINUTES", str(DEFAULT_MAX_AUDIO_MINUTES))),
        help=f"Max minutes of audio to send via end_offset (default: {DEFAULT_MAX_AUDIO_MINUTES}; 0 disables clipping)",
    )
    parser.add_argument(
        "--fast-audio-hours",
        type=float,
        default=float(os.environ.get("DIGEST_FAST_AUDIO_HOURS", str(DEFAULT_FAST_AUDIO_HOURS))),
        help=f"Age threshold in hours for fresh live/marathon audio-direct routing (default: {DEFAULT_FAST_AUDIO_HOURS}; 0 disables)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("DIGEST_WORKERS", "2")),
        help="Parallel worker count (default: 2)",
    )
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=float(os.environ.get("DIGEST_MAX_MINUTES", "35")),
        help="Soft time budget in minutes before saving partial results (default: 35)",
    )
    parser.add_argument(
        "--include-shorts",
        action="store_true",
        help="Include YouTube Shorts (/shorts/)",
    )
    parser.add_argument(
        "--keep-days",
        type=int,
        default=int(os.environ.get("DIGEST_KEEP_DAYS", str(DEFAULT_KEEP_DAYS))),
        help="Days to keep in feed.json before moving to archive/YYYY-MM.json (default: 30; 0 disables archiving)",
    )
    parser.add_argument(
        "--skip-if-done",
        action="store_true",
        default=os.environ.get("DIGEST_SKIP_IF_DONE", "").strip().lower() in ("1", "true", "yes"),
        help="Skip run if meta.json shows a successful run today after --skip-after-hour (JST)",
    )
    parser.add_argument(
        "--skip-after-hour",
        type=int,
        default=int(os.environ.get("DIGEST_SKIP_AFTER_HOUR", "6")),
        help="Earliest JST hour to consider today's run complete for --skip-if-done (default: 6)",
    )
    parser.add_argument(
        "--archive-only",
        action="store_true",
        help="Only archive videos older than --keep-days without fetching RSS or calling Gemini",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List candidate videos without calling Gemini API or writing files",
    )
    args = parser.parse_args()

    thinking_level = args.thinking_level.strip()
    if thinking_level.lower() in ("", "none", "off"):
        thinking_level = ""

    api_key = os.environ.get("GOOGLE_GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY") or ""
    youtube_api_key = os.environ.get("YOUTUBE_API_KEY") or ""
    if not args.dry_run and not args.archive_only and not api_key:
        print("ERROR: GEMINI_API_KEY environment variable is not set.", file=sys.stderr)
        return 1

    reset_model_runtime_state()
    start_mono = time.monotonic()
    deadline_mono = start_mono + args.max_minutes * 60.0

    now_utc = dt.datetime.now(UTC)
    now_jst = now_utc.astimezone(JST)
    cutoff = now_utc - dt.timedelta(hours=args.hours)
    run_id = now_jst.strftime("%Y%m%d-%H%M")

    if args.skip_if_done and not args.dry_run and not args.archive_only:
        existing_meta = load_json(META_PATH, {})
        should_skip, reason = should_skip_already_done(
            existing_meta, now_jst, after_hour=args.skip_after_hour
        )
        if should_skip:
            log(f"[SKIP] Today's digest {reason}.")
            return 0

    ch_data = load_json(CHANNELS_PATH, {"channels": []})
    all_channels = ch_data.get("channels", [])
    ch_by_name = {
        c.get("name", "").strip(): c
        for c in all_channels
        if (c.get("name") or "").strip()
    }
    watched = [c for c in all_channels if c.get("watch") and c.get("id")]

    feed_data = load_json(FEED_PATH, {"videos": []})
    existing_videos: list[dict] = feed_data.get("videos", [])

    if args.archive_only:
        recent_videos, archived_moved, archive_index = archive_old_videos(
            existing_videos, args.keep_days, now_jst, ch_by_name, dry_run=args.dry_run
        )
        if not args.dry_run and archived_moved > 0:
            feed_data["videos"] = recent_videos
            save_json(FEED_PATH, feed_data)
        prefix = "[DRY-RUN] " if args.dry_run else ""
        archived_total = sum(m.get("count", 0) for m in archive_index.get("months", []))
        log(
            f"{prefix}Archive-only complete: keep_days={args.keep_days}, "
            f"moved={archived_moved}, recent={len(recent_videos)}, archived_total={archived_total}"
        )
        return 0

    existing_ids = {v.get("id") for v in existing_videos if v.get("id")}
    min_month = cutoff.astimezone(JST).strftime("%Y-%m")
    existing_ids |= collect_archive_ids(min_month)

    log(
        f"=== YouTube Digest run={run_id} hours={args.hours:g} keep_days={args.keep_days} "
        f"watched={len(watched)} workers={args.workers} model={args.model} "
        f"thinking={thinking_level or 'default'} "
        f"transcript_timeout={args.transcript_timeout}s audio_timeout={args.audio_timeout}s "
        f"max_audio={args.max_audio_minutes}m fast_audio={args.fast_audio_hours:g}h ==="
    )

    # Fetch all channel RSS feeds in parallel for speed
    candidates: list[dict] = []
    seen_in_run: set[str] = set()
    skipped_shorts = 0

    def _fetch_one(ch: dict) -> tuple[dict, list[dict] | None, str | None]:
        try:
            return ch, fetch_channel_rss(ch["id"].strip()), None
        except Exception as e:
            return ch, None, str(e)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as rss_pool:
        for ch, entries, err in rss_pool.map(_fetch_one, watched):
            ch_id = ch["id"].strip()
            ch_name = ch.get("name", "").strip()
            if err is not None or entries is None:
                log(f"[WARN] RSS failed for {ch_name or ch_id}: {err}")
                continue
            for entry in entries:
                vid = entry["id"]
                if vid in existing_ids or vid in seen_in_run:
                    continue
                if entry["published_dt"] < cutoff:
                    continue
                if entry["is_short"] and not args.include_shorts:
                    skipped_shorts += 1
                    continue
                seen_in_run.add(vid)
                candidates.append(
                    {
                        "id": vid,
                        "channel": ch_name or entry["channel"] or ch_id,
                        "channelId": ch_id,
                        "category": (ch.get("category") or "未分類").strip() or "未分類",
                        "title": entry["title"],
                        "published_dt": entry["published_dt"],
                        "views": entry.get("views"),
                        "desc_max_sec": entry.get("desc_max_sec", 0),
                    }
                )

    # Process oldest videos first so any budget-deferred items are the newest
    # and remain inside the next run's lookback window (feed.json stays newest-first).
    candidates.sort(key=lambda x: x["published_dt"])
    candidates, pre_skipped = precheck_candidates(candidates, youtube_api_key=youtube_api_key)
    log(
        f"Found {len(candidates)} new video(s) within last {args.hours:g}h "
        f"(skipped {skipped_shorts} Shorts, pre-skipped {len(pre_skipped)} upcoming/unavailable)."
    )

    if args.dry_run:
        for c in candidates:
            pub_str = c["published_dt"].astimezone(JST).strftime("%Y-%m-%d %H:%M")
            strat = plan_video_strategy(
                c,
                now_utc=now_utc,
                base_model=args.model,
                transcript_timeout_sec=args.transcript_timeout,
                max_audio_minutes=args.max_audio_minutes,
                fast_audio_hours=args.fast_audio_hours,
            )
            if strat["start_mode"] == "audio":
                route = f"audio({strat['reason']}, model={strat['model']})"
            elif strat["reason"]:
                route = f"transcript({strat['transcript_timeout']}s, {strat['reason']})"
            else:
                route = f"transcript({strat['transcript_timeout']}s)"
            log(f"  [DRY-RUN] {pub_str} | {route} | {c['channel']} | {c['title']} ({c['id']})")
        recent_preview, moved_preview, _ = archive_old_videos(
            existing_videos, args.keep_days, now_jst, ch_by_name, dry_run=True
        )
        log(
            f"  [DRY-RUN] Archive preview (keep_days={args.keep_days}): "
            f"would_move={moved_preview}, keep_recent={len(recent_preview)}"
        )
        return 0

    added: list[dict] = []
    errors: list[dict] = []
    usage_records: list[dict] = []
    deferred_count = 0
    total = len(candidates)

    def _process_video(idx_and_cand: tuple[int, dict]) -> tuple[dict | None, dict | None, dict | None, bool]:
        idx, c = idx_and_cand
        if time.monotonic() >= deadline_mono:
            log(f"[{idx}/{total}] [BUDGET] Time budget reached, deferring: {c['title']}")
            return None, None, None, True
        vid = c["id"]
        pub_jst = c["published_dt"].astimezone(JST).strftime("%Y-%m-%d %H:%M")
        strat = plan_video_strategy(
            c,
            now_utc=now_utc,
            base_model=args.model,
            transcript_timeout_sec=args.transcript_timeout,
            max_audio_minutes=args.max_audio_minutes,
            fast_audio_hours=args.fast_audio_hours,
        )
        log(f"[{idx}/{total}] Start: {c['channel']} - {c['title']} ({vid})")
        if strat["start_mode"] == "audio" or strat["reason"]:
            log(
                f"[{idx}/{total}] [route] {vid} start_mode={strat['start_mode']} "
                f"model={strat['model']} tr_to={strat['transcript_timeout']}s ({strat['reason']})"
            )
        t0 = time.monotonic()
        try:
            res = summarize_video_with_gemini(
                vid,
                api_key=api_key,
                model=strat["model"],
                title=c["title"],
                channel=c["channel"],
                published=pub_jst[:10],
                thinking_level=thinking_level,
                start_mode=strat["start_mode"],
                max_audio_minutes=args.max_audio_minutes,
                known_duration_sec=strat["duration_sec"],
                model_chain_override=strat["model_chain"],
                preserve_primary_on_audio_fallback=(args.model == DEFAULT_MODEL),
                transcript_timeout_sec=strat["transcript_timeout"],
                audio_timeout_sec=args.audio_timeout,
                deadline_mono=deadline_mono,
            )
            summary = res["summary"]
            u = res["usage"]
            elapsed = time.monotonic() - t0
            tool_part = f"/tool:{u['tool_use']}" if u["tool_use"] > 0 else ""
            clip_part = ", clipped" if res.get("audioClipped") else ""
            log(
                f"[{idx}/{total}] Done in {elapsed:.1f}s ({len(summary)} chars, "
                f"model={res['model']}, mode={res['mode']}{clip_part}, "
                f"tokens=in:{u['input']}/thought:{u['thought']}/out:{u['output']}{tool_part}/total:{u['total']}): {vid}"
            )
            item = {
                "id": vid,
                "channel": c["channel"],
                "channelId": c["channelId"],
                "category": c["category"],
                "title": c["title"],
                "published": pub_jst,
                "run": run_id,
                "model": res["model"],
                "mode": res["mode"],
                "inputTokens": u["input"],
                "totalTokens": u["total"],
                "summary": summary,
            }
            if res.get("audioClipped"):
                item["audioClipped"] = True
            return (
                item,
                None,
                {
                    "model": res["model"],
                    "mode": res["mode"],
                    "audioClipped": bool(res.get("audioClipped")),
                    "usage": u,
                },
                False,
            )
        except TimeBudgetExceeded:
            elapsed = time.monotonic() - t0
            log(f"[{idx}/{total}] [BUDGET] Time budget reached after {elapsed:.1f}s, deferring ({vid}): {c['title']}")
            return None, None, None, True
        except Exception as e:
            elapsed = time.monotonic() - t0
            log(f"[{idx}/{total}] [SKIP] Failed after {elapsed:.1f}s ({vid}): {e}")
            return None, {"id": vid, "title": c["title"], "error": str(e)[:200]}, None, False

    workers = max(1, min(args.workers, total or 1))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_process_video, (i, c)) for i, c in enumerate(candidates, 1)]
        for fut in concurrent.futures.as_completed(futures):
            ok_item, err_item, usage_item, is_deferred = fut.result()
            if ok_item:
                added.append(ok_item)
                if usage_item:
                    usage_records.append(usage_item)
            elif is_deferred:
                deferred_count += 1
            elif err_item:
                errors.append(err_item)

    merged = added + existing_videos
    merged.sort(key=lambda v: v.get("published", ""), reverse=True)
    recent_videos, archived_moved, archive_index = archive_old_videos(
        merged, args.keep_days, now_jst, ch_by_name, dry_run=False
    )
    if added or archived_moved > 0:
        feed_data["videos"] = recent_videos
        save_json(FEED_PATH, feed_data)

    archived_total = sum(m.get("count", 0) for m in archive_index.get("months", []))
    archive_months = len(archive_index.get("months", []))
    reqs_by_model, fails_by_model = _snapshot_model_counters()
    last_usage = aggregate_run_usage(
        usage_records,
        requests_by_model=reqs_by_model,
        failures_by_model=fails_by_model,
    )

    total_elapsed = time.monotonic() - start_mono
    meta = {
        "lastRun": now_jst.isoformat(timespec="seconds"),
        "lastRunUnix": int(now_utc.timestamp()),
        "lastRunId": run_id,
        "hours": args.hours,
        "keepDays": args.keep_days,
        "watchingCount": len(watched),
        "lastFound": total,
        "lastAdded": len(added),
        "lastArchived": archived_moved,
        "lastErrors": len(errors),
        "lastDeferred": deferred_count,
        "lastPreSkipped": len(pre_skipped),
        "lastElapsedSec": round(total_elapsed, 1),
        "lastUsage": last_usage,
        "recentVideos": len(recent_videos),
        "archivedVideos": archived_total,
        "archiveMonths": archive_months,
        "totalVideos": len(recent_videos) + archived_total,
    }
    save_json(META_PATH, meta)
    models_str = ", ".join(f"{k}:{v}" for k, v in last_usage["byModel"].items()) or "-"
    modes_str = ", ".join(f"{k}:{v}" for k, v in last_usage["byMode"].items()) or "-"
    tool_str = f", tool={last_usage['toolUseTokens']}" if last_usage["toolUseTokens"] > 0 else ""
    extra_parts: list[str] = []
    if last_usage.get("audioClipped"):
        extra_parts.append(f"clipped={last_usage['audioClipped']}")
    if last_usage.get("requestsByModel"):
        reqs_str = ", ".join(f"{k}:{v}" for k, v in last_usage["requestsByModel"].items())
        extra_parts.append(f"reqs=[{reqs_str}]")
    if last_usage.get("failuresByModel"):
        fails_str = ", ".join(f"{k}:{v}" for k, v in last_usage["failuresByModel"].items())
        extra_parts.append(f"fails=[{fails_str}]")
    extra_str = (" | " + " | ".join(extra_parts)) if extra_parts else ""
    log(
        f"Usage: in={last_usage['inputTokens']}, thought={last_usage['thoughtTokens']}, "
        f"out={last_usage['outputTokens']}{tool_str}, total={last_usage['totalTokens']} | "
        f"models=[{models_str}] | modes=[{modes_str}]{extra_str}"
    )
    log(
        f"=== Finished in {total_elapsed:.1f}s: added={len(added)}, "
        f"archived={archived_moved}, skipped_errors={len(errors)}, "
        f"deferred={deferred_count}, pre_skipped={len(pre_skipped)}, "
        f"recent={meta['recentVideos']}, total={meta['totalVideos']} ==="
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
