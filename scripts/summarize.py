#!/usr/bin/env python3
"""Fetch new videos (last N hours) from watched YouTube channels via RSS
and summarize them in parallel via Gemini Interactions API.

Features:
- Zero third-party dependencies (Python 3.10+ standard library only)
- Parallel summarization (default: 4 workers) for 4-5x faster runs
- Automatically skips YouTube Shorts (/shorts/)
- Soft time budget (default: 25 minutes) so completed summaries are always saved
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

GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1/interactions"
DEFAULT_MODEL = "gemini-helium"
FALLBACK_MODELS = ["gemini-helium", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]

SUMMARY_PROMPT = """\
このYouTube動画の内容を日本語でわかりやすく要約してください。
以下のMarkdown形式で簡潔かつ具体的に出力してください（余計な前置きは不要です）：

**要は**: 動画全体の結論・主張を2〜3文でまとめる。

**主なポイント**
- [MM:SS] トピックや具体的な数字・主張を箇条書きでまとめる（重要な場面はタイムスタンプを [MM:SS] 形式で付ける）

**実践・メモ**
- 視聴者が活かせるポイントや注意点を1〜3点にまとめる
"""

print_lock = threading.Lock()
exhausted_models: set[str] = set()
exhausted_lock = threading.Lock()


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

        entries.append(
            {
                "id": vid_el.text.strip(),
                "title": (title_el.text or "").strip() if title_el is not None else "",
                "channel": (author_el.text or "").strip() if author_el is not None else "",
                "published_dt": pub_dt,
                "is_short": is_short,
            }
        )
    return entries


def summarize_video_with_gemini(
    video_id: str,
    api_key: str,
    model: str = DEFAULT_MODEL,
    max_retries: int = 2,
    timeout_sec: int = 150,
) -> str:
    """Call Gemini Interactions API directly with a public YouTube URL.
    Automatically falls back to secondary models when a model hits daily 429 quota.
    """
    model_chain = [model] + [m for m in FALLBACK_MODELS if m != model]
    last_err: Exception | None = None

    for current_model in model_chain:
        with exhausted_lock:
            if current_model in exhausted_models:
                continue

        payload = {
            "model": current_model,
            "input": [
                {
                    "type": "video",
                    "uri": f"https://www.youtube.com/watch?v={video_id}",
                },
                {
                    "type": "text",
                    "text": SUMMARY_PROMPT,
                },
            ],
        }
        data = json.dumps(payload).encode("utf-8")

        backoff = 5
        for attempt in range(1, max_retries + 1):
            req = urllib.request.Request(
                GEMINI_ENDPOINT,
                data=data,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key,
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                parts: list[str] = []
                for step in body.get("steps", []):
                    if step.get("type") == "model_output":
                        for item in step.get("content", []):
                            if item.get("type") == "text" and item.get("text"):
                                parts.append(item["text"])
                text = "\n".join(parts).strip()
                if not text:
                    raise RuntimeError(f"Empty summary returned (status={body.get('status')})")
                return text
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="replace")
                last_err = RuntimeError(f"HTTP {e.code} ({current_model}): {err_body[:300]}")
                # If daily quota exceeded, mark this model exhausted and try next fallback model immediately
                if e.code == 429 and ("per day" in err_body.lower() or "free tier" in err_body.lower()):
                    with exhausted_lock:
                        exhausted_models.add(current_model)
                    log(f"  [fallback] {current_model} hit daily limit -> switching model...")
                    break
                if e.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                    log(f"  [retry {attempt}/{max_retries}] {video_id} ({current_model}) HTTP {e.code}, waiting {backoff}s...")
                    time.sleep(backoff)
                    backoff *= 3
                    continue
                if e.code == 429:
                    break
                raise last_err
            except Exception as e:
                last_err = e
                if attempt < max_retries:
                    log(f"  [retry {attempt}/{max_retries}] {video_id} ({current_model}) {e}, waiting {backoff}s...")
                    time.sleep(backoff)
                    backoff *= 3
                    continue
                raise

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
        "--workers",
        type=int,
        default=int(os.environ.get("DIGEST_WORKERS", "4")),
        help="Parallel worker count (default: 4)",
    )
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=float(os.environ.get("DIGEST_MAX_MINUTES", "25")),
        help="Soft time budget in minutes before saving partial results (default: 25)",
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

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_GEMINI_API_KEY") or ""
    if not args.dry_run and not args.archive_only and not api_key:
        print("ERROR: GEMINI_API_KEY environment variable is not set.", file=sys.stderr)
        return 1

    start_mono = time.monotonic()
    deadline_mono = start_mono + args.max_minutes * 60.0

    now_utc = dt.datetime.now(UTC)
    now_jst = now_utc.astimezone(JST)
    cutoff = now_utc - dt.timedelta(hours=args.hours)
    run_id = now_jst.strftime("%Y%m%d-%H%M")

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
        f"watched={len(watched)} workers={args.workers} ==="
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
                    }
                )

    candidates.sort(key=lambda x: x["published_dt"], reverse=True)
    log(
        f"Found {len(candidates)} new video(s) within last {args.hours:g}h "
        f"(skipped {skipped_shorts} Shorts)."
    )

    if args.dry_run:
        for c in candidates:
            pub_str = c["published_dt"].astimezone(JST).strftime("%Y-%m-%d %H:%M")
            log(f"  [DRY-RUN] {pub_str} | {c['channel']} | {c['title']} ({c['id']})")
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
    total = len(candidates)

    def _process_video(idx_and_cand: tuple[int, dict]) -> tuple[dict | None, dict | None]:
        idx, c = idx_and_cand
        if time.monotonic() >= deadline_mono:
            log(f"[{idx}/{total}] [BUDGET] Time budget reached, deferring: {c['title']}")
            return None, None
        vid = c["id"]
        pub_jst = c["published_dt"].astimezone(JST).strftime("%Y-%m-%d %H:%M")
        log(f"[{idx}/{total}] Start: {c['channel']} - {c['title']} ({vid})")
        t0 = time.monotonic()
        try:
            summary = summarize_video_with_gemini(vid, api_key=api_key, model=args.model)
            elapsed = time.monotonic() - t0
            log(f"[{idx}/{total}] Done in {elapsed:.1f}s ({len(summary)} chars): {vid}")
            return (
                {
                    "id": vid,
                    "channel": c["channel"],
                    "channelId": c["channelId"],
                    "category": c["category"],
                    "title": c["title"],
                    "published": pub_jst,
                    "run": run_id,
                    "summary": summary,
                },
                None,
            )
        except Exception as e:
            elapsed = time.monotonic() - t0
            log(f"[{idx}/{total}] [SKIP] Failed after {elapsed:.1f}s ({vid}): {e}")
            return None, {"id": vid, "title": c["title"], "error": str(e)[:200]}

    workers = max(1, min(args.workers, total or 1))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_process_video, (i, c)) for i, c in enumerate(candidates, 1)]
        for fut in concurrent.futures.as_completed(futures):
            ok_item, err_item = fut.result()
            if ok_item:
                added.append(ok_item)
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
        "lastElapsedSec": round(total_elapsed, 1),
        "recentVideos": len(recent_videos),
        "archivedVideos": archived_total,
        "archiveMonths": archive_months,
        "totalVideos": len(recent_videos) + archived_total,
    }
    save_json(META_PATH, meta)
    log(
        f"=== Finished in {total_elapsed:.1f}s: added={len(added)}, "
        f"archived={archived_moved}, skipped_errors={len(errors)}, "
        f"recent={meta['recentVideos']}, total={meta['totalVideos']} ==="
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
