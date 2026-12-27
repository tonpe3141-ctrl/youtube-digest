#!/usr/bin/env python3
"""Fetch new videos (last N hours) from watched YouTube channels via RSS
and summarize them directly via Gemini Interactions API.

Zero third-party dependencies (Python 3.10+ standard library only).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHANNELS_PATH = ROOT / "channels.json"
FEED_PATH = ROOT / "feed.json"
META_PATH = ROOT / "meta.json"

JST = dt.timezone(dt.timedelta(hours=9))
UTC = dt.timezone.utc

ATOM_NS = "{http://www.w3.org/2005/Atom}"
YT_NS = "{http://www.youtube.com/xml/schemas/2015}"

GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1/interactions"
DEFAULT_MODEL = "gemini-helium"

SUMMARY_PROMPT = """\
このYouTube動画の内容を日本語でわかりやすく要約してください。
以下のMarkdown形式で簡潔かつ具体的に出力してください（余計な前置きは不要です）：

**要は**: 動画全体の結論・主張を2〜3文でまとめる。

**主なポイント**
- [MM:SS] トピックや具体的な数字・主張を箇条書きでまとめる（重要な場面はタイムスタンプを [MM:SS] 形式で付ける）

**実践・メモ**
- 視聴者が活かせるポイントや注意点を1〜3点にまとめる
"""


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


def fetch_channel_rss(channel_id: str, timeout: int = 20) -> list[dict]:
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
        if vid_el is None or pub_el is None or not vid_el.text or not pub_el.text:
            continue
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
            }
        )
    return entries


def summarize_video_with_gemini(
    video_id: str,
    api_key: str,
    model: str = DEFAULT_MODEL,
    max_retries: int = 3,
) -> str:
    """Call Gemini Interactions API directly with a public YouTube URL."""
    payload = {
        "model": model,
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
    last_err: Exception | None = None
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
            with urllib.request.urlopen(req, timeout=240) as resp:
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
            last_err = RuntimeError(f"HTTP {e.code}: {err_body[:400]}")
            if e.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                print(
                    f"  [retry {attempt}/{max_retries}] HTTP {e.code}, waiting {backoff}s...",
                    flush=True,
                )
                time.sleep(backoff)
                backoff *= 3
                continue
            raise last_err
        except Exception as e:
            last_err = e
            if attempt < max_retries:
                print(
                    f"  [retry {attempt}/{max_retries}] {e}, waiting {backoff}s...",
                    flush=True,
                )
                time.sleep(backoff)
                backoff *= 3
                continue
            raise

    raise last_err or RuntimeError("Unknown Gemini API failure")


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
        "--dry-run",
        action="store_true",
        help="List candidate videos without calling Gemini API or writing files",
    )
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_GEMINI_API_KEY") or ""
    if not args.dry_run and not api_key:
        print("ERROR: GEMINI_API_KEY environment variable is not set.", file=sys.stderr)
        return 1

    now_utc = dt.datetime.now(UTC)
    now_jst = now_utc.astimezone(JST)
    cutoff = now_utc - dt.timedelta(hours=args.hours)
    run_id = now_jst.strftime("%Y%m%d-%H%M")

    ch_data = load_json(CHANNELS_PATH, {"channels": []})
    watched = [c for c in ch_data.get("channels", []) if c.get("watch") and c.get("id")]

    feed_data = load_json(FEED_PATH, {"videos": []})
    existing_videos: list[dict] = feed_data.get("videos", [])
    existing_ids = {v.get("id") for v in existing_videos if v.get("id")}

    print(
        f"=== YouTube Digest run={run_id} hours={args.hours:g} watched={len(watched)} ===",
        flush=True,
    )

    candidates: list[dict] = []
    seen_in_run: set[str] = set()

    for ch in watched:
        ch_id = ch["id"].strip()
        ch_name = ch.get("name", "").strip()
        try:
            entries = fetch_channel_rss(ch_id)
        except Exception as e:
            print(f"[WARN] RSS failed for {ch_name or ch_id}: {e}", flush=True)
            continue

        for entry in entries:
            vid = entry["id"]
            if vid in existing_ids or vid in seen_in_run:
                continue
            if entry["published_dt"] < cutoff:
                continue
            seen_in_run.add(vid)
            candidates.append(
                {
                    "id": vid,
                    "channel": ch_name or entry["channel"] or ch_id,
                    "title": entry["title"],
                    "published_dt": entry["published_dt"],
                }
            )

    # Sort newest first
    candidates.sort(key=lambda x: x["published_dt"], reverse=True)
    print(f"Found {len(candidates)} new video(s) within the last {args.hours:g}h.", flush=True)

    if args.dry_run:
        for c in candidates:
            pub_str = c["published_dt"].astimezone(JST).strftime("%Y-%m-%d %H:%M")
            print(f"  [DRY-RUN] {pub_str} | {c['channel']} | {c['title']} ({c['id']})")
        return 0

    added: list[dict] = []
    errors: list[dict] = []

    for idx, c in enumerate(candidates, 1):
        vid = c["id"]
        pub_jst = c["published_dt"].astimezone(JST).strftime("%Y-%m-%d %H:%M")
        print(f"[{idx}/{len(candidates)}] Summarizing: {c['channel']} - {c['title']} ({vid})", flush=True)
        t0 = time.time()
        try:
            summary = summarize_video_with_gemini(vid, api_key=api_key, model=args.model)
            elapsed = time.time() - t0
            print(f"  -> Done in {elapsed:.1f}s ({len(summary)} chars)", flush=True)
            added.append(
                {
                    "id": vid,
                    "channel": c["channel"],
                    "title": c["title"],
                    "published": pub_jst,
                    "run": run_id,
                    "summary": summary,
                }
            )
        except Exception as e:
            elapsed = time.time() - t0
            print(f"  -> [SKIP] Failed after {elapsed:.1f}s: {e}", flush=True)
            errors.append({"id": vid, "title": c["title"], "error": str(e)[:200]})
        # Brief pause between calls to be polite to rate limits
        if idx < len(candidates):
            time.sleep(2)

    if added:
        merged = added + existing_videos
        merged.sort(key=lambda v: v.get("published", ""), reverse=True)
        feed_data["videos"] = merged
        save_json(FEED_PATH, feed_data)

    meta = {
        "lastRun": now_jst.isoformat(timespec="seconds"),
        "lastRunUnix": int(now_utc.timestamp()),
        "lastRunId": run_id,
        "hours": args.hours,
        "watchingCount": len(watched),
        "lastFound": len(candidates),
        "lastAdded": len(added),
        "lastErrors": len(errors),
        "totalVideos": len(feed_data.get("videos", [])),
    }
    save_json(META_PATH, meta)
    print(
        f"=== Finished: added={len(added)}, skipped_errors={len(errors)}, total={meta['totalVideos']} ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
