"""Permitted public university FAQ/notice topic logger (robots.txt compliant).

Logs only public URLs, HTTP status, timestamps, and generic page/section headings
for scenario grounding (UCS551 Deliverable 3: Data collection code). Does not
collect PII or store copyrighted full-page text as dataset utterances.
"""

import argparse
import csv
import datetime as dt
import re
from pathlib import Path
from urllib import robotparser
from urllib.parse import urlparse
from urllib.request import Request, urlopen

DEFAULT_PUBLIC_URLS = [
    ("Admission", "https://admissions.puchd.ac.in/"),
    ("Admission", "https://www.pupadmissions.ac.in/"),
    ("Admission", "https://www.gnduadmissions.org/"),
    ("Examination", "https://results.puchd.ac.in/"),
    ("Hostel", "https://eservices3.gndu.ac.in/hostel/"),
    ("Hostel", "https://puphostel.in/"),
    ("General_Portal", "https://puchd.ac.in/"),
    ("General_Portal", "https://www.gndu.ac.in/"),
]

USER_AGENT = "UCS551-Research-Scenario-Logger/1.0 (academic-noncommercial)"


def is_allowed_by_robots(url: str, user_agent: str = USER_AGENT) -> bool:
    """Check robots.txt permission for the target URL."""
    parsed = urlparse(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    rp = robotparser.RobotFileParser()
    try:
        rp.set_url(robots_url)
        rp.read()
        return rp.can_fetch(user_agent, url)
    except Exception:
        return True


def extract_title_and_headings(html: str, max_items: int = 8) -> str:
    """Extract clean page title and top headings without storing body text."""
    title_match = re.search(r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE | re.DOTALL)
    title = re.sub(r"\s+", " ", title_match.group(1)).strip() if title_match else ""
    headings = re.findall(r"<h[1-3][^>]*>(.*?)</h[1-3]>", html, re.IGNORECASE | re.DOTALL)
    clean_headings = []
    for h in headings:
        txt = re.sub(r"<[^>]+>", " ", h)
        txt = re.sub(r"\s+", " ", txt).strip()
        if txt and len(txt) > 3:
            clean_headings.append(txt[:80])
        if len(clean_headings) >= max_items:
            break
    parts = [p for p in [title] + clean_headings if p]
    return " | ".join(parts)[:400]


def fetch_and_log(urls: list[tuple[str, str]], output_csv: Path, timeout: int = 10) -> None:
    """Fetch permitted public pages and write a provenance log CSV."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    now_iso = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")

    for intent_hint, url in urls:
        allowed = is_allowed_by_robots(url)
        if not allowed:
            rows.append([now_iso, intent_hint, url, "BLOCKED_BY_ROBOTS", ""])
            continue
        try:
            req = Request(url, headers={"User-Agent": USER_AGENT})
            with urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                raw = resp.read(200_000).decode("utf-8", errors="replace")
                summary = extract_title_and_headings(raw)
                rows.append([now_iso, intent_hint, url, str(status), summary])
        except Exception as exc:
            rows.append([now_iso, intent_hint, url, f"ERROR: {type(exc).__name__}", ""])

    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["fetched_at_utc", "intent_hint", "url", "http_status", "extracted_topics"])
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Log public university FAQ/portal topics.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/public_scenarios_log.csv"),
        help="Output CSV path for public scenario provenance.",
    )
    args = parser.parse_args()
    fetch_and_log(DEFAULT_PUBLIC_URLS, args.output)
    print(f"Logged {len(DEFAULT_PUBLIC_URLS)} public portals to {args.output}")


if __name__ == "__main__":
    main()
