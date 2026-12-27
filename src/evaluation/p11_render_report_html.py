"""Render report/UCS551_Punjabi_Intent_Research_Report.md to a clean standalone HTML file.

Uses pure Python stdlib (no extra packages required) with print-friendly academic CSS.
"""

from __future__ import annotations

import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MD_PATH = ROOT / "report/UCS551_Punjabi_Intent_Research_Report.md"
HTML_PATH = ROOT / "report/UCS551_Punjabi_Intent_Research_Report.html"


def inline_md(text: str) -> str:
    s = html.escape(text)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)
    return s


def md_to_html_body(md: str) -> str:
    lines = md.splitlines()
    out: list[str] = []
    i = 0
    in_ul = False
    in_ol = False

    def close_lists() -> None:
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    while i < len(lines):
        ln = lines[i]
        stripped = ln.strip()

        if not stripped:
            close_lists()
            i += 1
            continue

        if stripped == "---":
            close_lists()
            out.append("<hr/>")
            i += 1
            continue

        if stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4:
            close_lists()
            eq = html.escape(stripped[2:-2].strip())
            out.append(f'<div class="equation"><code>{eq}</code></div>')
            i += 1
            continue

        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if m_img:
            close_lists()
            alt, url = m_img.group(1), m_img.group(2)
            rel = url
            if "results/figures/" in url:
                rel = "../results/figures/" + url.split("results/figures/")[-1]
            out.append(f'<figure><img src="{html.escape(rel)}" alt="{html.escape(alt)}"/></figure>')
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            close_lists()
            headers = [c.strip() for c in stripped.strip("|").split("|")]
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            out.append("<table><thead><tr>" + "".join(f"<th>{inline_md(h)}</th>" for h in headers) + "</tr></thead><tbody>")
            for r in rows:
                out.append("<tr>" + "".join(f"<td>{inline_md(c)}</td>" for c in r) + "</tr>")
            out.append("</tbody></table>")
            continue

        if stripped.startswith("#"):
            close_lists()
            lvl = min(6, len(stripped) - len(stripped.lstrip("#")))
            out.append(f"<h{lvl}>{inline_md(stripped[lvl:].strip())}</h{lvl}>")
            i += 1
            continue

        if stripped.startswith("> "):
            close_lists()
            out.append(f"<blockquote>{inline_md(stripped[2:])}</blockquote>")
            i += 1
            continue

        if re.match(r"^[-*] ", stripped):
            if in_ol:
                out.append("</ol>")
                in_ol = False
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{inline_md(stripped[2:])}</li>")
            i += 1
            continue

        if re.match(r"^\d+\. ", stripped):
            if in_ul:
                out.append("</ul>")
                in_ul = False
            if not in_ol:
                out.append("<ol>")
                in_ol = True
            out.append(f"<li>{inline_md(re.sub(r'^\\d+\\.\\s+', '', stripped))}</li>")
            i += 1
            continue

        close_lists()
        out.append(f"<p>{inline_md(stripped)}</p>")
        i += 1

    close_lists()
    return "\n".join(out)


def main() -> None:
    md = MD_PATH.read_text(encoding="utf-8")
    body = md_to_html_body(md)
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>UCS551 — Punjabi Intent Classification Research Report</title>
<style>
  body {{ font-family: Georgia, "Times New Roman", serif; line-height: 1.55; max-width: 980px; margin: 28px auto; padding: 0 24px; color: #1f2328; background: #fff; }}
  h1 {{ font-size: 1.85em; border-bottom: 2px solid #2c5282; padding-bottom: 8px; color: #1a365d; }}
  h2 {{ font-size: 1.38em; margin-top: 28px; border-bottom: 1px solid #cbd5e0; padding-bottom: 4px; color: #2c5282; }}
  h3 {{ font-size: 1.12em; margin-top: 18px; color: #2d3748; }}
  table {{ border-collapse: collapse; width: 100%; margin: 14px 0; font-size: 0.88em; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
  th, td {{ border: 1px solid #cbd5e0; padding: 6px 8px; text-align: left; }}
  th {{ background: #edf2f7; font-weight: 600; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  code {{ font-family: Consolas, "Courier New", monospace; background: #f1f5f9; padding: 1px 4px; border-radius: 3px; font-size: 0.9em; }}
  .equation {{ background: #f8fafc; border-left: 3px solid #2c5282; padding: 10px 14px; margin: 12px 0; overflow-x: auto; }}
  blockquote {{ border-left: 3px solid #718096; margin: 10px 0; padding: 6px 12px; background: #f7fafc; font-size: 0.92em; color: #4a5568; }}
  figure {{ margin: 18px 0; text-align: center; }}
  figure img {{ max-width: 100%; height: auto; border: 1px solid #e2e8f0; border-radius: 4px; }}
  hr {{ border: none; border-top: 1px solid #cbd5e0; margin: 22px 0; }}
  @media print {{ body {{ max-width: 100%; margin: 10px; }} h2 {{ page-break-after: avoid; }} table, figure {{ page-break-inside: avoid; }} }}
</style>
</head>
<body>
{body}
</body>
</html>
"""
    HTML_PATH.write_text(doc, encoding="utf-8")
    print(f"Rendered HTML report: {HTML_PATH} ({HTML_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
