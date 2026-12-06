#!/usr/bin/env python
"""Check relative links and images in the repository's tracked Markdown files.

For every inline link or image ``[text](target)`` and every HTML ``src``/``href`` attribute whose
target is not an external URL, the script checks that the file or folder exists, and, when the
target has a ``#fragment`` that points into a Markdown file, that a heading with that GitHub anchor
exists. Links inside fenced code blocks are ignored. External URLs are not fetched.

    python scripts/check_links.py            # exit code 1 if any link is broken

Standard library only; run from anywhere inside the repository.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
MD_LINK = re.compile(r"!?\[(?:[^\[\]]|\[[^\]]*\])*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
HTML_ATTR = re.compile(r"""(?:src|href)\s*=\s*["']([^"']+)["']""")
EXTERNAL = ("http://", "https://", "mailto:", "ftp://", "data:")


def tracked_markdown() -> list[Path]:
    out = subprocess.run(["git", "ls-files", "*.md"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout
    return [ROOT / line for line in out.splitlines() if line]


def strip_code(text: str) -> str:
    """Blank out fenced code blocks and inline code so that links inside them are ignored."""
    lines, fenced = [], False
    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
            lines.append("")
            continue
        lines.append("" if fenced else re.sub(r"`[^`]*`", "", line))
    return "\n".join(lines)


def github_anchor(heading: str) -> str:
    """GitHub's heading anchor: lower case, punctuation removed, spaces to hyphens."""
    text = re.sub(r"<[^>]+>", "", heading)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = text.strip().lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def anchors(md: Path) -> set[str]:
    seen: dict[str, int] = {}
    out = set()
    for line in strip_code(md.read_text(encoding="utf-8")).splitlines():
        m = re.match(r"^#{1,6}\s+(.*?)\s*#*\s*$", line)
        if not m:
            continue
        base = github_anchor(m.group(1))
        n = seen.get(base, 0)
        seen[base] = n + 1
        out.add(base if n == 0 else f"{base}-{n}")
    return out


def check(md: Path) -> list[str]:
    problems = []
    text = strip_code(md.read_text(encoding="utf-8"))
    targets = MD_LINK.findall(text) + HTML_ATTR.findall(text)
    for target in targets:
        if target.startswith(EXTERNAL):
            continue
        path_part, _, fragment = target.partition("#")
        dest = md if not path_part else (md.parent / unquote(path_part)).resolve()
        rel = md.relative_to(ROOT).as_posix()
        if not dest.exists():
            problems.append(f"{rel}: missing target {target}")
            continue
        if fragment and dest.suffix.lower() == ".md" and fragment.lower() not in anchors(dest):
            problems.append(f"{rel}: no heading for anchor {target}")
    return problems


def main() -> int:
    files = tracked_markdown()
    problems = [p for md in files for p in check(md)]
    for p in problems:
        print(p)
    print(f"{len(files)} Markdown files checked, {len(problems)} broken links")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
