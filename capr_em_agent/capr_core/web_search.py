# -*- coding: utf-8 -*-
"""web_search.py - minimal, no-third-party-dependency web search.

Fetches results from DuckDuckGo HTML (primary) and Bing (fallback) using only
the standard library. Any failure (no network, engine change, parsing error)
degrades to an empty list so the chat pipeline never breaks.

Result format:
    [{"title": str, "url": str, "snippet": str}, ...]
"""

from __future__ import annotations

import html as _html
import re
import urllib.parse
import urllib.request
from typing import Dict, List, Optional

_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
_ACCEPT_LANG = "en-US,en;q=0.9,zh-CN;q=0.8,zh;q=0.7"
_TIMEOUT = 8.0
_MAX_BYTES = 250_000


def _fetch(url: str) -> Optional[str]:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": _UA, "Accept-Language": _ACCEPT_LANG},
    )
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
            raw = resp.read(_MAX_BYTES)
    except Exception:
        return None
    for enc in ("utf-8", "gb18030", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _clean(html: str) -> str:
    text = re.sub(r"<script.*?</script>", " ", html, flags=re.S | re.I)
    text = re.sub(r"<style.*?</style>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = _html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _ddg_search(query: str, top: int) -> List[Dict[str, str]]:
    url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote(query)
    html = _fetch(url)
    if not html:
        return []
    results: List[Dict[str, str]] = []
    seen: set = set()
    for m in re.finditer(
        r'<div class="result[^"]*results_links[^"]*".*?</div>\s*</div>',
        html,
        flags=re.S,
    ):
        block = m.group(0)
        title_m = re.search(r'class="result__a"[^>]*>(.*?)</a>', block, flags=re.S)
        href_m = re.search(r'class="result__a"[^>]*href="([^"]+)"', block)
        snip_m = re.search(r'class="result__snippet"[^>]*>(.*?)</a>', block, flags=re.S)
        if not title_m or not href_m:
            continue
        title = _clean(title_m.group(1))
        href = href_m.group(1)
        real = href
        if "uddg=" in href:
            m2 = re.search(r"uddg=([^&]+)", href)
            if m2:
                try:
                    real = urllib.parse.unquote(m2.group(1))
                except Exception:
                    real = href
        if real.startswith("//"):
            real = "https:" + real
        if not re.match(r"^https?://", real):
            continue
        if real in seen:
            continue
        seen.add(real)
        snippet = _clean(snip_m.group(1)) if snip_m else ""
        results.append({"title": title, "url": real, "snippet": snippet})
        if len(results) >= top:
            break
    return results


def _bing_search(query: str, top: int) -> List[Dict[str, str]]:
    url = "https://www.bing.com/search?q=" + urllib.parse.quote(query)
    html = _fetch(url)
    if not html:
        return []
    results: List[Dict[str, str]] = []
    seen: set = set()
    for m in re.finditer(r'<li class="b_algo".*?</li>', html, flags=re.S):
        block = m.group(0)
        title_m = re.search(r"<h2><a[^>]*href=\"([^\"]+)\"[^>]*>(.*?)</a></h2>", block, flags=re.S)
        snip_m = re.search(r"<p[^>]*>(.*?)</p>", block, flags=re.S)
        if not title_m:
            continue
        real = title_m.group(1)
        title = _clean(title_m.group(2))
        if real.startswith("//"):
            real = "https:" + real
        if not re.match(r"^https?://", real) or real in seen:
            continue
        seen.add(real)
        snippet = _clean(snip_m.group(1)) if snip_m else ""
        results.append({"title": title, "url": real, "snippet": snippet})
        if len(results) >= top:
            break
    return results


def search(query: str, top: int = 4) -> List[Dict[str, str]]:
    """Search the web with graceful degradation. Never raises."""
    if not query or not query.strip():
        return []
    for engine in (_ddg_search, _bing_search):
        try:
            results = engine(query.strip(), top)
        except Exception:
            results = []
        if results:
            return results
    return []


if __name__ == "__main__":
    import sys

    q = sys.argv[1] if len(sys.argv) > 1 else "energetic materials CL-20 detonation velocity"
    for i, r in enumerate(search(q, top=5), 1):
        print(f"{i}. {r['title']}\n   {r['url']}\n   {r['snippet'][:200]}")
