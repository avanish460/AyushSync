"""Async live internet search service for healthcare & PM-JAY queries outside Firestore."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from typing import Any, Optional
from urllib.parse import parse_qs, unquote, urlparse

import httpx


@dataclass
class WebSearchHit:
    title: str
    snippet: str
    url: str
    source: str


_STOPWORDS = {
    "what", "is", "are", "was", "were", "the", "a", "an", "of", "in", "on", "at",
    "for", "and", "or", "how", "to", "do", "does", "can", "tell", "me", "about",
    "please", "give", "find", "kya", "hai", "hain", "kaise", "kaun", "kab",
    "ke", "ki", "ka", "ko", "mein", "se", "batao", "batayein", "kripya",
}


def _clean_html(raw: str) -> str:
    text = re.sub(r"<[^>]+>", " ", raw or "")
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _extract_search_keywords(query: str) -> str:
    cleaned = re.sub(r"[?!.,।]+", " ", (query or "").strip())
    words = [w for w in cleaned.split() if w.lower() not in _STOPWORDS]
    return " ".join(words) if words else cleaned


def _unwrap_ddg_url(raw_href: str) -> str:
    href = html.unescape((raw_href or "").strip())
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    qs = parse_qs(parsed.query)
    if "uddg" in qs and qs["uddg"]:
        return unquote(qs["uddg"][0])
    return href


class WebSearchService:
    """Queries live public internet sources (DuckDuckGo & Wikipedia) via async httpx."""

    def __init__(
        self,
        timeout_seconds: float = 6.0,
        http_transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self._http_transport = http_transport

    async def search(self, query: str, max_results: int = 3) -> list[WebSearchHit]:
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return []
        keyword_query = _extract_search_keywords(cleaned_query)

        hits: list[WebSearchHit] = []
        seen_urls: set[str] = set()

        client_kwargs: dict[str, Any] = {
            "timeout": self.timeout_seconds,
            "follow_redirects": True,
            "headers": {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
                )
            },
        }
        if self._http_transport is not None:
            client_kwargs["transport"] = self._http_transport

        async with httpx.AsyncClient(**client_kwargs) as client:
            # 1. DuckDuckGo Instant Answer API
            for q_variant in (keyword_query, cleaned_query):
                if len(hits) >= max_results:
                    break
                try:
                    ddg_resp = await client.get(
                        "https://api.duckduckgo.com/",
                        params={
                            "q": q_variant,
                            "format": "json",
                            "no_html": "1",
                            "skip_disambig": "1",
                        },
                    )
                    if ddg_resp.status_code == 200:
                        data = ddg_resp.json()
                        abstract = (data.get("AbstractText") or "").strip()
                        abstract_url = (data.get("AbstractURL") or "").strip()
                        heading = (data.get("Heading") or q_variant).strip()
                        if abstract and abstract_url and abstract_url not in seen_urls:
                            seen_urls.add(abstract_url)
                            hits.append(
                                WebSearchHit(
                                    title=heading,
                                    snippet=abstract[:420],
                                    url=abstract_url,
                                    source="DuckDuckGo",
                                )
                            )
                        for topic in data.get("RelatedTopics", [])[:3]:
                            if isinstance(topic, dict) and topic.get("Text") and topic.get("FirstURL"):
                                u = str(topic["FirstURL"])
                                if u not in seen_urls:
                                    seen_urls.add(u)
                                    hits.append(
                                        WebSearchHit(
                                            title=heading,
                                            snippet=str(topic["Text"])[:300],
                                            url=u,
                                            source="DuckDuckGo",
                                        )
                                    )
                    if hits:
                        break
                except Exception:
                    pass

            # 2. DuckDuckGo HTML Search (handles natural-language & India PM-JAY queries)
            if len(hits) < max_results:
                try:
                    html_resp = await client.post(
                        "https://html.duckduckgo.com/html/",
                        data={"q": keyword_query},
                    )
                    if html_resp.status_code == 200:
                        links = re.findall(
                            r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
                            html_resp.text,
                            flags=re.IGNORECASE | re.DOTALL,
                        )
                        snippets = re.findall(
                            r'<a[^>]+class="result__snippet"[^>]*>(.*?)</a>',
                            html_resp.text,
                            flags=re.IGNORECASE | re.DOTALL,
                        )
                        for idx, (raw_href, raw_title) in enumerate(links):
                            if len(hits) >= max_results:
                                break
                            url = _unwrap_ddg_url(raw_href)
                            if not url.startswith("http") or url in seen_urls:
                                continue
                            seen_urls.add(url)
                            title = _clean_html(raw_title) or keyword_query
                            snip = _clean_html(snippets[idx]) if idx < len(snippets) else title
                            hits.append(
                                WebSearchHit(
                                    title=title,
                                    snippet=snip[:380],
                                    url=url,
                                    source="Web Search",
                                )
                            )
                except Exception:
                    pass

            # 3. Wikipedia Search + Summary API fallback
            if len(hits) < max_results:
                try:
                    wiki_search = await client.get(
                        "https://en.wikipedia.org/w/api.php",
                        params={
                            "action": "query",
                            "list": "search",
                            "srsearch": keyword_query,
                            "format": "json",
                            "srlimit": max_results,
                        },
                    )
                    if wiki_search.status_code == 200:
                        items = wiki_search.json().get("query", {}).get("search", [])
                        for item in items:
                            if len(hits) >= max_results:
                                break
                            title = str(item.get("title", "")).strip()
                            if not title:
                                continue
                            page_url = f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"
                            if page_url in seen_urls:
                                continue
                            snippet = _clean_html(str(item.get("snippet", "")))
                            try:
                                sum_resp = await client.get(
                                    f"https://en.wikipedia.org/api/rest_v1/page/summary/{title.replace(' ', '_')}"
                                )
                                if sum_resp.status_code == 200:
                                    extract = (sum_resp.json().get("extract") or "").strip()
                                    if extract:
                                        snippet = extract[:420]
                            except Exception:
                                pass
                            if snippet:
                                seen_urls.add(page_url)
                                hits.append(
                                    WebSearchHit(
                                        title=title,
                                        snippet=snippet,
                                        url=page_url,
                                        source="Wikipedia",
                                    )
                                )
                except Exception:
                    pass

        return hits[:max_results]
