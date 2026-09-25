import html
import re
import xml.etree.ElementTree as ET
from typing import Any, Dict, List
from urllib.parse import parse_qs, unquote, urlparse

from t2m_agent.schemas import SearchResult
from t2m_agent.web.client import WebClient


class WebSearch:
    def __init__(self, client: WebClient, max_results: int = 4):
        self.client = client
        self.max_results = max(1, int(max_results))
        self.last_errors: list[dict[str, Any]] = []

    def music_web_search(self, query: str) -> List[SearchResult]:
        query = _clean_text(query)
        if not query:
            return []
        results: List[SearchResult] = []
        seen = set()
        for backend in (self._bing_rss, self._duckduckgo_lite, self._bing_html):
            rows = backend(query)
            for rank, row in enumerate(rows):
                url = _normalize_url(row.get("url", ""))
                if not url or url in seen or _is_low_value_url(url):
                    continue
                title = _clean_html(row.get("title", ""))
                extract = _clean_html(row.get("snippet", ""))
                if not _is_music_relevant(title, extract, url):
                    continue
                seen.add(url)
                results.append(
                    SearchResult(
                        title=title or query,
                        url=url,
                        extract=extract,
                        source="music_web_search",
                        query=query,
                        score=max(0.35, 0.95 - rank * 0.08),
                    )
                )
                if len(results) >= self.max_results:
                    return results
            if results:
                return results
        return results

    def musicbrainz_lookup(self, entity: str, reference_type: str) -> Dict[str, Any]:
        entity = _clean_text(entity)
        endpoint = {
            "artist": "artist",
            "song": "recording",
            "album": "release-group",
        }.get(
            reference_type,
            "artist",
        )
        query_field = endpoint.replace("-", "")
        if query_field == "releasegroup":
            query_field = "release-group"
        try:
            payload = self.client.get_json(
                f"https://musicbrainz.org/ws/2/{endpoint}",
                params={
                    "query": f'{query_field}:"{entity}"',
                    "fmt": "json",
                    "limit": 3,
                    "inc": "tags",
                },
                headers={"Accept": "application/json"},
            )
        except Exception as exc:
            self.last_errors.append(
                {"source": "musicbrainz", "query": entity, "error": str(exc)}
            )
            return {}
        if endpoint == "release-group":
            rows = payload.get("release-groups") or []
        elif endpoint == "recording":
            rows = payload.get("recordings") or []
        else:
            rows = payload.get("artists") or []
        if not rows:
            return {}
        row = _best_musicbrainz_row(rows, entity)
        if not row:
            return {}
        tags = row.get("tags") or []
        tag_names = [
            str(tag.get("name") or "").strip()
            for tag in tags
            if str(tag.get("name") or "").strip()
        ]
        title = str(row.get("title") or row.get("name") or entity).strip()
        extract = f"{title}. Tags: {', '.join(tag_names[:8])}" if tag_names else title
        mbid = str(row.get("id") or "").strip()
        return {
            "source": "musicbrainz",
            "query": entity,
            "title": title,
            "url": (
                f"https://musicbrainz.org/{endpoint}/{mbid}"
                if mbid
                else "https://musicbrainz.org/"
            ),
            "extract": extract,
            "metadata": {"reference_type": reference_type},
        }

    def wikipedia_summary(self, query: str) -> Dict[str, Any]:
        query = _clean_text(query)
        try:
            search_payload = self.client.get_json(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "format": "json",
                    "srlimit": 1,
                },
            )
            rows = (search_payload.get("query") or {}).get("search") or []
            if not rows:
                return {}
            title = str(rows[0].get("title") or "").strip()
            if not title:
                return {}
            summary = self.client.get_json(
                f"https://en.wikipedia.org/api/rest_v1/page/summary/{title.replace(' ', '_')}",
                params={},
            )
            return {
                "source": "wikipedia_fallback",
                "query": query,
                "title": str(summary.get("title") or title),
                "url": str(
                    summary.get("content_urls", {}).get("desktop", {}).get("page") or ""
                ),
                "extract": str(summary.get("extract") or ""),
            }
        except Exception as exc:
            self.last_errors.append(
                {"source": "wikipedia", "query": query, "error": str(exc)}
            )
            return {}

    def itunes_search(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        try:
            payload = self.client.get_json(
                "https://itunes.apple.com/search",
                params={
                    "term": query,
                    "media": "music",
                    "entity": "song",
                    "limit": limit,
                },
            )
            rows = payload.get("results") or []
            return [row for row in rows if isinstance(row, dict)]
        except Exception as exc:
            self.last_errors.append(
                {"source": "itunes", "query": query, "error": str(exc)}
            )
            return []

    def _bing_rss(self, query: str) -> List[Dict[str, str]]:
        try:
            response = self.client.get(
                "https://www.bing.com/search",
                params={
                    "q": query,
                    "format": "rss",
                    "setlang": "en-us",
                    "mkt": "en-US",
                },
            )
            return _parse_bing_rss(response.text)
        except Exception as exc:
            self.last_errors.append(
                {"backend": "bing_rss", "query": query, "error": str(exc)}
            )
            return []

    def _duckduckgo_lite(self, query: str) -> List[Dict[str, str]]:
        try:
            response = self.client.get(
                "https://lite.duckduckgo.com/lite/", params={"q": query}
            )
            return _parse_duckduckgo_lite(response.text)
        except Exception as exc:
            self.last_errors.append(
                {"backend": "duckduckgo_lite", "query": query, "error": str(exc)}
            )
            return []

    def _bing_html(self, query: str) -> List[Dict[str, str]]:
        try:
            response = self.client.get(
                "https://www.bing.com/search",
                params={"q": query, "setlang": "en-us", "mkt": "en-US"},
            )
            return _parse_bing_html(response.text)
        except Exception as exc:
            self.last_errors.append(
                {"backend": "bing_html", "query": query, "error": str(exc)}
            )
            return []


def _parse_bing_rss(xml_text: str) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return rows
    for item in root.findall(".//item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        snippet = (item.findtext("description") or "").strip()
        if link and (title or snippet):
            rows.append({"url": link, "title": title, "snippet": snippet})
    return rows


def _parse_duckduckgo_lite(html_text: str) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    pattern = re.compile(
        r"<a\s+rel=\"nofollow\"\s+href=\"(?P<href>[^\"]+)\"[^>]*class=['\"]result-link['\"][^>]*>"
        r"(?P<title>.*?)</a>.*?"
        r"(?:class=['\"]result-snippet['\"][^>]*>(?P<snippet>.*?)</td>)?",
        flags=re.IGNORECASE | re.DOTALL,
    )
    for match in pattern.finditer(html_text):
        url = _normalize_url(match.group("href"))
        title = _clean_html(match.group("title"))
        snippet = _clean_html(match.group("snippet") or "")
        if url and (title or snippet):
            rows.append({"url": url, "title": title, "snippet": snippet})
    return rows


def _parse_bing_html(html_text: str) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    pattern = re.compile(
        r'<li class="b_algo".*?<a href="(?P<href>[^"]+)".*?>(?P<title>.*?)</a>.*?'
        r"<p>(?P<snippet>.*?)</p>",
        flags=re.IGNORECASE | re.DOTALL,
    )
    for match in pattern.finditer(html_text):
        rows.append(
            {
                "url": _normalize_url(match.group("href")),
                "title": _clean_html(match.group("title")),
                "snippet": _clean_html(match.group("snippet")),
            }
        )
    return rows


def _normalize_url(url: str) -> str:
    url = html.unescape(str(url or "").strip())
    if url.startswith("//"):
        url = "https:" + url
    if "uddg=" in url:
        parsed = urlparse(url)
        values = parse_qs(parsed.query).get("uddg") or []
        if values:
            return unquote(values[0])
    return url


def _clean_html(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", str(text or ""))
    return html.unescape(re.sub(r"\s+", " ", text)).strip()


def _clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _best_musicbrainz_row(rows: List[Dict[str, Any]], entity: str) -> Dict[str, Any]:
    entity_cf = _clean_text(entity).casefold()
    best: tuple[int, Dict[str, Any]] | None = None
    for row in rows:
        title = str(row.get("title") or row.get("name") or "").strip()
        title_cf = title.casefold()
        if not title or title_cf.startswith("create a new "):
            continue
        tags = row.get("tags") or []
        score = 0
        if title_cf == entity_cf:
            score += 5
        elif entity_cf and (title_cf in entity_cf or entity_cf in title_cf):
            score += 3
        score += min(3, len(tags))
        if best is None or score > best[0]:
            best = (score, row)
    return best[1] if best else {}


def _is_low_value_url(url: str) -> bool:
    low = url.casefold()
    blocked = (
        "duckduckgo.com",
        "/ck/",
        "facebook.com",
        "twitter.com",
        "instagram.com",
        "dictionary",
        "merriam-webster",
        "amazon.",
        "apps.microsoft.com",
        "play.google.com/store",
    )
    return any(token in low for token in blocked)


def _is_music_relevant(title: str, extract: str, url: str) -> bool:
    blob = f"{title} {extract} {url}".casefold()
    words = set(re.findall(r"[a-z0-9]+", blob))
    single_words = (
        "music",
        "audio",
        "beat",
        "song",
        "soundtrack",
        "lofi",
        "lo-fi",
        "hip hop",
        "ambient",
        "electronic",
        "synth",
        "instrumental",
        "genre",
        "bpm",
        "band",
        "album",
        "review",
        "texture",
        "production",
        "drone",
        "glitch",
        "techno",
        "house",
        "rave",
        "warp",
    )
    phrases = (
        "lo-fi",
        "hip hop",
        "resident advisor",
        "pitchfork",
    )
    score = sum(1 for token in single_words if token in words)
    score += sum(1 for token in phrases if token in blob)
    return score >= 1 and len(blob) >= 30
