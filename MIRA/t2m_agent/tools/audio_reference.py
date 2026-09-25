import os
import re
from typing import Any, Dict, List

from t2m_agent.schemas import SearchResult
from t2m_agent.web.search import WebSearch


class ReferenceAudioEvidence:
    def __init__(
        self, search: WebSearch, caption_provider: Any, enable_itunes: bool = True
    ):
        self.search = search
        self.caption_provider = caption_provider
        self.enable_itunes = bool(enable_itunes)
        self.last_errors: List[Dict[str, Any]] = []

    def run(
        self,
        query: str = "",
        audio_path: str = "",
        context: Dict[str, Any] | None = None,
    ) -> List[SearchResult]:
        context = dict(context or {})
        self.last_errors = []
        audio_path = self._resolve_audio_path(audio_path, context)
        if audio_path and os.path.isfile(audio_path):
            return self._caption_file(audio_path, query or os.path.basename(audio_path))
        if not query or not self.enable_itunes:
            return []
        for row in self.search.itunes_search(query):
            if not self._match(query, row):
                continue
            preview_url = str(row.get("previewUrl") or "").strip()
            if not preview_url:
                continue
            try:
                caption = self.caption_provider.audio_caption(
                    audio_path="",
                    audio_url=preview_url,
                    requirements=[],
                )
            except Exception as exc:
                self.last_errors.append(
                    {"tool": "track_audio_evidence", "query": query, "error": str(exc)}
                )
                continue
            if caption:
                return [
                    SearchResult(
                        title=str(row.get("trackName") or query),
                        url=preview_url,
                        extract=str(caption).strip(),
                        source="itunes_preview_caption",
                        query=query,
                        score=0.8,
                        metadata={
                            "artist": row.get("artistName"),
                            "collection": row.get("collectionName"),
                        },
                    )
                ]
        return []

    def _caption_file(self, audio_path: str, query: str) -> List[SearchResult]:
        try:
            caption = self.caption_provider.audio_caption(
                audio_path=audio_path, audio_url="", requirements=[]
            )
        except Exception as exc:
            self.last_errors.append(
                {"tool": "track_audio_evidence", "query": query, "error": str(exc)}
            )
            return []
        if not str(caption or "").strip():
            return []
        return [
            SearchResult(
                title=os.path.basename(audio_path),
                url=f"file://{audio_path}",
                extract=str(caption).strip(),
                source="local_audio_caption",
                query=query,
                score=0.85,
                metadata={"audio_path": audio_path},
            )
        ]

    def _resolve_audio_path(self, audio_path: str, context: Dict[str, Any]) -> str:
        for value in (
            audio_path,
            context.get("reference_audio_path"),
            context.get("audio_reference_path"),
        ):
            candidate = str(value or "").strip()
            if candidate:
                return candidate
        for key in ("reference_audio_paths", "audio_reference_paths"):
            values = context.get(key)
            if isinstance(values, list) and values:
                candidate = str(values[0] or "").strip()
                if candidate:
                    return candidate
        return ""

    def _match(self, query: str, row: Dict[str, Any]) -> bool:
        title = str(row.get("trackName") or "")
        artist = str(row.get("artistName") or "")
        blob = f"{title} {artist}".casefold()
        tokens = {
            tok for tok in re.split(r"[^a-z0-9]+", query.casefold()) if len(tok) >= 3
        }
        if not tokens:
            return bool(title)
        return bool(tokens & set(re.split(r"[^a-z0-9]+", blob)))
