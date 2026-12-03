"""Gemini post summarizer with strict 120-character enforcement and fallbacks."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import re
import time
from typing import Any

logger = logging.getLogger(__name__)

EMPTY_POST_MESSAGE = "（此貼文無文字內容，請點擊原文連結查看圖片或影片。）"
_LEADING_LABEL_RE = re.compile(
    r"^(?:重點整理|摘要|重點摘要|Summary|AI)\s*[:：]\s*",
    re.IGNORECASE,
)
_CODE_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*|\s*```$")
_SENTENCE_BOUNDARIES = ("\n", "。", "！", "？", "；", "，", "、", " ")


@dataclass(frozen=True)
class SummaryResult:
    """Result returned by GeminiSummarizer."""

    text: str
    char_count: int
    attempts: int
    was_truncated: bool
    used_fallback: bool


def normalize_text(text: str) -> str:
    """Collapse excessive whitespace and strip surrounding spaces."""
    return re.sub(r"\s+", " ", text).strip()


def normalize_multiline_text(text: str) -> str:
    """Normalize horizontal whitespace per line while preserving non-empty lines."""
    lines = [re.sub(r"[ \t\r\f\v]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def clean_summary_output(text: str) -> str:
    """Remove markdown wrappers or common prefixes from model output."""
    cleaned = _CODE_FENCE_RE.sub("", text.strip())
    cleaned = normalize_multiline_text(cleaned)
    cleaned = _LEADING_LABEL_RE.sub("", cleaned).strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ('"', "'", "「"):
        cleaned = cleaned[1:-1].strip()
    return normalize_multiline_text(cleaned)


def hard_truncate(text: str, max_chars: int) -> str:
    """Truncate text cleanly to at most max_chars characters."""
    if max_chars <= 0:
        raise ValueError("max_chars must be a positive integer.")

    normalized = normalize_multiline_text(text)
    if len(normalized) <= max_chars:
        return normalized
    if max_chars == 1:
        return "…"

    limit = max_chars - 1
    candidate = normalized[:limit]

    # Prefer cutting at a natural punctuation/word boundary if it preserves most text.
    min_keep = max(1, limit // 2)
    best_cut = -1
    for sep in _SENTENCE_BOUNDARIES:
        idx = candidate.rfind(sep)
        if idx >= min_keep:
            # Keep Chinese punctuation, drop trailing space/newline.
            cut = idx if sep in (" ", "\n") else idx + 1
            if cut <= limit and cut > best_cut:
                best_cut = cut

    trimmed = candidate[:best_cut].rstrip() if best_cut > 0 else candidate.rstrip()
    if not trimmed:
        trimmed = candidate
    return f"{trimmed}…"


class GeminiSummarizer:
    """Summarize Facebook posts in Traditional Chinese within max_chars."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-2.5-flash",
        max_chars: int = 120,
        max_input_chars: int = 6000,
        max_condense_retries: int = 1,
        api_retries: int = 2,
        retry_delay_seconds: float = 1.0,
        client: Any | None = None,
    ) -> None:
        if max_chars <= 0:
            raise ValueError("max_chars must be a positive integer.")
        if max_input_chars <= 0:
            raise ValueError("max_input_chars must be a positive integer.")
        if max_condense_retries < 0 or api_retries < 1:
            raise ValueError("Invalid retry configuration.")

        self.model = model
        self.max_chars = max_chars
        self.max_input_chars = max_input_chars
        self.max_condense_retries = max_condense_retries
        self.api_retries = api_retries
        self.retry_delay_seconds = retry_delay_seconds

        if client is not None:
            self._client = client
            self._types = None
        else:
            if not api_key or not api_key.strip():
                raise ValueError("GEMINI_API_KEY must be provided when client is None.")
            from google import genai
            from google.genai import types

            self._client = genai.Client(api_key=api_key.strip())
            self._types = types

    def summarize(self, post_text: str | None) -> SummaryResult:
        """Summarize post_text into Traditional Chinese guaranteed <= max_chars."""
        normalized_post = normalize_text(post_text or "")
        if not normalized_post:
            fallback = hard_truncate(EMPTY_POST_MESSAGE, self.max_chars)
            return SummaryResult(
                text=fallback,
                char_count=len(fallback),
                attempts=0,
                was_truncated=len(EMPTY_POST_MESSAGE) > self.max_chars,
                used_fallback=True,
            )

        clipped_input = normalized_post[: self.max_input_chars]
        attempts = 0

        summary = self._generate_with_retry(self._build_initial_prompt(clipped_input))
        attempts += 1

        if not summary:
            fallback = hard_truncate(normalized_post, self.max_chars)
            return SummaryResult(
                text=fallback,
                char_count=len(fallback),
                attempts=attempts,
                was_truncated=len(normalized_post) > self.max_chars,
                used_fallback=True,
            )

        while len(summary) > self.max_chars and attempts <= self.max_condense_retries:
            logger.info(
                "Summary exceeded %d chars (%d chars); requesting condensed rewrite.",
                self.max_chars,
                len(summary),
            )
            condensed = self._generate_with_retry(self._build_condense_prompt(summary))
            attempts += 1
            if not condensed:
                break
            summary = condensed

        if len(summary) > self.max_chars:
            logger.warning(
                "Summary still exceeded %d chars (%d chars); applying hard truncation.",
                self.max_chars,
                len(summary),
            )
            final_text = hard_truncate(summary, self.max_chars)
            return SummaryResult(
                text=final_text,
                char_count=len(final_text),
                attempts=attempts,
                was_truncated=True,
                used_fallback=False,
            )

        return SummaryResult(
            text=summary,
            char_count=len(summary),
            attempts=attempts,
            was_truncated=False,
            used_fallback=False,
        )

    def _build_initial_prompt(self, post_text: str) -> str:
        target = max(1, self.max_chars - 5)
        return (
            "你是精準的繁體中文社群編輯，擅長將長貼文濃縮為簡潔通知，絕不捏造原文沒有的日期、數字或地點。\n"
            "請將以下 Facebook 粉專貼文整理為「台灣繁體中文」重點通知。\n"
            "要求：\n"
            f"1. 總字數嚴格限制在 {self.max_chars} 個字元以內（建議控制在 {target} 字以內），包含標點符號與換行。\n"
            "2. 請分成 2 至 4 行輸出（每行一句重點，使用換行分隔）：前 2 行放最核心主旨與人時地資訊，其餘補充細節放第 3 行之後。\n"
            "3. 僅輸出純文字摘要，不要加「摘要：」「AI:」前綴、條列符號、Hashtag 或 Markdown 格式。\n\n"
            f"貼文內容：\n{post_text}"
        )

    def _build_condense_prompt(self, overlong_summary: str) -> str:
        target = max(1, self.max_chars - 10)
        return (
            "你是精準的繁體中文社群編輯，絕不捏造資訊。\n"
            f"以下摘要目前有 {len(overlong_summary)} 字，已超過上限 {self.max_chars} 字。\n"
            f"請幫我精簡改寫為「台灣繁體中文」純文字（維持 2 至 4 行、前 2 行為核心重點），總字數務必控制在 {target} 字以內，且保留最重要的人時地資訊：\n\n"
            f"{overlong_summary}"
        )

    def _generate_with_retry(self, prompt: str) -> str | None:
        config = (
            self._types.GenerateContentConfig(temperature=0.3)
            if self._types is not None
            else None
        )

        for attempt in range(1, self.api_retries + 1):
            try:
                kwargs: dict[str, Any] = {
                    "model": self.model,
                    "contents": prompt,
                }
                if config is not None:
                    kwargs["config"] = config

                response = self._client.models.generate_content(**kwargs)
                raw_text = getattr(response, "text", None)
                if raw_text:
                    cleaned = clean_summary_output(raw_text)
                    if cleaned:
                        return cleaned
                logger.warning("Gemini returned empty response on attempt %d.", attempt)
            except Exception as exc:
                logger.warning(
                    "Gemini API call failed (attempt %d/%d): %s",
                    attempt,
                    self.api_retries,
                    exc,
                )

            if attempt < self.api_retries and self.retry_delay_seconds > 0:
                time.sleep(self.retry_delay_seconds * attempt)

        return None
