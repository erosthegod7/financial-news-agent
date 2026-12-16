"""Discord webhook delivery for market news alerts.

Reuses the alert text built for Telegram (same content, same sections) and sends it to a
Discord channel webhook instead of the Telegram Bot API:

- Telegram HTML (<b>, <i>, <code>, <a href>) is converted to Discord markdown.
- Telegram inline buttons become a line of markdown links under the alert.
- Messages are split at line breaks to respect Discord's 2,000-character limit.
- HTTP 429 rate limits are retried using Discord's ``retry_after`` value.

Enable it by setting the DISCORD_WEBHOOK_URL environment variable.
"""

import html
import logging
import re
import time
from typing import Any, Dict, List, Optional

import requests

from src.notification.telegram import TelegramNotifier

logger = logging.getLogger(__name__)

MAX_DISCORD_MESSAGE_LENGTH = 2000
MAX_RETRY_SLEEP_SECONDS = 60.0

_LINK_RE = re.compile(r'<a\s+[^>]*href="([^"]*)"[^>]*>(.*?)</a>', re.I | re.S)
_TAG_RULES = (
    (re.compile(r"</?(b|strong)>", re.I), "**"),
    (re.compile(r"</?(i|em)>", re.I), "*"),
    (re.compile(r"</?u>", re.I), "__"),
    (re.compile(r"</?(s|strike|del)>", re.I), "~~"),
    (re.compile(r"</?code>", re.I), "`"),
    (re.compile(r"</?pre>", re.I), "```"),
    (re.compile(r"<br\s*/?>", re.I), "\n"),
)
_ANY_TAG_RE = re.compile(r"<[^>]+>")


def html_to_discord_markdown(text: Optional[str]) -> str:
    """Convert the Telegram-HTML subset used by the alert formatters into Discord markdown."""
    if not text:
        return ""
    out = _LINK_RE.sub(lambda m: f"[{_ANY_TAG_RE.sub('', m.group(2)).strip()}]({m.group(1)})", text)
    for pattern, replacement in _TAG_RULES:
        out = pattern.sub(replacement, out)
    out = _ANY_TAG_RE.sub("", out)
    return html.unescape(out)


def split_for_discord(text: str, limit: int = MAX_DISCORD_MESSAGE_LENGTH) -> List[str]:
    """Split text into chunks of at most `limit` characters, preferring line boundaries."""
    chunks: List[str] = []
    current = ""
    for line in text.split("\n"):
        while len(line) > limit:  # a single very long line: hard-split it
            if current:
                chunks.append(current)
                current = ""
            chunks.append(line[:limit])
            line = line[limit:]
        candidate = f"{current}\n{line}" if current else line
        if len(candidate) > limit:
            chunks.append(current)
            current = line
        else:
            current = candidate
    if current.strip():
        chunks.append(current)
    return [c for c in chunks if c.strip()]


class DiscordNotifier(TelegramNotifier):
    """Dispatches market news alerts to a Discord channel through a webhook URL.

    Inherits alert and batch formatting from TelegramNotifier; only delivery differs.
    """

    def __init__(
        self,
        webhook_url: Optional[str] = None,
        username: Optional[str] = "Financial News Agent",
        timeout: int = 10,
        max_retries: int = 3,
        fallback_to_console: bool = False,
    ) -> None:
        super().__init__(
            bot_token=None,
            chat_id=None,
            timeout=timeout,
            max_retries=max_retries,
            fallback_to_console=fallback_to_console,
        )
        self.webhook_url = webhook_url.strip() if webhook_url else None
        self.username = username

    @property
    def is_configured(self) -> bool:
        """True when a Discord webhook URL is present."""
        return bool(self.webhook_url)

    def _redact_token(self, value: Any) -> str:
        """Keep the webhook URL (it is a secret) out of logs."""
        s = str(value)
        if self.webhook_url and self.webhook_url in s:
            return s.replace(self.webhook_url, "[REDACTED_WEBHOOK]")
        return s

    def send_message(self, text: str, reply_markup: Optional[Dict[str, Any]] = None) -> bool:
        """Send a message to the Discord webhook, converting Telegram HTML and buttons."""
        if not self.is_configured:
            if self.fallback_to_console:
                from src.notification.console import ConsoleNotifier

                return ConsoleNotifier().send_message(text, reply_markup=reply_markup)
            logger.warning("DiscordNotifier: webhook URL is missing. Skipping notification delivery.")
            return False

        body = html_to_discord_markdown(text)

        # Telegram inline buttons -> one line of markdown links
        if reply_markup and isinstance(reply_markup, dict):
            links: List[str] = []
            for row in reply_markup.get("inline_keyboard", []) or []:
                for button in row or []:
                    label, url = button.get("text"), button.get("url")
                    if label and url:
                        links.append(f"[{label}](<{url}>)")
            if links:
                body = f"{body}\n{' · '.join(links)}"

        ok = True
        for chunk in split_for_discord(body):
            if not self._post({"content": chunk, "username": self.username, "allowed_mentions": {"parse": []}}):
                ok = False
        return ok

    def _post(self, payload: Dict[str, Any]) -> bool:
        retries = 0
        while retries <= self.max_retries:
            try:
                response = requests.post(self.webhook_url, json=payload, timeout=self.timeout)

                if response.status_code == 429:
                    retries += 1
                    if retries > self.max_retries:
                        logger.error("DiscordNotifier: rate limit exceeded max retries (%d).", self.max_retries)
                        return False
                    retry_after = 1.0
                    try:
                        retry_after = float(response.json().get("retry_after", 1.0))
                    except Exception:
                        try:
                            retry_after = float(response.headers.get("Retry-After", 1.0))
                        except (ValueError, TypeError):
                            retry_after = 1.0
                    sleep_time = min(max(0.0, retry_after), MAX_RETRY_SLEEP_SECONDS)
                    logger.warning(
                        "DiscordNotifier: rate limited. Retrying in %.2f seconds (attempt %d/%d)...",
                        sleep_time,
                        retries,
                        self.max_retries,
                    )
                    time.sleep(sleep_time)
                    continue

                if response.status_code in (200, 204):
                    time.sleep(0.4)  # stay under the webhook's burst limit
                    return True

                logger.error(
                    "Discord webhook dispatch failed with HTTP %d: %s",
                    response.status_code,
                    self._redact_token(response.text)[:300],
                )
                return False

            except requests.exceptions.RequestException as req_err:
                logger.error("Discord webhook network error: %s", self._redact_token(req_err))
                return False
            except Exception as exc:
                logger.error("Unexpected error dispatching Discord message: %s", self._redact_token(exc))
                return False
        return False
