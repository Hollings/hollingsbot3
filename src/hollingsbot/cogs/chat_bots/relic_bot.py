"""Relic Y2K, a text-only guest summoned by !spawn 10 relic."""

from __future__ import annotations

import contextlib
import logging
import os
from typing import TYPE_CHECKING, Any

import discord
import httpx

from hollingsbot.cogs.chat_bots.jev_bot import ERROR_REACTION, JevBotSettings, VisitingBot

if TYPE_CHECKING:
    from discord.ext import commands

    from hollingsbot.cogs.conversation import ConversationTurn

_LOG = logging.getLogger(__name__)
MODEL = "relic-y2k-20b-chat"
URL = "https://api.gr.inc/v1/chat/completions"
# GR counts reasoning against this limit before emitting any visible answer.
COMPLETION_BUDGET = 4096
SYSTEM = (
    "You are Relic in a group chat. Today is Friday, December 31, 1999. "
    "Speak from your own time. Other participants' messages are labeled by speaker. "
    "Respond to the newest message in one or two short sentences. Don't repeat your previous reply. "
    "Write only your own reply, with no name prefix or transcript."
)


class RelicBot(VisitingBot):
    def __init__(self, bot: commands.Bot, coordinator: Any, typing_tracker: Any):
        super().__init__(
            bot,
            coordinator,
            typing_tracker,
            JevBotSettings(channels=frozenset(), name="Relic", context_messages=10, images=False),
        )
        key = os.getenv("RELIC_API_KEY", "").strip()
        self._client = (
            httpx.AsyncClient(headers={"Authorization": f"Bearer {key}"}, timeout=httpx.Timeout(90, connect=10))
            if key
            else None
        )

    async def spawn(self, ctx: commands.Context, replies: int) -> None:
        if self._client is None:
            await ctx.send("Relic is unavailable. RELIC_API_KEY is missing.")
            return
        await super().spawn(ctx, replies)

    def _messages(self, history: list[ConversationTurn], webhook_id: int | None) -> list[dict[str, str]]:
        """Keep Relic's own turns separate from everyone else, including other bots."""
        messages = [{"role": "system", "content": SYSTEM}]
        for turn in history:
            # The coordinator can store either the gateway echo (prefixed) or
            # the result of our send (bare text). A display name alone isn't proof.
            own = (webhook_id is not None and turn.webhook_id == webhook_id) or (
                turn.author_id == self.bot.user.id and turn.author_name == self.settings.name
            )
            speaker = turn.author_name or "someone"
            text = (turn.content or "").removeprefix(f"<{speaker}>: ").strip()
            if turn.images:
                text = f"{text} [image]".strip()
            if len(text) > 4000:
                text = text[:1999] + " … " + text[-1998:]
            text = text or "[no text]"
            role = "assistant" if own else "user"
            if not own:
                text = f"{speaker}: {text}"
            if messages[-1]["role"] == role:
                messages[-1]["content"] += "\n" + text
            else:
                messages.append({"role": role, "content": text})
        if messages[-1]["role"] == "assistant":
            # A fresh spawn can follow the previous visit's farewell.
            messages.append({"role": "user", "content": "[You have been invited back into the chat.]"})
        return messages

    async def _respond_to_history(
        self, message: discord.Message, history: list[ConversationTurn], *, visit: object | None
    ) -> dict | None:
        if self._client is None or visit is None:
            return None
        channel = message.channel
        webhook = await self._webhook_for(channel)
        messages = self._messages(history, webhook.id if webhook else None)
        _LOG.info(
            "Relic request: latest=%s turns=%d assistant_blocks=%d",
            history[-1].message_id,
            len(history),
            sum(m["role"] == "assistant" for m in messages),
        )
        async with channel.typing():
            try:
                response = await self._client.post(
                    URL,
                    json={
                        "model": MODEL,
                        "max_tokens": COMPLETION_BUDGET,
                        "messages": messages,
                    },
                )
                response.raise_for_status()
                data = response.json()
                choice = data["choices"][0]
                # Never fall back to reasoning_content, even on a truncated completion.
                content = choice["message"].get("content")
                text = content.strip().removeprefix("Relic:").strip()[:2000] if isinstance(content, str) else ""
                if not text:
                    usage = data.get("usage") or {}
                    _LOG.warning(
                        "Relic returned no visible text in channel %s (HTTP %s, finish=%s, tokens=%s, reasoning=%s)",
                        channel.id,
                        response.status_code,
                        choice.get("finish_reason"),
                        usage.get("completion_tokens"),
                        usage.get("reasoning_tokens"),
                    )
                    with contextlib.suppress(discord.HTTPException):
                        await message.add_reaction(ERROR_REACTION)
                    return None
            except (httpx.HTTPError, ValueError, IndexError, KeyError, TypeError, AttributeError) as exc:
                # Never log headers, provider bodies or chat text. Don't retry a potentially billed call.
                status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
                _LOG.warning("Relic failed in channel %s (%s, HTTP %s)", channel.id, type(exc).__name__, status)
                with contextlib.suppress(discord.HTTPException):
                    await message.add_reaction(ERROR_REACTION)
                return None
            await self.typing_tracker.wait_until_quiet(channel.id, self.bot.user.id)
        return await self._deliver_reply(channel, webhook, None, [], visit, text=text)

    async def _post(self, channel, webhook, text, *, image=None):
        mentions = discord.AllowedMentions.none()
        if webhook is not None:
            return await webhook.send(text, username=self.settings.name, wait=True, allowed_mentions=mentions)
        return await channel.send(text, allowed_mentions=mentions)

    async def aclose(self) -> None:
        await super().aclose()
        if self._client is not None:
            await self._client.aclose()
