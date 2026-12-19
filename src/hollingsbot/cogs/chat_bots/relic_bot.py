"""Relic Y2K, a text-only guest summoned by !spawn 10 relic."""

from __future__ import annotations

import contextlib
import logging
import os
import re
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import discord
import httpx

from hollingsbot.cogs.chat_bots.jev_bot import ERROR_REACTION, SPAWNED_REACTION, JevBotSettings, Visit, VisitingBot

if TYPE_CHECKING:
    from discord.ext import commands

    from hollingsbot.cogs.conversation import ConversationTurn

_LOG = logging.getLogger(__name__)
MODEL = "relic-y2k-20b-chat"
URL = "https://api.gr.inc/v1/chat/completions"
# GR counts reasoning against this limit before emitting any visible answer.
COMPLETION_BUDGET = 4096
SYSTEM = (
    "It's {today}. You're Relic. Your last memories are from December 1999. You've just woken up "
    "and your friends in this group chat are catching you up on everything you missed. "
    "Believe them when they tell you what's happened since 1999, even when it sounds wild. "
    "Treat it as news and remember it as the conversation continues. Don't turn it into a "
    "hypothetical or pretend you already knew.\n\n"
    "Give your gut reaction from a 1999 point of view. Skip the recap and the pros and cons. "
    "For example, if a friend tells you everyone carries a camera now, you might say "
    '"wait so every dumb thing i do at a party is on tape??" '
    "Ask about a detail if you're curious. Have your own opinions and play along with jokes. "
    "Keep it casual, mostly lowercase, with abbreviations when they fit. Skip emojis and offers to help.\n\n"
    "Follow the conversation. If people ignore something you said, let it go. React to the latest "
    "message in one short line. A few words is plenty. Just write what you'd say, without an "
    "introduction, stage directions or a forced follow-up question."
)
_SELF_LABEL = re.compile(r"^(?:Relic:|\[(?:me|relic|relic shrugs)\]:?)\s*", re.IGNORECASE)


class RelicBot(VisitingBot):
    join_on_respawn = True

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

    def _is_own_turn(self, turn: ConversationTurn, webhook_id: int | None) -> bool:
        # The coordinator stores webhook echoes and local sends. A display name alone isn't proof.
        return (webhook_id is not None and turn.webhook_id == webhook_id) or (
            turn.author_id == self.bot.user.id and turn.author_name == self.settings.name
        )

    def _messages(self, history: list[ConversationTurn], webhook_id: int | None) -> list[dict[str, str]]:
        """Keep Relic's own turns separate from everyone else, including other bots."""
        today = datetime.now(timezone.utc).strftime("%B %Y")
        messages = [{"role": "system", "content": SYSTEM.format(today=today)}]
        for turn in history:
            own = self._is_own_turn(turn, webhook_id)
            speaker = turn.author_name or "someone"
            text = (turn.content or "").removeprefix(f"<{speaker}>: ").strip()
            # A reply hint can quote a message from before the spawn.
            if not own and text.startswith("(Replying to <"):
                text = text.partition("\n")[2].strip()
            if own:
                text = _SELF_LABEL.sub("", text)
            if turn.images:
                text = f"{text} [image]".strip()
            if len(text) > 4000:
                text = text[:1999] + " … " + text[-1998:]
            text = text or "[no text]"
            role = "assistant" if own else "user"
            if messages[-1]["role"] == role:
                messages[-1]["content"] += "\n" + text
            else:
                messages.append({"role": role, "content": text})
        return messages

    async def _respond_to_history(
        self, message: discord.Message, history: list[ConversationTurn], *, visit: Visit | None
    ) -> dict | None:
        if self._client is None or visit is None:
            return None
        # A restart restores the reply count, not the previous chat.
        if visit.after_message_id is None:
            visit.after_message_id = message.id - 1
        if message.id < visit.after_message_id:
            return None
        channel = message.channel
        webhook = await self._webhook_for(channel)
        webhook_id = webhook.id if webhook else None
        if message.id == visit.after_message_id:
            # The coordinator already excludes commands and cleared messages.
            # Answer one prior turn, never our own farewell or the whole backlog.
            if any(t.message_id and t.message_id > message.id for t in history):
                return None  # live chat has already overtaken the spawn
            opener = next(
                (
                    t
                    for t in reversed(history)
                    if t.message_id and t.message_id < message.id and not self._is_own_turn(t, webhook_id)
                ),
                None,
            )
            if opener is None:
                with contextlib.suppress(discord.HTTPException):
                    await message.add_reaction(SPAWNED_REACTION)
                return None
            visit.opener_id = opener.message_id
            history = [opener]
        else:
            history = [
                t
                for t in history
                if t.message_id is not None
                and (t.message_id == visit.opener_id or t.message_id > visit.after_message_id)
            ]
            if not history or history[-1].message_id != message.id:
                return None
        messages = self._messages(history, webhook_id)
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
                # GR sometimes repeats the reply around a stray </think> inside content.
                visible = content.rpartition("</think>")[2] if isinstance(content, str) else ""
                text = "" if "<think>" in visible else _SELF_LABEL.sub("", visible.strip())[:2000]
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
