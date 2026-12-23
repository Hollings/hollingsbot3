"""JevBot - TypeSafe's Jev decision model, chatting one word at a time.

Jev cannot generate text; hollingsbot.jev.writer makes it pick a reply word by
word from its own vocabulary, one API call per word. (Optionally a small LLM
proposes each next word and Jev only chooses, see hollingsbot.jev.suggest; off
by default because Jev then mostly filters another model's text.) The whole
reply is written behind a typing indicator (shown under the bot's own name:
webhooks cannot type), held while a human is mid-message, then posted once
through a webhook named after it. Someone speaking first cancels it unposted.

Jev is born knowing only the most common words and learns every word a human
says in its channels (hollingsbot.jev.lexicon); `!jev` shows what it knows.

Beyond its own channels, `!spawn jev [N]` brings Jev into any channel: it answers
the chat there at once, then every message, other bots' included (Wendy, temp
bots: the reply count ends any back-and-forth), until it has posted N replies
(the first included) and leaves like a temp bot. In its own channels it answers
humans, and only the bots that run out of replies themselves (temp bots, a
spawned Jev), never Wendy: nothing else would end that back-and-forth. Anywhere,
a human replying straight to another bot's message is left to that bot.
`!despawn jev` sends it away early. Visits are kept in the DB
(hollingsbot.jev.spawns) across restarts.

Cameos: in JEV_CAMEO_CHANNELS (Wendy's), each human message has a small chance
(JEV_CAMEO_CHANCE, 1%) of one reply from Jev. Just that post: Jev never claims
those channels, answers no bots there, and leaves direct replies to Wendy alone.

There can be more than one: each name in JEV_COPIES is another JevBot, with the
same settings and brain but its own name and webhook, and no channels of its
own. `!spawn jev2` brings one in; two Jevs in a channel answer each other.

Config (env):
    JEV_BOT_CHANNELS          comma-separated channel IDs Jev answers in (every human message)
    JEV_BOT_NAME              display name, also the name Jev is told it has (default "Jev")
    JEV_COPIES                comma-separated names of spawn-only copies (default "Jev2"; one word
                              each, since `!spawn <name>` is how they're called)
    JEV_CAMEO_CHANNELS        comma-separated channel IDs (Wendy's) where each human message has a
                              JEV_CAMEO_CHANCE (default 0.01) chance of one drop-in reply from Jev
    JEV_CONTEXT_MESSAGES      chat messages Jev sees, the latest included (default 5)
    JEV_IMAGES                0 to disable image input (default 1: newest image, resized to 512px)
    JEV_DAILY_BUDGET_USD      stop replying for the rest of the UTC day past this spend (default 2.00)
    JEV_SUGGEST_MODEL         "on" or an OpenRouter model slug: an LLM proposes next words and Jev
                              chooses (default off: Jev alone picks from its own vocabulary)
    JEV_KNOWN_ONLY            1 = Jev only says proposals it knows (born or learned) (default 1 with a
                              suggester: rare words must be taught first); 0 = any proposal
    JEV_VOCAB_SIZE            words Jev is born knowing (default 1000 with a suggester, 100 without;
                              without one, >= 250 means the full-vocabulary tournament)
    JEV_LLM_PAGES             with a suggester: pages of the LLM's words Jev can turn through by
                              saying it would rather type a word that isn't listed (default 1)
    JEV_OWN_PAGE              with a suggester: 1 = after the LLM's pages, a last page of Jev's own
                              vocabulary, minus what it passed (default 0)
    JEV_SHUFFLE               0 = show the LLM's words in its own rank order (default 1: shuffled)
    JEV_FLUENCY_CHECK         0 to skip the per-option naturalness check (cheaper, more scrambled)
    JEV_MIN_WORDS / JEV_MAX_WORDS   reply length bounds (defaults 8 / 40)
    JEV_STOP                  how a reply ends: threshold (default: send when P(send) is high),
                              sample (send sampled like a word), choice (STOP on the word menu)
    JEV_UNITS                 words (default: the menus are whole words) or pieces (the LLM's raw
                              next tokens, which Jev strings together itself; turns the suggester
                              on; see hollingsbot.jev.pieces). MIN/MAX_WORDS then count pieces.
    JEV_NO_REPEAT             pieces only: never (default: a used piece is off every later menu),
                              adjacent (only the one just used), off
    JEV_STYLE                 how Jev writes, "{name}" = its name (default: long, chatty messages;
                              set to a single space for Jev's natural one-word answers)
    JEV_TEMPERATURE / JEV_TOP_P   sampling (defaults 0.7 / 0.6, see WriterConfig)
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import io
import logging
import os
import random
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import discord

from hollingsbot.cogs import chat_utils
from hollingsbot.cogs.chat_bots.temp_bot.names import departure_message
from hollingsbot.jev import ChatLine, DecisionsClient, JevError, JevWriter, Reply, WriterConfig
from hollingsbot.jev.images import prepare_image
from hollingsbot.jev.ledger import JevLedger
from hollingsbot.jev.lexicon import Lexicon
from hollingsbot.jev.pieces import make_writer
from hollingsbot.jev.spawns import JevSpawns
from hollingsbot.jev.suggest import DEFAULT_SUGGEST_MODEL, NextWordSuggester
from hollingsbot.jev.vision import image_response
from hollingsbot.jev.writer import NO_REPEAT_MODES, STOP_MODES, UNITS
from hollingsbot.prompt_db import get_channel_clear_time, get_temp_bots_for_channel
from hollingsbot.settings import parse_id_set
from hollingsbot.utils.discord_utils import get_display_name

if TYPE_CHECKING:
    from discord.ext import commands

    from hollingsbot.cogs.conversation import ConversationTurn

_LOG = logging.getLogger(__name__)

AVATAR_FILE = Path(__file__).resolve().parents[2] / "assets" / "jev_avatar.png"
_NAME_PREFIX = re.compile(r"^<[^>]+>:\s*")
_MAX_LINE_CHARS = 500
CUT_OFF_MARK = " \u2014"  # em dash: the reply broke off mid-way (an API error)

OVER_BUDGET_REACTION = "\N{SLEEPING SYMBOL}"
ERROR_REACTION = "\N{WARNING SIGN}"
SPAWNED_REACTION = "\N{WHITE HEAVY CHECK MARK}"  # spawned into a channel with nothing to answer yet

SPAWN_REPLIES_DEFAULT = 10
SPAWN_REPLIES_MAX = 20  # the same cap as a temp bot's `!spawn`


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        _LOG.warning("%s is not a number; using %s", name, default)
        return default


def cameo_chance(prefix: str = "JEV") -> float:
    default = _env_float("JEV_CAMEO_CHANCE", 0.01)
    chance = default if prefix == "JEV" else _env_float(f"{prefix}_CAMEO_CHANCE", default)
    return min(1.0, max(0.0, chance))


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _env_choice(name: str, choices: tuple[str, ...], default: str) -> str:
    """One of ``choices`` from the env; a typo warns and keeps the default instead of breaking every reply."""
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    if raw not in choices:
        _LOG.warning("%s=%r is not one of %s; using %s", name, raw, ", ".join(choices), default)
        return default
    return raw


def _env_copies(main: str) -> tuple[str, ...]:
    names: list[str] = []
    for raw in os.getenv("JEV_COPIES", "Jev2").split(","):
        name = raw.strip()
        if not name:
            continue
        if any(ch.isspace() for ch in name):
            _LOG.warning("JEV_COPIES name %r has a space, so `!spawn` can't call it; skipped", name)
            continue
        if name.lower() in {n.lower() for n in (main, "jev", *names)}:
            _LOG.warning("JEV_COPIES name %r is already taken; skipped", name)
            continue
        names.append(name)
    return tuple(names)


@dataclass(frozen=True)
class JevBotSettings:
    channels: frozenset[int]
    name: str = "Jev"
    context_messages: int = 5
    daily_budget: float = 2.0
    writer: WriterConfig = field(default_factory=WriterConfig)
    suggest_model: str | None = None  # None = Jev picks from its own vocabulary alone
    copies: tuple[str, ...] = ()  # names of spawn-only copies (JEV_COPIES)
    # Other bots' channels (Wendy's) where a human message gets a single drop-in reply
    # with this probability (JEV_CAMEO_CHANNELS / JEV_CAMEO_CHANCE).
    cameo_channels: frozenset[int] = frozenset()
    cameo_chance: float = 0.01
    images: bool = True

    def copy_named(self, name: str) -> JevBotSettings:
        """A spawn-only copy: the same brain under another name, with no channels (or copies) of its own."""
        return dataclasses.replace(self, name=name, channels=frozenset(), copies=(), cameo_channels=frozenset())

    @classmethod
    def from_env(cls) -> JevBotSettings:
        base = WriterConfig()
        # Off by default: with an LLM proposing every word, Jev is only a filter on another
        # model's text. Opt in with JEV_SUGGEST_MODEL=on (or a model slug).
        model = os.getenv("JEV_SUGGEST_MODEL", "off").strip()
        if model.lower() in ("1", "on", "true", "yes"):
            model = DEFAULT_SUGGEST_MODEL
        suggest_model = None if model.lower() in ("", "0", "off", "none", "false") else model
        units = _env_choice("JEV_UNITS", UNITS, base.units)
        if units == "pieces" and suggest_model is None:
            _LOG.info("JEV_UNITS=pieces: the LLM's tokens are the menu, so the suggester is on")
            suggest_model = DEFAULT_SUGGEST_MODEL
        # With a suggester, Jev is born with the 1000 commonest words (grammar is always
        # available) and may only say proposals it knows, so rarer words must be taught.
        born = 1000 if suggest_model else base.vocab_size
        writer = dataclasses.replace(
            base,
            vocab_size=max(1, int(_env_float("JEV_VOCAB_SIZE", born))),
            known_only=_env_flag("JEV_KNOWN_ONLY", bool(suggest_model)),
            fluency_check=_env_flag("JEV_FLUENCY_CHECK", True),
            min_words=int(_env_float("JEV_MIN_WORDS", base.min_words)),
            max_words=int(_env_float("JEV_MAX_WORDS", base.max_words)),
            temperature=_env_float("JEV_TEMPERATURE", base.temperature),
            top_p=_env_float("JEV_TOP_P", base.top_p),
            style=os.getenv("JEV_STYLE", base.style).strip(),
            llm_pages=max(1, int(_env_float("JEV_LLM_PAGES", base.llm_pages))),
            own_page=_env_flag("JEV_OWN_PAGE", base.own_page),
            shuffle=_env_flag("JEV_SHUFFLE", base.shuffle),
            stop=_env_choice("JEV_STOP", STOP_MODES, base.stop),
            units=units,
            no_repeat=_env_choice("JEV_NO_REPEAT", NO_REPEAT_MODES, base.no_repeat),
        )
        name = os.getenv("JEV_BOT_NAME", "Jev").strip() or "Jev"
        return cls(
            channels=frozenset(parse_id_set(os.getenv("JEV_BOT_CHANNELS"))),
            name=name,
            context_messages=max(1, int(_env_float("JEV_CONTEXT_MESSAGES", 5))),
            daily_budget=_env_float("JEV_DAILY_BUDGET_USD", 2.0),
            writer=writer,
            suggest_model=suggest_model,
            copies=_env_copies(name),
            cameo_channels=frozenset(parse_id_set(os.getenv("JEV_CAMEO_CHANNELS"))),
            cameo_chance=cameo_chance(),
            images=_env_flag("JEV_IMAGES", True),
        )

    def reachable_learned(self, learned: int) -> int:
        """How many learned words Jev can use at once (for `!jev`)."""
        if self.suggest_model:
            return learned  # proposals are checked against everything it knows
        return min(learned, max(0, self.writer.bucket_size - self.writer.vocab_size))

    @property
    def learned_limit(self) -> int:
        """How many ranked learned words to hand the writer each reply."""
        return 100_000 if self.suggest_model else self.writer.bucket_size


def _is_human(message: discord.Message) -> bool:
    return not message.author.bot and message.webhook_id is None


def chat_lines(history: list[ConversationTurn], count: int, *, include_images: bool = True) -> list[ChatLine]:
    """The last ``count`` turns as (speaker, text), the way Jev reads the chat."""
    lines = []
    recent = history[-count:]
    # One image total, taken from the newest turn containing a usable image.
    selected: dict[int, tuple[str, ...]] = {}
    if include_images:
        for i in reversed(range(len(recent))):
            for image in recent[i].images:
                prepared = prepare_image(image.data_url)
                if prepared:
                    selected[i] = (prepared,)
                    break
            if selected:
                break
    for i, turn in enumerate(recent):
        text = _NAME_PREFIX.sub("", turn.content or "", count=1).strip()
        if turn.images:
            text = f"{text} [image]".strip()
        if len(text) > _MAX_LINE_CHARS:
            text = text[: _MAX_LINE_CHARS - 1] + "\u2026"
        lines.append(ChatLine(turn.author_name or "someone", text or "[no text]", selected.get(i, ())))
    return lines


@dataclass(eq=False, slots=True)
class Visit:
    """Identity for cancellation and delivery. Restored visits have no known start ID."""

    after_message_id: int | None = None
    opener_id: int | None = None


class VisitingBot:
    """Shared channel visits, cancellation and webhook delivery for named guests."""

    avatar_file: Path | None = None
    join_on_respawn = False

    def __init__(self, bot: commands.Bot, coordinator: Any, typing_tracker: Any, settings: JevBotSettings):
        self.bot = bot
        self.coordinator = coordinator
        self.typing_tracker = typing_tracker
        self.settings = settings
        self.whitelist_channels: set[int] = set(self.settings.channels)
        self.spawns = JevSpawns(bot=self.settings.name)
        self._spawned: dict[int, int] | None = None  # channel -> replies left; loaded on first use
        self._visit_ids: dict[int, Visit] = {}
        self._visit_locks: dict[int, asyncio.Lock] = {}
        self._webhooks: dict[int, discord.Webhook | None] = {}
        self._active: dict[int, asyncio.Task] = {}
        self._cleanups: set[asyncio.Task] = set()
        self.rng = random.Random()  # cameo rolls

    async def _learn_from(self, message: discord.Message) -> None:
        """Optional per-speaker learning for Jev."""

    async def _over_budget(self, message: discord.Message) -> bool:
        return False

    async def _respond_to_history(
        self, message: discord.Message, history: list[ConversationTurn], *, visit: Visit | None
    ) -> dict | None:
        raise NotImplementedError

    # ------------------------------------------------------------ coordinator API

    def claims_channel(self, channel_id: int) -> bool:
        return self._answers_in(channel_id)

    async def receive_message(self, message: discord.Message, history: list[ConversationTurn]) -> dict | None:
        if not self._should_respond(message):
            return None
        visit = self._visit_ids.get(message.channel.id)
        if _is_human(message):  # it learns from people, not from the bots it talks to
            await self._learn_from(message)
        if not history or history[-1].message_id != message.id:
            _LOG.warning("Visiting bot: latest history turn is not message %s; skipping", message.id)
            return None
        if await self._over_budget(message):
            return None
        return await self._answer(message, history, visit)

    async def _answer(
        self, message: discord.Message, history: list[ConversationTurn], visit: Visit | None
    ) -> dict | None:
        """Reply to the history in ``message``'s channel, replacing a reply already under way there.

        Returns the posted reply (None if nothing was posted); a newer message cancels it.
        """
        channel = message.channel
        if self._visit_ids.get(channel.id) is not visit:
            return None
        await self._cancel_generation(channel.id)
        if self._visit_ids.get(channel.id) is not visit:
            return None
        recent = history[-self.settings.context_messages :]
        task = asyncio.create_task(self._respond_to_history(message, recent, visit=visit))
        self._active[channel.id] = task
        try:
            return await task
        finally:
            if self._active.get(channel.id) is task:
                self._active.pop(channel.id, None)

    async def _cancel_generation(self, channel_id: int) -> None:
        task = self._active.pop(channel_id, None)
        if task and not task.done():
            task.cancel()
            # The task's own cleanup is shielded; no need to wait for it here.
            with contextlib.suppress(asyncio.CancelledError, TimeoutError):
                await asyncio.wait_for(asyncio.shield(task), timeout=0.2)

    # ------------------------------------------------------------------ spawning

    @property
    def spawned(self) -> dict[int, int]:
        """Channels Jev was spawned into -> replies it has left there (read from the DB once)."""
        if self._spawned is None:
            self._spawned = self.spawns.active()
            self._visit_ids.update({channel_id: Visit() for channel_id in self._spawned})
            if self._spawned:
                _LOG.info("%s is still visiting %s (channel: replies left)", self.settings.name, self._spawned)
        return self._spawned

    async def spawn(self, ctx: commands.Context, replies: int) -> None:
        """`!spawn jev N`: answer in this channel, starting now, until Jev has posted ``replies`` replies."""
        channel, name = ctx.channel, self.settings.name
        if not isinstance(channel, discord.TextChannel):
            await ctx.send("This command only works in text channels.")
            return
        if not 1 <= replies <= SPAWN_REPLIES_MAX:
            await ctx.send(f"**{name}** can stay for 1 to {SPAWN_REPLIES_MAX} replies.")
            return
        if channel.id in self.whitelist_channels:
            await ctx.send(f"**{name}** already lives in this channel.")
            return
        async with self._visit_locks.setdefault(channel.id, asyncio.Lock()):
            visiting = channel.id in self.spawned
            await asyncio.to_thread(self.spawns.start, channel.id, replies, by=get_display_name(ctx.author))
            self.spawned[channel.id] = replies
            visit = self._visit_ids[channel.id] = Visit(ctx.message.id)
        _LOG.info("%s spawned in %s by %s for %d replies", name, channel.id, ctx.author, replies)
        if visiting and not self.join_on_respawn:
            await ctx.send(f"**{name}** is already here; it has {replies} replies left now.")
            return
        if visiting:
            await self._cancel_generation(channel.id)
        await self._join(ctx.message, visit)

    async def despawn(self, channel: discord.abc.Messageable) -> bool:
        """`!despawn jev`: end the visit now, dropping any reply under way; False if Jev isn't visiting."""
        async with self._visit_locks.setdefault(channel.id, asyncio.Lock()):
            if channel.id not in self.spawned:
                return False
            await self._cancel_generation(channel.id)
            await asyncio.to_thread(self.spawns.end, channel.id)
            self.spawned.pop(channel.id, None)
            self._visit_ids.pop(channel.id, None)
        return True

    async def _join(self, message: discord.Message, visit: Visit) -> None:
        """Jev's first reply after being spawned (by ``message``): to whatever was being said."""
        channel = message.channel
        history = await self.coordinator.recent_history(channel)
        if not history:
            with contextlib.suppress(discord.HTTPException):
                await message.add_reaction(SPAWNED_REACTION)
            return
        if await self._over_budget(message):
            return
        if self._visit_ids.get(channel.id) is not visit or channel.id in self._active:
            return
        answer = asyncio.ensure_future(self._answer(message, history, visit))
        try:
            await asyncio.wait({answer})
        except asyncio.CancelledError:
            answer.cancel()
            raise
        if answer.cancelled():
            return  # someone spoke before it was done: Jev answers them instead
        result = answer.result()
        if result is not None:  # the coordinator only records replies to messages it handed out
            await self.coordinator._add_response_to_history(
                channel.id, result["message_id"], result["text"], result["webhook_id"], result["bot_name"]
            )

    async def _count_reply(self, channel: discord.abc.Messageable, visit: object) -> None:
        """A reply posted where Jev was spawned uses one up; after the last one, Jev leaves."""
        async with self._visit_locks.setdefault(channel.id, asyncio.Lock()):
            if self._visit_ids.get(channel.id) is not visit:
                return
            left = await asyncio.to_thread(self.spawns.use_reply, channel.id)
            if left:
                self.spawned[channel.id] = left
                return
            self.spawned.pop(channel.id, None)
            self._visit_ids.pop(channel.id, None)
        if left == 0:
            _LOG.info("%s left %s", self.settings.name, channel.id)
            webhook = await self._webhook_for(channel)
            with contextlib.suppress(discord.HTTPException):
                if channel.id not in self._visit_ids:
                    await self._post(channel, webhook, departure_message(self.settings.name))

    # ------------------------------------------------------------------ gating

    def _answers_in(self, channel_id: int) -> bool:
        return channel_id in self.whitelist_channels or channel_id in self.spawned

    def _should_respond(self, message: discord.Message) -> bool:
        if not self._answers_in(message.channel.id):
            return self._rolls_cameo(message)
        if _is_human(message):
            if self._replies_to_another_bot(message):
                return False
        elif not self._answers_bot(message):
            return False
        if chat_utils.should_ignore_message(message.content):
            return False
        return bool(message.content.strip() or message.attachments)

    def _rolls_cameo(self, message: discord.Message) -> bool:
        """A human message in a cameo channel can trigger one guest reply."""
        if message.channel.id not in self.settings.cameo_channels or not _is_human(message):
            return False
        if chat_utils.should_ignore_message(message.content) or not (message.content.strip() or message.attachments):
            return False
        if self._replies_to_another_bot(message):  # someone answering Wendy: leave them to it
            return False
        if self.rng.random() >= self.settings.cameo_chance:
            return False
        _LOG.info("%s cameo in %s on message %s", self.settings.name, message.channel.id, message.id)
        return True

    def _answers_bot(self, message: discord.Message) -> bool:
        """Whether to answer another bot or webhook: only where the back-and-forth is sure to end.

        Where Jev was spawned its own reply count ends it, whoever the other bot
        is. In its own channels Jev has no count, so it answers only bots that
        run out of replies themselves (temp bots, a spawned Jev), never Wendy and
        the like. Never itself or the bot account it runs as (command output).
        """
        if message.author.id == self.bot.user.id or self._is_own(message):
            return False
        return message.channel.id in self.spawned or self._runs_out(message)

    def _is_own(self, message: discord.Message) -> bool:
        """Posted by this Jev: through its webhook, or under its name (its webhook may not be cached yet)."""
        own = self._webhooks.get(message.channel.id)
        if own is not None and message.webhook_id == own.id:
            return True
        return message.webhook_id is not None and message.author.name == self.settings.name

    def _runs_out(self, message: discord.Message) -> bool:
        """Posted by a temp bot or a spawned Jev: a bot with a reply count of its own."""
        webhook_id, channel_id = message.webhook_id, message.channel.id
        if webhook_id is None:
            return False
        if any(bot["webhook_id"] == webhook_id for bot in get_temp_bots_for_channel(channel_id)):
            return True
        for other in self.coordinator.bots:
            if isinstance(other, VisitingBot) and other is not self and channel_id in other.spawned:
                hook = other._webhooks.get(channel_id)
                if hook is not None and hook.id == webhook_id:
                    return True
        return False

    def _replies_to_another_bot(self, message: discord.Message) -> bool:
        """A human answering another bot's message directly: that bot should reply, not Jev."""
        resolved = message.reference.resolved if message.reference is not None else None
        if not isinstance(resolved, discord.Message):
            return False
        if not (resolved.author.bot or resolved.webhook_id is not None):
            return False
        return not self._is_own(resolved)

    # ------------------------------------------------------------------ writing

    async def aclose(self) -> None:
        pending = list(self._active.values())
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        await asyncio.gather(*self._cleanups, return_exceptions=True)

    async def _deliver_reply(
        self,
        channel: discord.abc.Messageable,
        webhook: discord.Webhook | None,
        reply: Reply | None,
        chat: list[ChatLine],
        visit: object | None,
        *,
        text: str,
        image: bytes | None = None,
        error: bool = False,
    ) -> dict | None:
        """Settle a confirmed Discord post even if the request is cancelled afterwards."""
        sent: discord.Message | None = None
        try:
            if visit is None or self._visit_ids.get(channel.id) is visit:
                sent = await self._post(channel, webhook, text, image=image)
        except discord.HTTPException:
            _LOG.exception("Visiting bot could not post its reply in channel %s", channel.id)
        finally:
            settlement = asyncio.create_task(
                self._settle_reply(channel, reply, chat, sent.id if sent else None, visit, error)
            )
            self._cleanups.add(settlement)
            settlement.add_done_callback(self._cleanups.discard)
            await asyncio.shield(settlement)
        if sent is None:
            return None
        return {
            "message_id": sent.id,
            "text": text,
            "webhook_id": webhook.id if webhook is not None else None,
            "bot_name": self.settings.name,
        }

    async def _settle_reply(
        self,
        channel: discord.abc.Messageable,
        reply: Reply | None,
        chat: list[ChatLine],
        message_id: int | None,
        visit: object | None,
        error: bool,
    ) -> None:
        if message_id is not None and visit is not None:
            try:
                await self._count_reply(channel, visit)
            except Exception:
                _LOG.exception("Visiting bot failed to settle a visit reply")

    async def _post(
        self,
        channel: discord.abc.Messageable,
        webhook: discord.Webhook | None,
        text: str,
        *,
        image: bytes | None = None,
    ) -> discord.Message | None:
        """Post ``text`` as Jev (its webhook, or the bot itself without one); nothing if empty."""
        if not text:
            return None
        kwargs = {"file": discord.File(io.BytesIO(image), filename="jev-box.png")} if image is not None else {}
        if webhook is not None:
            return await webhook.send(text, username=self.settings.name, wait=True, **kwargs)
        return await channel.send(text, **kwargs)

    # ------------------------------------------------------------------ webhook

    async def _webhook_for(self, channel: discord.abc.Messageable) -> discord.Webhook | None:
        """Find or create this bot's webhook in ``channel``, named after it (None if not allowed)."""
        if channel.id in self._webhooks:
            return self._webhooks[channel.id]
        webhook: discord.Webhook | None = None
        if isinstance(channel, discord.TextChannel):
            try:
                mine = [
                    w
                    for w in await channel.webhooks()
                    if w.name == self.settings.name and w.user is not None and w.user.id == self.bot.user.id and w.token
                ]
                if mine:
                    webhook = mine[0]
                else:
                    avatar = self.avatar_file.read_bytes() if self.avatar_file and self.avatar_file.exists() else None
                    webhook = await channel.create_webhook(
                        name=self.settings.name, avatar=avatar, reason=f"{self.settings.name} chat bot"
                    )
            except discord.Forbidden:
                _LOG.warning("Visiting bot has no Manage Webhooks in %s; posting as the bot", channel.id)
            except discord.HTTPException:
                _LOG.exception("Visiting bot could not set up a webhook in %s; posting as the bot", channel.id)
                return None  # not cached: try again next message
        self._webhooks[channel.id] = webhook
        return webhook


class JevBot(VisitingBot):
    """The word-by-word visitor, with its own vocabulary and spending ledger."""

    avatar_file = AVATAR_FILE

    def __init__(
        self, bot: commands.Bot, coordinator: Any, typing_tracker: Any, settings: JevBotSettings | None = None
    ):
        super().__init__(bot, coordinator, typing_tracker, settings or JevBotSettings.from_env())
        self.ledger = JevLedger()
        self.lexicon = Lexicon()
        self._writer: JevWriter | None = None
        w = self.settings.writer
        _LOG.info(
            "JevBot initialized (name=%s, channels=%s, cameo=%s at %.3f, units=%s, no_repeat=%s, suggest=%s, "
            "born=%d, known_only=%s, llm_pages=%d, own_page=%s, max_words=%d, stop=%s)",
            self.settings.name,
            sorted(self.whitelist_channels),
            sorted(self.settings.cameo_channels),
            self.settings.cameo_chance,
            w.units,
            w.no_repeat,
            self.settings.suggest_model or "off",
            w.vocab_size,
            w.known_only,
            w.llm_pages,
            w.own_page,
            w.max_words,
            w.stop,
        )

    async def _over_budget(self, message: discord.Message) -> bool:
        """Past today's budget: react instead of replying."""
        spent = await asyncio.to_thread(self.ledger.spent_today)
        if spent < self.settings.daily_budget:
            return False
        _LOG.info("JevBot over daily budget ($%.4f >= $%.2f)", spent, self.settings.daily_budget)
        with contextlib.suppress(discord.HTTPException):
            await message.add_reaction(OVER_BUDGET_REACTION)
        return True

    async def _learn_from(self, message: discord.Message) -> None:
        """Every human message in Jev's channels teaches it the words in it."""
        speaker = get_display_name(message.author)
        text = chat_utils.clean_mentions(message, self.bot)
        try:
            new = await asyncio.to_thread(self.lexicon.learn, text, speaker=speaker, channel_id=message.channel.id)
        except Exception:
            _LOG.exception("JevBot could not learn from message %s", message.id)
            return
        if new:
            _LOG.info("Jev learned %s from %s", new, speaker)

    def _get_writer(self) -> JevWriter:
        if self._writer is None:
            model = self.settings.suggest_model
            self._writer = make_writer(
                DecisionsClient(),
                name=self.settings.name,
                config=self.settings.writer,
                suggester=NextWordSuggester(model=model) if model else None,
            )
        return self._writer

    async def aclose(self) -> None:
        await super().aclose()
        if self._writer is not None:
            await self._writer.client.aclose()
            if self._writer.suggester is not None:
                await self._writer.suggester.aclose()
            self._writer = None

    async def _respond_to_history(
        self, message: discord.Message, history: list[ConversationTurn], *, visit: object | None
    ) -> dict | None:
        chat = await asyncio.to_thread(
            chat_lines, history, self.settings.context_messages, include_images=self.settings.images
        )
        return await self._write_and_send(message, chat, visit=visit)

    async def _write_and_send(
        self, message: discord.Message, chat: list[ChatLine], *, visit: object | None = None
    ) -> dict | None:
        """Write the whole reply behind a typing indicator, then post it once."""
        channel = message.channel
        webhook = await self._webhook_for(channel)
        draft = Reply()
        annotation: bytes | None = None

        try:
            cleared_at = await asyncio.to_thread(get_channel_clear_time, channel.id)
            since = datetime.fromtimestamp(cleared_at, timezone.utc) if cleared_at is not None else None
            learned = await asyncio.to_thread(self.lexicon.ranked, self.settings.learned_limit, since=since)
            async with channel.typing():
                writer = self._get_writer()
                visual = await image_response(writer.client, chat, draft) if any(line.images for line in chat) else None
                if visual is None:
                    reply = await writer.write(chat, draft=draft, learned=learned)
                else:
                    reply = draft
                    _, annotation = visual
                # Don't talk over someone mid-message (if they send, this task is cancelled).
                await self.typing_tracker.wait_until_quiet(channel.id, self.bot.user.id)
        except asyncio.CancelledError:
            # Someone spoke first. Nothing was posted, but the words Jev picked were paid for.
            cleanup = asyncio.create_task(self._log_interrupted(channel.id, chat, draft))
            self._cleanups.add(cleanup)
            cleanup.add_done_callback(self._cleanups.discard)
            raise
        except (JevError, discord.HTTPException):
            _LOG.exception("JevBot failed to write a reply in channel %s", channel.id)
            partial = await self._deliver_reply(
                channel, webhook, draft, chat, visit, text=draft.text + CUT_OFF_MARK if draft.text else "", error=True
            )
            with contextlib.suppress(discord.HTTPException):
                await message.add_reaction(ERROR_REACTION)
            return partial

        _LOG.info(
            "Jev wrote %r (%d words, %s, %d calls, $%.4f, %.1fs)",
            reply.text,
            len(reply.words),
            reply.stop_reason,
            reply.usage.calls,
            reply.usage.cost,
            reply.usage.seconds,
        )
        return await self._deliver_reply(channel, webhook, reply, chat, visit, text=reply.text, image=annotation)

    async def _settle_reply(self, channel, reply, chat, message_id, visit, error) -> None:
        try:
            await asyncio.to_thread(
                self.ledger.record,
                reply,
                chat,
                channel_id=channel.id,
                message_id=message_id,
                stop_reason="error" if error else None,
            )
        except Exception:
            _LOG.exception("JevBot failed to record reply usage")
        await super()._settle_reply(channel, reply, chat, message_id, visit, error)

    async def _log_interrupted(self, channel_id: int, chat: list[ChatLine], draft: Reply) -> None:
        try:
            await asyncio.to_thread(
                self.ledger.record, draft, chat, channel_id=channel_id, message_id=None, stop_reason="interrupted"
            )
        except Exception:
            _LOG.exception("JevBot failed to log an interrupted reply")
