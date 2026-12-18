"""Chat coordinator - maintains history and broadcasts events to bots."""

import asyncio
import logging
import os
import random
import time
from collections import deque
from collections.abc import Callable

import discord
from discord.ext import commands

from hollingsbot.cogs import chat_utils
from hollingsbot.cogs.conversation import ConversationTurn
from hollingsbot.cogs.typing_tracker import TypingTracker
from hollingsbot.prompt_db import get_channel_clear_point, set_channel_clear_point

# Summarization imports
from hollingsbot.summarization import (
    CachedMessage,
    Summarizer,
    SummaryCache,
    SummaryWorker,
)
from hollingsbot.text_generators.anthropic import AnthropicTextGenerator
from hollingsbot.utils.discord_utils import get_display_name

_LOG = logging.getLogger(__name__)
_HISTORY_IMAGE_TIMEOUT = 3.0  # historical pixels are optional; don't hold new replies behind them
_HISTORY_RETRY_DELAY = 15.0


class _SummarizerLLM:
    """Adapter to use AnthropicTextGenerator with Summarizer."""

    def __init__(self, model: str = "claude-haiku-4-5"):
        self._gen = AnthropicTextGenerator(model=model)

    async def generate(self, prompt: str) -> str:
        return await self._gen.generate(prompt)


# Response callback type: bot instance, response text, webhook_id for temp bots
ResponseCallback = Callable[[object, str, int | None], None]


class ChatCoordinator(commands.Cog):
    """Central coordinator for multi-bot chat system.

    Maintains single source of truth for conversation history and broadcasts
    messages to registered bot instances.
    """

    def __init__(self, bot: commands.Bot):
        self.bot = bot

        # History management
        history_limit = int(os.getenv("LLM_HISTORY_LIMIT", "50"))
        self.channel_histories: dict[int, deque[ConversationTurn]] = {}
        self.history_limit = history_limit
        self._history_locks: dict[int, asyncio.Lock] = {}
        self._warmed_channels: set[int] = set()
        self._warming_tasks: dict[int, asyncio.Task] = {}
        self._history_retry_at: dict[int, float] = {}

        # Message processing locks (prevent concurrent on_message per channel)
        self._processing_locks: dict[int, asyncio.Lock] = {}

        # Typing tracker for typing-aware responses
        self.typing_tracker = TypingTracker()

        # Registered bots
        self.bots: list[object] = []

        # Track active message processing per channel
        self._active_message_tasks: dict[int, set[asyncio.Task]] = {}

        # Strong references to fire-and-forget summarization tasks (asyncio
        # only keeps weak references; without this they can be GC'd mid-run)
        self._summary_tasks: set[asyncio.Task] = set()

        # Summarization setup (uses shared DB from prompt_db)
        self.summary_enabled = os.getenv("LLM_SUMMARY_ENABLED", "0") == "1"
        if self.summary_enabled:
            self.summary_cache = SummaryCache()  # Uses DB_PATH from prompt_db
            summary_model = os.getenv("LLM_SUMMARY_MODEL", "claude-haiku-4-5")
            self.summarizer = Summarizer(_SummarizerLLM(summary_model))
            self.summary_worker = SummaryWorker(self.summary_cache, self.summarizer)
            self.summary_char_limit = int(os.getenv("LLM_SUMMARY_CHAR_LIMIT", "8000"))
            _LOG.info("Summarization enabled with model=%s", summary_model)
        else:
            self.summary_cache = None
            self.summarizer = None
            self.summary_worker = None
            self.summary_char_limit = 8000
            _LOG.info("Summarization disabled")

        _LOG.info("ChatCoordinator initialized with history_limit=%d", history_limit)

    def register_bot(self, bot_instance: object) -> None:
        """Register a bot instance to receive message events."""
        self.bots.append(bot_instance)
        bot_name = bot_instance.__class__.__name__
        _LOG.info(f"Registered bot: {bot_name}")

    async def cog_unload(self) -> None:
        """Finish cancellation before a reload creates replacement workers."""
        pending = [task for channel_tasks in self._active_message_tasks.values() for task in channel_tasks]
        pending.extend(self._warming_tasks.values())
        pending.extend(self._summary_tasks)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        for instance in self.bots:
            close = getattr(instance, "aclose", None)
            if close is not None:
                try:
                    await close()
                except Exception:
                    _LOG.exception("Failed to close %s", type(instance).__name__)

    # ==================== Generation Cancellation ====================

    async def _cancel_all_generations(self, channel_id: int, *, include_openings: bool = False) -> None:
        """Cancel all active bot generations in a channel.

        This is called when a new message arrives to ensure we only respond
        to the latest message.
        """
        # Bot/webhook events can overlap human-triggered replies. Keep ownership
        # of all live handlers rather than allowing the latest event to hide one.
        pending = [task for task in self._active_message_tasks.get(channel_id, ()) if not task.done()]
        if pending:
            _LOG.info(f"Cancelling previous message processing in channel {channel_id}")
            for task in pending:
                task.cancel()
            await asyncio.wait(pending, timeout=0.1)

        # Ask each bot to cancel its generation for this channel
        for bot_instance in self.bots:
            if hasattr(bot_instance, "_cancel_generation"):
                try:
                    await bot_instance._cancel_generation(channel_id)
                except Exception:
                    _LOG.exception(f"Error cancelling generation for {bot_instance.__class__.__name__}")
            cancel_openings = getattr(bot_instance, "_cancel_openings", None) if include_openings else None
            if cancel_openings is not None:
                await cancel_openings(channel_id)

    # ==================== History Management ====================

    def _history_for_channel(self, channel_id: int) -> deque[ConversationTurn]:
        """Get or create history deque for a channel."""
        if channel_id not in self.channel_histories:
            self.channel_histories[channel_id] = deque(maxlen=self.history_limit)
        return self.channel_histories[channel_id]

    def _lock_for_channel(self, channel_id: int) -> asyncio.Lock:
        """Get or create async lock for a channel."""
        lock = self._history_locks.get(channel_id)
        if lock is None:
            lock = asyncio.Lock()
            self._history_locks[channel_id] = lock
        return lock

    async def clear_history(self, channel_id: int, up_to_message_id: int) -> None:
        """Forget the channel's chat up to and including ``up_to_message_id`` (`!clear`), for good.

        Replies being written from the old chat are cancelled, and the clear point is saved,
        so a restart's backfill from Discord skips everything before it too.
        """
        async with self._processing_lock_for_channel(channel_id):
            await self._cancel_all_generations(channel_id, include_openings=True)
            cutoff = await asyncio.to_thread(set_channel_clear_point, channel_id, up_to_message_id)
            async with self._lock_for_channel(channel_id):
                history = self._history_for_channel(channel_id)
                kept = [t for t in history if t.message_id is not None and t.message_id > cutoff]
                history.clear()
                history.extend(kept)

    async def recent_history(self, channel: discord.abc.Messageable) -> list[ConversationTurn]:
        """A copy of the channel's history, backfilled from Discord first if nothing has been said here yet.

        For a bot that speaks unprompted (Jev's first reply when it's spawned).
        """
        await self._ensure_channel_warm(channel)
        async with self._lock_for_channel(channel.id):
            return list(self._history_for_channel(channel.id))

    def _processing_lock_for_channel(self, channel_id: int) -> asyncio.Lock:
        """Get or create message processing lock for a channel."""
        lock = self._processing_locks.get(channel_id)
        if lock is None:
            lock = asyncio.Lock()
            self._processing_locks[channel_id] = lock
        return lock

    async def _ensure_channel_warm(self, channel: discord.abc.Messageable) -> None:
        """Warm up channel history by backfilling from Discord.

        Concurrent callers for the same channel share a single warming task
        and wait for it - marking the channel warm before the (slow) backfill
        completes would let later messages append mid-warm, producing
        duplicated and out-of-order history.
        """
        channel_id = channel.id
        if channel_id in self._warmed_channels:
            return
        if time.monotonic() < self._history_retry_at.get(channel_id, 0):
            return

        task = self._warming_tasks.get(channel_id)
        if task is None:
            task = asyncio.create_task(self._warm_channel(channel))
            self._warming_tasks[channel_id] = task

        # Shield so a cancelled message handler doesn't cancel the shared warm.
        await asyncio.shield(task)

    async def _warm_channel(self, channel: discord.abc.Messageable) -> None:
        """Do the actual history backfill for a channel."""
        channel_id = channel.id
        _LOG.info("Warming channel %s history", channel_id)

        try:
            if not isinstance(channel, discord.TextChannel | discord.Thread | discord.DMChannel):
                self._warmed_channels.add(channel_id)
                return

            clear_point = await asyncio.to_thread(get_channel_clear_point, channel_id)
            messages = []
            async for msg in channel.history(limit=self.history_limit * 3):
                if clear_point is not None and msg.id <= clear_point:
                    break  # newest first: everything from here back was `!clear`ed
                messages.append(msg)
            messages.reverse()

            backfill = {}
            for msg in messages:
                if msg.author.bot and msg.author.id != self.bot.user.id and not msg.webhook_id:
                    continue
                if self._is_command_message(msg):
                    continue
                turn = await self._build_history_turn(msg)
                if turn:
                    backfill[msg.id] = turn
            async with self._lock_for_channel(channel_id):
                # Clear may have completed while the fetch or attachment work ran.
                cutoff = await asyncio.to_thread(get_channel_clear_point, channel_id) or 0
                history = self._history_for_channel(channel_id)
                # A retry can follow messages processed during the cooldown.
                # Prefer their full live turns and merge the backlog in order.
                backfill.update({turn.message_id: turn for turn in history if turn.message_id is not None})
                history.clear()
                history.extend(backfill[mid] for mid in sorted(backfill) if mid > cutoff)
            self._warmed_channels.add(channel_id)
            self._history_retry_at.pop(channel_id, None)
            _LOG.info("Warmed channel %s with %d messages", channel_id, len(messages))
        except Exception:
            self._history_retry_at[channel_id] = time.monotonic() + _HISTORY_RETRY_DELAY
            _LOG.exception("Failed to warm channel %s", channel_id)
        finally:
            self._warming_tasks.pop(channel_id, None)

    def _is_command_message(self, message: discord.Message) -> bool:
        from hollingsbot.cogs.gif_chain import GifReplyChainCog
        from hollingsbot.cogs.image_gen_cog import ImageGenCog

        if chat_utils.should_ignore_message(message.content):
            return True
        image_cog = self.bot.get_cog("ImageGenCog")
        if isinstance(image_cog, ImageGenCog) and image_cog._image_request(message) is not None:
            return True
        gif_cog = self.bot.get_cog("GifReplyChainCog")
        return isinstance(gif_cog, GifReplyChainCog) and gif_cog._validate_gif_request(message)

    async def _build_history_turn(self, message: discord.Message) -> ConversationTurn | None:
        """Build a lightweight turn for history warming (placeholders for attachments)."""
        # Always store as "user" - bots will translate to their own perspective
        role = "user"

        display = get_display_name(message.author)
        base_text = chat_utils.clean_mentions(message, self.bot).strip()

        # For history warming, use placeholders instead of full text attachments
        placeholders = [
            f"[uploaded file {att.filename} removed]"
            for att in message.attachments
            if chat_utils.is_text_attachment(att)
        ]

        # Keep historical text even when an old CDN download stalls.
        try:
            images = await asyncio.wait_for(
                chat_utils.collect_image_attachments(message), timeout=_HISTORY_IMAGE_TIMEOUT
            )
        except asyncio.TimeoutError:
            _LOG.warning("Skipping slow historical images on message %s", message.id)
            images = []

        # Build simple content
        content = f"<{display}>: {base_text}"
        for placeholder in placeholders:
            content += f"\n{placeholder}"

        return ConversationTurn(
            role=role,
            content=content,
            images=images,
            message_id=message.id,
            author_id=message.author.id,
            author_name=display,
            webhook_id=message.webhook_id,
        )

    # ==================== Message Processing ====================

    @commands.Cog.listener()
    async def on_typing(self, channel: discord.abc.Messageable, user: discord.User | discord.Member, when) -> None:
        """Handle typing events and forward to the typing tracker."""
        await self.typing_tracker.on_typing(channel, user, when)

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message) -> None:
        """Handle incoming messages and let bots respond."""
        # Ignore DMs
        if not message.guild:
            return

        # Ignore empty messages
        if not message.content.strip() and not message.attachments:
            return

        # Ignore bot commands and image generation prompts
        if self._is_command_message(message):
            return

        channel_id = message.channel.id

        # Serialize preparation through registration, but release the lock
        # before waiting for a reply so the next message can cancel it.
        async with self._processing_lock_for_channel(channel_id):
            task = await self._prepare_response(message)
        if task is None:
            return
        try:
            await task
        except asyncio.CancelledError:
            _LOG.info("Message processing cancelled for channel %s", channel_id)
        finally:
            active = self._active_message_tasks.get(channel_id)
            if active is not None:
                active.discard(task)
                if not active:
                    self._active_message_tasks.pop(channel_id, None)

    async def _prepare_response(self, message: discord.Message) -> asyncio.Task | None:
        """Prepare history and register its response before the next event proceeds."""
        channel_id = message.channel.id
        clear_point = await asyncio.to_thread(get_channel_clear_point, channel_id)
        if clear_point is not None and message.id <= clear_point:
            return None

        # Cancel any active generations ONLY for human messages (not bot responses)
        if not message.author.bot and not message.webhook_id:
            await self._cancel_all_generations(channel_id)

        # Ensure channel is warmed
        await self._ensure_channel_warm(message.channel)

        # Prepare the full turn and add to raw history
        lock = self._lock_for_channel(channel_id)
        async with lock:
            turn = await self._prepare_full_turn(message)
            if turn:
                history = self._history_for_channel(channel_id)

                # Check if this message is already in history (avoid duplicates)
                already_in_history = any(t.message_id == message.id for t in history if t.message_id is not None)

                if not already_in_history:
                    history.append(turn)
                    content_preview = (turn.content or "")[:80]
                    _LOG.info(
                        f"Added to history: role={turn.role}, author_name='{turn.author_name}', "
                        f"content_preview={content_preview}..."
                    )

                    # Cache message for summarization and trigger background summarization
                    if self.summary_enabled and self.summary_cache:
                        self._cache_message_for_summary(turn, channel_id)
                        await self.trigger_summarization(channel_id)
                else:
                    _LOG.info(f"Message {message.id} already in history, skipping")

                # Get snapshot for bots to use
                snapshot = list(history)

        # Register while still holding the processing lock.
        if turn:
            task = asyncio.create_task(self._try_bot_responses(channel_id, message, snapshot))
            self._active_message_tasks.setdefault(channel_id, set()).add(task)
            return task
        return None

    async def _try_bot_responses(
        self, channel_id: int, message: discord.Message, snapshot: list[ConversationTurn]
    ) -> None:
        """Try to get a response from bots (can be cancelled)."""
        bots = self._bots_in_turn_order(channel_id)

        for bot_instance in bots:
            try:
                if hasattr(bot_instance, "receive_message"):
                    _LOG.info(f"Trying {bot_instance.__class__.__name__}...")
                    response_data = await bot_instance.receive_message(message, snapshot)

                    if response_data:
                        await self._add_response_to_history(
                            channel_id,
                            response_data["message_id"],
                            response_data["text"],
                            response_data.get("webhook_id"),
                            response_data["bot_name"],
                        )
                        _LOG.info(f"{bot_instance.__class__.__name__} responded, stopping")
                        break
                    else:
                        _LOG.info(f"{bot_instance.__class__.__name__} declined to respond")
            except asyncio.CancelledError:
                _LOG.info(f"{bot_instance.__class__.__name__} generation cancelled")
                raise
            except Exception:
                _LOG.exception(f"Error calling {bot_instance.__class__.__name__}")

    def _bots_in_turn_order(self, channel_id: int) -> list[object]:
        """Random order, except a bot that claims this channel goes first.

        Every bot answers an @mention anywhere, so without this a mention in a
        channel dedicated to one bot would go to whichever bot shuffled first.
        Only bots that implement ``claims_channel`` take part, so channels
        nobody claims keep the plain random order.
        """
        bots = list(self.bots)
        random.shuffle(bots)
        return sorted(bots, key=lambda b: not (hasattr(b, "claims_channel") and b.claims_channel(channel_id)))

    async def _prepare_full_turn(self, message: discord.Message) -> ConversationTurn | None:
        """Prepare a full conversation turn with all content."""
        # Always store as "user" - bots will translate to their own perspective
        role = "user"

        display = get_display_name(message.author)

        # Build reply hint and collect reply images
        hint, reply_images = await chat_utils.build_reply_hint(message, self.bot, self.channel_histories)

        base_text = chat_utils.clean_mentions(message, self.bot).strip()

        # Collect text attachments (full content + placeholders)
        _text_blocks, placeholders = await chat_utils.collect_text_attachments_full(message)

        # Build message text
        prefixed = chat_utils.build_user_message_text(display, hint, base_text)

        # For history, use placeholders
        history_text = prefixed
        for placeholder in placeholders:
            history_text += f"\n{placeholder}"

        # Extract URL metadata (text only - the images are never used here, and
        # downloading them stalls the event loop while the history lock is held)
        _, _, history_metadata = await chat_utils.extract_url_images(base_text, download_images=False)
        if history_metadata:
            history_text += f"\n\n{history_metadata}"

        # Collect images for LLM context
        current_images = await chat_utils.collect_image_attachments(message)
        merged_images = reply_images + current_images

        return ConversationTurn(
            role=role,
            content=history_text,
            images=merged_images,
            message_id=message.id,
            author_id=message.author.id,
            author_name=display,
            webhook_id=message.webhook_id,
        )

    # ==================== Response History Management ====================

    async def _add_response_to_history(
        self,
        channel_id: int,
        message_id: int,
        text: str,
        webhook_id: int | None,
        bot_name: str,
    ) -> None:
        """Add a bot response to the channel history."""
        lock = self._lock_for_channel(channel_id)
        async with lock:
            history = self._history_for_channel(channel_id)

            # Check if already in history
            already_in_history = any(t.message_id == message_id for t in history if t.message_id is not None)

            if not already_in_history:
                # Store as "user" - each bot will translate to their own perspective
                turn = ConversationTurn(
                    role="user",
                    content=text,
                    images=[],
                    message_id=message_id,
                    author_id=self.bot.user.id,
                    author_name=bot_name,
                    webhook_id=webhook_id,
                )
                history.append(turn)
                text_preview = (text or "")[:80]
                _LOG.info(
                    f"Added bot response to history: bot={bot_name}, message_id={message_id}, text={text_preview}..."
                )

                # Cache for summarization and trigger background summarization
                if self.summary_enabled and self.summary_cache:
                    self._cache_message_for_summary(turn, channel_id)
                    await self.trigger_summarization(channel_id)

    async def _send_response_to_channel(
        self,
        channel: discord.TextChannel,
        text: str,
        svg_files: list[discord.File],
        webhook_id: int | None = None,
    ) -> list[discord.Message]:
        """Send response to Discord channel, handling webhooks and long messages."""
        sent: list[discord.Message] = []

        # If webhook_id provided, send via webhook
        webhook: discord.Webhook | None = None
        webhook_name = None
        if webhook_id:
            from hollingsbot.prompt_db import get_temp_bot_by_webhook_id

            temp_bot = get_temp_bot_by_webhook_id(webhook_id)
            if temp_bot:
                try:
                    webhook = await self.bot.fetch_webhook(webhook_id)
                    webhook_name = temp_bot["name"]
                except (discord.NotFound, discord.Forbidden):
                    _LOG.warning(f"Failed to fetch webhook {webhook_id}, falling back")
                    webhook = None

        # Split long responses into multiple messages instead of dumping a
        # .txt attachment nobody opens.
        for chunk in chat_utils.chunk_message(text):
            if webhook:
                msg = await webhook.send(chunk, username=webhook_name, wait=True)
            else:
                msg = await channel.send(chunk)
            sent.append(msg)

        # Send SVG files
        if svg_files:
            for svg_file in svg_files:
                if webhook:
                    msg = await webhook.send(file=svg_file, username=webhook_name, wait=True)
                else:
                    msg = await channel.send(file=svg_file)
                sent.append(msg)

        return sent

    # ==================== Summarization ====================

    def _cache_message_for_summary(self, turn: ConversationTurn, channel_id: int) -> None:
        """Cache a conversation turn for summarization."""
        if not self.summary_cache or not turn.message_id:
            return

        try:
            cached = CachedMessage(
                channel_id=channel_id,
                message_id=turn.message_id,
                author_id=turn.author_id or 0,
                author_name=turn.author_name or "Unknown",
                content=turn.content,
                timestamp=int(time.time()),
                has_images=bool(turn.images),
                has_attachments=False,
            )
            self.summary_cache.cache_message(cached)
            _LOG.debug("Cached message %d for summarization", turn.message_id)
        except Exception:
            _LOG.exception("Failed to cache message for summarization")

    async def trigger_summarization(self, channel_id: int) -> None:
        """Trigger background summarization for a channel (non-blocking)."""
        if not self.summary_enabled or not self.summary_worker:
            return

        try:
            # Run in background, don't wait (but keep a strong reference)
            task = asyncio.create_task(self.summary_worker.trigger_summarization(channel_id))
            self._summary_tasks.add(task)
            task.add_done_callback(self._summary_tasks.discard)
        except Exception:
            _LOG.exception("Failed to trigger summarization for channel %d", channel_id)


async def setup(bot: commands.Bot) -> None:
    """Setup function for loading the cog."""
    coordinator = ChatCoordinator(bot)
    await bot.add_cog(coordinator)

    # Import and register bots
    from hollingsbot.cogs.chat_bots.gemini_bot import GeminiBot
    from hollingsbot.cogs.chat_bots.grok_bot import GrokBot
    from hollingsbot.cogs.chat_bots.jev_bot import JevBot
    from hollingsbot.cogs.chat_bots.llama_bot import LlamaBot
    from hollingsbot.cogs.chat_bots.relic_bot import RelicBot
    from hollingsbot.cogs.chat_bots.temp_bot import TempBotManager

    # Initialize bots with typing tracker
    temp_bot_manager = TempBotManager(bot, coordinator, coordinator.typing_tracker)
    grok = GrokBot(bot, coordinator, coordinator.typing_tracker)
    llama = LlamaBot(bot, coordinator, coordinator.typing_tracker)
    gemini = GeminiBot(bot, coordinator, coordinator.typing_tracker)
    jev = JevBot(bot, coordinator, coordinator.typing_tracker)
    # Spawn-only copies (`!spawn jev2`): the same brain under other names, so Jevs can talk to each other
    jev_copies = [
        JevBot(bot, coordinator, coordinator.typing_tracker, jev.settings.copy_named(name))
        for name in jev.settings.copies
    ]

    # Register with coordinator
    coordinator.register_bot(temp_bot_manager)
    coordinator.register_bot(grok)
    coordinator.register_bot(llama)
    coordinator.register_bot(gemini)
    coordinator.register_bot(jev)
    for jev_copy in jev_copies:
        coordinator.register_bot(jev_copy)
    coordinator.register_bot(RelicBot(bot, coordinator, coordinator.typing_tracker))

    _LOG.info("Chat system initialized with all bots")
