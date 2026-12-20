"""Exercise immediate starboard sends and the one-minute undo window."""

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import discord
import pytest

from hollingsbot import prompt_db
from hollingsbot.cogs.starboard import Starboard

NOW = datetime(2026, 12, 19, tzinfo=timezone.utc)
POST = discord.utils.time_snowflake(NOW)


def reaction(user_id=10):
    return SimpleNamespace(
        guild_id=1,
        channel_id=4,
        message_id=3,
        user_id=user_id,
        emoji=discord.PartialEmoji(name="⭐"),
        type=discord.enums.ReactionType.normal,
    )


def reactions(*uids, burst=False):
    async def users(*, type):
        assert type == (discord.enums.ReactionType.burst if burst else discord.enums.ReactionType.normal)
        for uid in uids:
            yield SimpleNamespace(id=uid, bot=uid == 99)

    return [
        SimpleNamespace(
            emoji="⭐", users=users, normal_count=0 if burst else len(uids), burst_count=len(uids) if burst else 0
        )
    ]


@pytest.fixture
def room(monkeypatch, tmp_path):
    monkeypatch.setenv("STARBOARD_CHANNEL_ID", "2")
    monkeypatch.setattr(prompt_db, "DB_PATH", tmp_path / "starboard.db")
    clock = Mock(return_value=NOW)
    monkeypatch.setattr(discord.utils, "utcnow", clock)
    source = SimpleNamespace(
        id=3,
        author=SimpleNamespace(bot=True, id=7, name="Relic"),
        reactions=reactions(10),
        channel=SimpleNamespace(id=4),
        jump_url="url",
        content="hello",
        attachments=[],
        embeds=[],
    )
    channel = Mock(id=2)
    delete = channel.get_partial_message.return_value.delete = AsyncMock()

    def make():
        cog = Starboard(Mock())
        cog._is_valid_reactor = Mock(return_value=True)
        cog._resolve_channel = AsyncMock(return_value=channel)
        cog._validate_starboard_channel = Mock(return_value=True)
        cog._fetch_message_safely = AsyncMock(return_value=source)
        cog._send_to_starboard = AsyncMock(return_value=SimpleNamespace(id=POST))
        return cog

    return SimpleNamespace(board=make(), restart=make, source=source, channel=channel, delete=delete, clock=clock)


@pytest.mark.parametrize("remove", ["on_raw_reaction_remove", "on_raw_reaction_clear", "on_raw_reaction_clear_emoji"])
async def test_immediate_post_then_undo_and_repost(room, remove):
    board = room.board
    await asyncio.wait_for(board.on_raw_reaction_add(reaction()), 2)
    board._send_to_starboard.assert_awaited_once()
    assert prompt_db.recent_starboard_posts(2, 10) == [(3, POST)]
    room.clock.return_value = NOW + timedelta(seconds=59)
    room.source.reactions = []
    await getattr(board, remove)(reaction())
    room.channel.get_partial_message.assert_called_once_with(POST)
    room.delete.assert_awaited_once()
    assert not prompt_db.recent_starboard_posts(2, 10)
    room.source.reactions = reactions(11)
    await board.on_raw_reaction_add(reaction(11))
    assert board._send_to_starboard.await_count == 2


@pytest.mark.parametrize("seconds", [15, 60, 90])
async def test_restart_preserves_original_deadline(room, seconds):
    await room.board.on_raw_reaction_add(reaction())
    room.clock.return_value = NOW + timedelta(seconds=seconds)
    board = room.restart()
    await board.cog_load()
    await board.on_raw_reaction_add(reaction())
    board._send_to_starboard.assert_not_awaited()
    room.source.reactions = []
    await board.on_raw_reaction_remove(reaction())
    assert room.delete.await_count == int(seconds < 60)


@pytest.mark.parametrize("burst", [True, False])
async def test_only_last_human_removal_undoes_post(room, burst):
    await room.board.on_raw_reaction_add(reaction())
    room.source.reactions = reactions(99, 11, burst=burst)
    await room.board.on_raw_reaction_remove(reaction())
    room.delete.assert_not_awaited()
    room.source.reactions = reactions(99)
    await room.board.on_raw_reaction_remove(reaction(11))
    room.delete.assert_awaited_once()


async def test_remove_during_send_deletes_once(room):
    board = room.board
    entered, resume = asyncio.Event(), asyncio.Event()

    async def send(*args):
        entered.set()
        await resume.wait()
        return SimpleNamespace(id=POST)

    board._send_to_starboard.side_effect = send
    first = asyncio.create_task(board.on_raw_reaction_add(reaction()))
    await asyncio.wait_for(entered.wait(), 2)
    duplicate = asyncio.create_task(board.on_raw_reaction_add(reaction()))
    room.source.reactions = []
    undo = asyncio.create_task(board.on_raw_reaction_remove(reaction()))
    await asyncio.sleep(0)
    resume.set()
    await asyncio.gather(first, duplicate, undo)
    board._send_to_starboard.assert_awaited_once()
    room.delete.assert_awaited_once()


async def test_failed_delete_keeps_mapping_and_blocks_duplicates(room):
    board = room.board
    await board.on_raw_reaction_add(reaction())
    room.source.reactions = []
    room.delete.side_effect = discord.Forbidden(Mock(status=403, reason="Forbidden"), "denied")
    await board.on_raw_reaction_remove(reaction())
    assert prompt_db.recent_starboard_posts(2, 10) == [(3, POST)]
    room.source.reactions = reactions(10)
    await board.on_raw_reaction_add(reaction())
    board._send_to_starboard.assert_awaited_once()


async def test_failed_delivery_can_be_retried(room):
    board = room.board
    board._send_to_starboard.side_effect = [None, SimpleNamespace(id=POST)]
    await board.on_raw_reaction_add(reaction())
    assert not prompt_db.recent_starboard_posts(2, 10)
    await board.on_raw_reaction_add(reaction())
    assert prompt_db.recent_starboard_posts(2, 10) == [(3, POST)]


async def test_removed_before_lookup_skips_post(room):
    await room.board.on_raw_reaction_add(reaction(12))
    room.board._send_to_starboard.assert_not_awaited()
