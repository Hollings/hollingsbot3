"""Starboard suppresses duplicates but allows retries after failed delivery."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import discord
import pytest

from hollingsbot.cogs import starboard
from hollingsbot.cogs.starboard import Starboard


@pytest.fixture
def board(monkeypatch):
    async def wait(seconds):
        assert seconds == 60
        await asyncio.sleep(0)

    monkeypatch.setattr(starboard, "asyncio", SimpleNamespace(sleep=wait))
    monkeypatch.setenv("STARBOARD_CHANNEL_ID", "2")
    cog = Starboard(Mock())
    cog._is_valid_reactor = Mock(return_value=True)
    cog._is_channel_eligible = Mock(return_value=True)
    cog._resolve_channel = AsyncMock(return_value=SimpleNamespace(id=2))
    cog._validate_starboard_channel = Mock(return_value=True)

    async def users(**kwargs):
        for uid in (10, 11):
            yield SimpleNamespace(id=uid)

    reactions = [SimpleNamespace(emoji="⭐", users=users)]
    cog._fetch_message_safely = AsyncMock(
        return_value=SimpleNamespace(id=3, author=SimpleNamespace(bot=True), reactions=reactions)
    )
    cog._send_to_starboard = AsyncMock(return_value=SimpleNamespace(id=5))
    cog._log_starboard_entry = Mock()
    return cog


def reaction(user_id=10):
    return SimpleNamespace(
        guild_id=1,
        channel_id=4,
        message_id=3,
        user_id=user_id,
        emoji=discord.PartialEmoji(name="⭐"),
        type=discord.enums.ReactionType.normal,
    )


@pytest.mark.parametrize("remove", ["on_raw_reaction_remove", "on_raw_reaction_clear", "on_raw_reaction_clear_emoji"])
async def test_undone_reaction_never_posts(board, remove):
    pending = asyncio.create_task(board.on_raw_reaction_add(reaction()))
    await asyncio.sleep(0)
    board._send_to_starboard.assert_not_awaited()
    await getattr(board, remove)(reaction())
    await pending
    board._send_to_starboard.assert_not_awaited()
    board._log_starboard_entry.assert_not_called()
    await board.on_raw_reaction_add(reaction())
    board._send_to_starboard.assert_awaited_once()


async def test_missed_removal_cannot_use_another_users_reaction(board):
    await board.on_raw_reaction_add(reaction(12))
    board._send_to_starboard.assert_not_awaited()
    await board.on_raw_reaction_add(reaction(11))
    board._send_to_starboard.assert_awaited_once()
    assert board._log_starboard_entry.call_args.args[0].user_id == 11


async def test_readd_during_lookup_cannot_revive_first_timer(board):
    entered, resume, release_second = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def users(**kwargs):
        if not entered.is_set():
            entered.set()
            await resume.wait()
        else:
            await release_second.wait()
        yield SimpleNamespace(id=10)

    board._fetch_message_safely.return_value.reactions[0].users = users
    first = asyncio.create_task(board.on_raw_reaction_add(reaction()))
    await entered.wait()
    await board.on_raw_reaction_remove(reaction())
    second = asyncio.create_task(board.on_raw_reaction_add(reaction()))
    await asyncio.sleep(0)
    assert board._fetch_message_safely.await_count == 1
    resume.set()
    await first
    board._send_to_starboard.assert_not_awaited()
    release_second.set()
    await second
    board._send_to_starboard.assert_awaited_once()


async def test_failed_delivery_can_be_retried(board):
    board._send_to_starboard = AsyncMock(side_effect=[None, SimpleNamespace(id=5)])
    await board.on_raw_reaction_add(reaction())
    assert 3 not in board._seen_message_ids
    await board.on_raw_reaction_add(reaction())
    assert 3 in board._seen_message_ids
    board._log_starboard_entry.assert_called_once()


async def test_concurrent_reactions_post_once(board):
    entered, resume = asyncio.Event(), asyncio.Event()

    async def send(*args):
        entered.set()
        await resume.wait()
        return SimpleNamespace(id=5)

    board._send_to_starboard = AsyncMock(side_effect=send)
    first = asyncio.create_task(board.on_raw_reaction_add(reaction()))
    await entered.wait()
    await board.on_raw_reaction_add(reaction(11))
    resume.set()
    await first
    board._send_to_starboard.assert_awaited_once()
