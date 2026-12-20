# prompt_db.py
import os
import sqlite3
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

DEFAULT_DB = Path("/data/hollingsbot.db")
DB_PATH = Path(os.getenv("PROMPT_DB_PATH", str(DEFAULT_DB))).expanduser()

# Paths whose schema has already been created this process; init_db() is a
# no-op for them. Keyed by path (not a bare bool) so tests that monkeypatch
# DB_PATH to a fresh temp file still get their schema created.
_initialized_paths: set[str] = set()


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection that commits on success and always closes.

    sqlite3's own context manager (``with sqlite3.connect(...) as conn``)
    commits/rolls back the transaction but does NOT close the connection,
    leaking the file handle until garbage collection. That lingering handle
    locks the database file on Windows (WinError 32), breaking temp-dir
    teardown in tests. Closing explicitly also rolls back on error.

    WAL mode lets the bot process and Celery workers read/write concurrently
    without "database is locked" errors; the 30s timeout covers the remaining
    writer-vs-writer contention.
    """
    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        yield conn
        conn.commit()
    finally:
        conn.close()


def reserve_reset(cooldown_seconds: float, *, now: float | None = None) -> float:
    """Reserve the public restart window, or return seconds until it is available."""
    with _connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("CREATE TABLE IF NOT EXISTS bot_reset (id INTEGER PRIMARY KEY, available_at REAL NOT NULL)")
        now = time.time() if now is None else now
        row = conn.execute("SELECT available_at FROM bot_reset WHERE id = 1").fetchone()
        if row is not None and row[0] > now:
            return row[0] - now
        conn.execute("INSERT OR REPLACE INTO bot_reset (id, available_at) VALUES (1, ?)", (now + cooldown_seconds,))
        return 0


def init_db() -> None:
    """Create required tables if they don't exist (once per DB path per process)."""
    db_key = str(DB_PATH)
    if db_key in _initialized_paths:
        return
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prompts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT,
                submitter TEXT,
                api TEXT,
                model TEXT,
                time TEXT,
                status TEXT
            )
            """
        )
        conn.execute("CREATE TABLE IF NOT EXISTS prs (number INTEGER PRIMARY KEY, status TEXT)")
        conn.execute(
            """CREATE TABLE IF NOT EXISTS image_requests (
                message_id INTEGER NOT NULL,
                variant INTEGER NOT NULL,
                prompt_id INTEGER NOT NULL UNIQUE,
                PRIMARY KEY (message_id, variant)
            )"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS image_attempts (
                id INTEGER PRIMARY KEY,
                task_id TEXT UNIQUE,
                prompt_id INTEGER NOT NULL,
                api TEXT NOT NULL,
                model TEXT NOT NULL,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                status TEXT NOT NULL
            )"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS image_settlements (
                prompt_id INTEGER PRIMARY KEY,
                user_id INTEGER NOT NULL,
                cost REAL NOT NULL
            )"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS image_reservations (
                prompt_id INTEGER PRIMARY KEY,
                user_id INTEGER NOT NULL,
                cost REAL NOT NULL CHECK(cost >= 0),
                expires_at TEXT NOT NULL
            )"""
        )
        conn.execute("CREATE INDEX IF NOT EXISTS image_reservations_user ON image_reservations(user_id)")
        # Per-user model preference (scoped to guild)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS model_prefs (
                guild_id INTEGER NOT NULL,
                user_id  INTEGER NOT NULL,
                provider TEXT NOT NULL,
                model    TEXT NOT NULL,
                PRIMARY KEY (guild_id, user_id)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS starboard_posts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                guild_id INTEGER NOT NULL,
                source_channel_id INTEGER NOT NULL,
                starboard_channel_id INTEGER NOT NULL,
                original_message_id INTEGER NOT NULL,
                starboard_message_id INTEGER NOT NULL,
                reactor_user_id INTEGER NOT NULL,
                reaction_emoji TEXT,
                original_author_id INTEGER NOT NULL,
                original_author_name TEXT,
                jump_url TEXT,
                content TEXT,
                attachment_urls TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS temp_bots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                channel_id INTEGER NOT NULL,
                webhook_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                avatar_url TEXT,
                avatar_bytes BLOB,
                spawn_prompt TEXT NOT NULL,
                replies_remaining INTEGER NOT NULL,
                spawn_message_id INTEGER,
                is_active INTEGER DEFAULT 1,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                deactivated_at TEXT,
                conversation_summary TEXT,
                cleanup_pending INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        # Migration: Add new columns to existing temp_bots tables
        for col, col_type, default in [
            ("spawn_message_id", "INTEGER", None),
            ("is_active", "INTEGER", "1"),
            ("created_at", "TEXT", None),
            ("deactivated_at", "TEXT", None),
            ("avatar_bytes", "BLOB", None),
            ("conversation_summary", "TEXT", None),
            ("cleanup_pending", "INTEGER", "0"),
        ]:
            try:
                if default is not None:
                    conn.execute(f"ALTER TABLE temp_bots ADD COLUMN {col} {col_type} DEFAULT {default}")
                else:
                    conn.execute(f"ALTER TABLE temp_bots ADD COLUMN {col} {col_type}")
            except sqlite3.OperationalError:
                pass  # Column already exists
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS llm_api_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                message_id INTEGER,
                channel_id INTEGER,
                bot_name TEXT,
                conversation_json TEXT NOT NULL,
                response_text TEXT NOT NULL,
                status TEXT NOT NULL,
                error_message TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS message_history (
                message_id INTEGER PRIMARY KEY,
                channel_id INTEGER NOT NULL,
                guild_id INTEGER,
                timestamp TEXT NOT NULL,
                author_id INTEGER NOT NULL,
                author_nickname TEXT,
                is_bot INTEGER DEFAULT 0,
                is_webhook INTEGER DEFAULT 0,
                content TEXT,
                attachment_urls TEXT,
                reply_to_id INTEGER,
                reactions TEXT
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_message_history_channel_time ON message_history(channel_id, timestamp)"
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_message_history_author ON message_history(author_id)")
        # ==================== User Tokens Table ====================
        conn.execute("""
            CREATE TABLE IF NOT EXISTS user_tokens (
                user_id INTEGER PRIMARY KEY,
                tokens INTEGER DEFAULT 0,
                last_received_at TEXT
            )
        """)

        # ==================== Cost Tracking Tables ====================
        conn.execute("""
            CREATE TABLE IF NOT EXISTS user_daily_costs (
                user_id INTEGER NOT NULL,
                date TEXT NOT NULL,
                total_cost REAL DEFAULT 0.0,
                free_budget_used REAL DEFAULT 0.0,
                credits_used REAL DEFAULT 0.0,
                generation_count INTEGER DEFAULT 0,
                PRIMARY KEY (user_id, date)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS user_credits (
                user_id INTEGER PRIMARY KEY,
                balance REAL DEFAULT 0.0,
                lifetime_spent REAL DEFAULT 0.0,
                last_updated TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS user_hourly_budget (
                user_id INTEGER PRIMARY KEY,
                current_budget REAL DEFAULT 0.0,
                last_tick_minute TIMESTAMP NOT NULL
            )
        """)

        # ==================== Summary Cache Tables ====================
        conn.execute("""
            CREATE TABLE IF NOT EXISTS message_groups (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                channel_id INTEGER NOT NULL,
                level INTEGER NOT NULL,
                start_message_id INTEGER NOT NULL,
                end_message_id INTEGER NOT NULL,
                summary_text TEXT,
                message_count INTEGER NOT NULL,
                start_timestamp INTEGER,
                end_timestamp INTEGER,
                created_at INTEGER NOT NULL,
                UNIQUE(channel_id, level, start_message_id)
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_groups_channel_level
            ON message_groups(channel_id, level)
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_groups_channel_messages
            ON message_groups(channel_id, start_message_id, end_message_id)
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS cached_messages (
                channel_id INTEGER NOT NULL,
                message_id INTEGER NOT NULL,
                author_id INTEGER,
                author_name TEXT,
                content TEXT,
                timestamp INTEGER NOT NULL,
                has_images BOOLEAN DEFAULT 0,
                has_attachments BOOLEAN DEFAULT 0,
                PRIMARY KEY (channel_id, message_id)
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_messages_channel_time
            ON cached_messages(channel_id, timestamp)
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS channel_clear_points (
                channel_id INTEGER PRIMARY KEY,
                clear_after_message_id INTEGER NOT NULL,
                cleared_at INTEGER NOT NULL
            )
        """)

        # temp_bots is queried by webhook_id on every outgoing bot message and
        # by (channel_id, is_active) on every incoming message; without these
        # the hot path full-scans an ever-growing table under the write lock.
        conn.execute("CREATE INDEX IF NOT EXISTS idx_temp_bots_webhook ON temp_bots(webhook_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_temp_bots_channel_active ON temp_bots(channel_id, is_active)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_temp_bots_name ON temp_bots(name COLLATE NOCASE)")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_messages_channel_author"
            " ON cached_messages(channel_id, author_name, timestamp)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_messages_author_nocase"
            " ON cached_messages(author_name COLLATE NOCASE, timestamp)"
        )

        conn.commit()
    _initialized_paths.add(db_key)


class RateLimitError(RuntimeError):
    """Raised when a prompt reservation would exceed the configured limit."""

    def __init__(
        self,
        *,
        limit: int,
        used: int,
        requested: int,
        window_start: str | None,
    ) -> None:
        self.limit = limit
        self.used = used
        self.requested = requested
        self.window_start = window_start
        super().__init__(f"Daily limit exceeded: requested {requested} with {used}/{limit} already used")


def add_prompt(text: str, submitter: str, api: str, model: str, *, status: str = "queued") -> int:
    init_db()
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO prompts (text, submitter, api, model, time, status) VALUES (?, ?, ?, ?, ?, ?)",
            (text, submitter, api, model, datetime.utcnow().isoformat(), status),
        )
        conn.commit()
        return cur.lastrowid


def bulk_add_prompts(
    prompts: Iterable[str],
    submitter: str,
    api: str,
    model: str,
    *,
    status: str = "queued",
    daily_limit: int | None = None,
    window_start: str | None = None,
    request_message_id: int | None = None,
) -> list[int]:
    """Insert multiple prompts, enforcing an optional per-day limit.

    Parameters
    ----------
    prompts:
        Iterable of prompt texts to record.
    submitter / api / model:
        Metadata stored alongside each prompt.
    status:
        Initial status to store for each prompt (default: ``queued``).
    daily_limit:
        Maximum prompts allowed in the current window. When ``None``, no limit
        is enforced.
    window_start:
        ISO8601 timestamp representing the inclusive lower bound of the current
        window (typically today's UTC midnight). Required when ``daily_limit``
        is provided.
    request_message_id:
        Discord message ID. When given, atomically claim the whole request;
        a replay returns an empty list without creating more prompts.

    Returns
    -------
    list[int]
        The row IDs for the inserted prompt records, in the same order as the
        ``prompts`` iterable.

    Raises
    ------
    RateLimitError
        If inserting the supplied prompts would exceed ``daily_limit``.
    """

    prompts = list(prompts)
    if not prompts:
        return []

    init_db()
    with _connect() as conn:
        if daily_limit is not None:
            if window_start is None:
                raise ValueError("window_start must be provided when enforcing a daily_limit")
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute(
                """
                SELECT COUNT(*)
                FROM prompts
                WHERE submitter = ?
                  AND model = ?
                  AND time >= ?
                  AND status NOT LIKE 'failed:%'
                """,
                (submitter, model, window_start),
            )
            used = int(cur.fetchone()[0])
            requested = len(prompts)
            if used + requested > daily_limit:
                raise RateLimitError(
                    limit=daily_limit,
                    used=used,
                    requested=requested,
                    window_start=window_start,
                )
        else:
            conn.execute("BEGIN IMMEDIATE" if request_message_id is not None else "BEGIN")

        if request_message_id is not None:
            if conn.execute("SELECT 1 FROM image_requests WHERE message_id = ?", (request_message_id,)).fetchone():
                return []

        row_ids: list[int] = []
        for variant, prompt_text in enumerate(prompts):
            cur = conn.execute(
                "INSERT INTO prompts (text, submitter, api, model, time, status) VALUES (?, ?, ?, ?, ?, ?)",
                (prompt_text, submitter, api, model, datetime.utcnow().isoformat(), status),
            )
            row_ids.append(int(cur.lastrowid))
            if request_message_id is not None:
                conn.execute(
                    "INSERT INTO image_requests (message_id, variant, prompt_id) VALUES (?, ?, ?)",
                    (request_message_id, variant, cur.lastrowid),
                )
        conn.commit()
        return row_ids


def image_request_exists(message_id: int) -> bool:
    init_db()
    with _connect() as conn:
        return conn.execute("SELECT 1 FROM image_requests WHERE message_id = ?", (message_id,)).fetchone() is not None


def update_status(prompt_id: int, status: str) -> None:
    init_db()
    with _connect() as conn:
        conn.execute("UPDATE prompts SET status = ? WHERE id = ?", (status, prompt_id))
        conn.commit()


_IMAGE_STATUS_PREDECESSORS = {
    "generating": ("queued",),
    "generated": ("generating",),
    "delivering": ("generated",),
    "failed": ("generating", "generated", "delivering"),
    "outcome_unknown": ("generating", "delivering"),
}


def expire_image_reservations(conn: sqlite3.Connection) -> None:
    """Release crashed owners' holds and close their jobs before admitting new spend."""
    now = datetime.utcnow().isoformat()
    conn.execute(
        """UPDATE prompts SET status = 'outcome_unknown'
           WHERE id IN (SELECT prompt_id FROM image_reservations WHERE expires_at <= ?)
           AND status IN ('queued', 'generating', 'generated', 'delivering')""",
        (now,),
    )
    conn.execute("DELETE FROM image_reservations WHERE expires_at <= ?", (now,))


def transition_image_prompt(prompt_id: int, status: str) -> bool:
    """Advance a bot-owned image variant without overwriting terminal states."""
    previous = _IMAGE_STATUS_PREDECESSORS[status]
    init_db()
    with _connect() as conn:
        if status == "delivering":
            # A late result from an expired owner must never start a send.
            return bool(
                conn.execute(
                    """UPDATE prompts SET status = 'delivering' WHERE id = ? AND status = 'generated'
                   AND EXISTS (SELECT 1 FROM image_reservations
                               WHERE prompt_id = ? AND expires_at > ?)""",
                    (prompt_id, prompt_id, datetime.utcnow().isoformat()),
                ).rowcount
            )
        return bool(
            conn.executemany(
                "UPDATE prompts SET status = ? WHERE id = ? AND status = ?",
                ((status, prompt_id, prior) for prior in previous),
            ).rowcount
        )


def begin_image_attempt(prompt_id: int, api: str, model: str, task_id: str | None = None) -> int | None:
    """Record which model this individual worker attempt actually calls."""
    init_db()
    with _connect() as conn:
        cur = conn.execute(
            """INSERT INTO image_attempts (task_id, prompt_id, api, model, started_at, status)
                VALUES (?, ?, ?, ?, ?, 'started') ON CONFLICT(task_id) DO NOTHING""",
            (task_id, prompt_id, api, model, datetime.utcnow().isoformat()),
        )
        return int(cur.lastrowid) if cur.rowcount else None


def finish_image_attempt(attempt_id: int, status: str) -> None:
    init_db()
    with _connect() as conn:
        conn.execute(
            "UPDATE image_attempts SET status = ?, finished_at = ? WHERE id = ? AND status = 'started'",
            (status, datetime.utcnow().isoformat(), attempt_id),
        )


def abandon_image_prompts(prompt_ids: Iterable[int]) -> None:
    """Stop unfinished variants, preserving completed debits and uncertain sends."""
    init_db()
    prompt_ids = tuple(prompt_ids)
    with _connect() as conn:
        conn.executemany("DELETE FROM image_reservations WHERE prompt_id = ?", ((pid,) for pid in prompt_ids))
        conn.executemany(
            """UPDATE prompts SET status = CASE
                WHEN status IN ('generating', 'delivering') THEN 'outcome_unknown'
                ELSE 'cancelled' END
                WHERE id = ? AND status IN ('queued', 'generating', 'generated', 'delivering')""",
            ((prompt_id,) for prompt_id in prompt_ids),
        )


def recover_stale_image_jobs(max_age: timedelta = timedelta(hours=2)) -> None:
    """Close records abandoned by a crash without replaying remote side effects."""
    init_db()
    cutoff = (datetime.utcnow() - max_age).isoformat()
    with _connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        expire_image_reservations(conn)
        conn.execute(
            """UPDATE prompts SET status = 'outcome_unknown'
                WHERE time < ? AND status IN ('queued', 'generating', 'generated', 'delivering')
                AND id IN (SELECT prompt_id FROM image_requests)""",
            (cutoff,),
        )
        conn.execute(
            """UPDATE image_attempts SET status = 'outcome_unknown', finished_at = ?
                WHERE started_at < ? AND status = 'started'""",
            (datetime.utcnow().isoformat(), cutoff),
        )


def recent_starboard_posts(channel_id: int, limit: int) -> list[tuple[int, int]]:
    """Restore source and mirror IDs oldest first, preserving the original undo deadlines."""
    init_db()
    with _connect() as conn:
        rows = conn.execute(
            "SELECT original_message_id, starboard_message_id FROM starboard_posts "
            "WHERE starboard_channel_id = ? ORDER BY id DESC LIMIT ?",
            (channel_id, limit),
        ).fetchall()
    return rows[::-1]


def forget_starboard_post(posted_id: int) -> None:
    """Forget just the retracted copy after Discord confirms deletion."""
    with _connect() as conn:
        conn.execute("DELETE FROM starboard_posts WHERE starboard_message_id = ?", (posted_id,))


def log_starboard_post(
    *,
    guild_id: int,
    source_channel_id: int,
    starboard_channel_id: int,
    original_message_id: int,
    starboard_message_id: int,
    reactor_user_id: int,
    reaction_emoji: str | None,
    original_author_id: int,
    original_author_name: str,
    jump_url: str,
    content: str,
    attachment_urls: str,
) -> None:
    """Persist metadata for a starboard repost event.

    ``attachment_urls`` should be a JSON-encoded list containing both direct
    attachment URLs and any available proxied CDN URLs so downstream consumers
    can fetch media even if the original link expires.
    """

    init_db()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO starboard_posts (
                guild_id,
                source_channel_id,
                starboard_channel_id,
                original_message_id,
                starboard_message_id,
                reactor_user_id,
                reaction_emoji,
                original_author_id,
                original_author_name,
                jump_url,
                content,
                attachment_urls
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                guild_id,
                source_channel_id,
                starboard_channel_id,
                original_message_id,
                starboard_message_id,
                reactor_user_id,
                reaction_emoji,
                original_author_id,
                original_author_name,
                jump_url,
                content,
                attachment_urls,
            ),
        )
        conn.commit()


# ------------------------- Temp bot management -------------------------
#
# The temp_bots schema lives in `init_db()` above (kept colocated with all
# other table definitions). The actual CRUD/query helpers were extracted
# into `hollingsbot.temp_bot_db` to keep this file focused, and are
# re-exported below so existing imports
# (`from hollingsbot.prompt_db import create_temp_bot, ...`) keep working.
from hollingsbot import temp_bot_db as _temp_bot_db

begin_temp_bot_cleanup = _temp_bot_db.begin_temp_bot_cleanup
create_temp_bot = _temp_bot_db.create_temp_bot
deactivate_temp_bot = _temp_bot_db.deactivate_temp_bot
decrement_temp_bot_replies = _temp_bot_db.decrement_temp_bot_replies
delete_temp_bot = _temp_bot_db.delete_temp_bot
finish_temp_bot_cleanup = _temp_bot_db.finish_temp_bot_cleanup
get_depleted_temp_bots = _temp_bot_db.get_depleted_temp_bots
get_pending_temp_bot_cleanup = _temp_bot_db.get_pending_temp_bot_cleanup
get_historical_temp_bots = _temp_bot_db.get_historical_temp_bots
get_messages_since_bot_left = _temp_bot_db.get_messages_since_bot_left
get_temp_bot_by_name = _temp_bot_db.get_temp_bot_by_name
get_temp_bot_by_webhook_id = _temp_bot_db.get_temp_bot_by_webhook_id
get_temp_bot_previous_messages = _temp_bot_db.get_temp_bot_previous_messages
get_temp_bots_for_channel = _temp_bot_db.get_temp_bots_for_channel
increment_temp_bot_replies = _temp_bot_db.increment_temp_bot_replies
search_temp_bots = _temp_bot_db.search_temp_bots
set_temp_bot_avatar = _temp_bot_db.set_temp_bot_avatar


# ------------------------- LLM API logging -------------------------


def log_llm_api_call(
    provider: str,
    model: str,
    conversation_json: str,
    response_text: str,
    status: str = "success",
    error_message: str | None = None,
    message_id: int | None = None,
    channel_id: int | None = None,
    bot_name: str | None = None,
) -> int:
    """Log an LLM API call for debugging purposes."""
    init_db()
    with _connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO llm_api_logs (
                timestamp, provider, model, message_id, channel_id, bot_name,
                conversation_json, response_text, status, error_message
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.utcnow().isoformat(),
                provider,
                model,
                message_id,
                channel_id,
                bot_name,
                conversation_json,
                response_text,
                status,
                error_message,
            ),
        )
        conn.commit()
        return cur.lastrowid


# ------------------------- User tokens -------------------------


def give_user_token(user_id: int) -> int:
    """Give one token to a user. Returns the user's new token balance."""
    init_db()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO user_tokens (user_id, tokens, last_received_at)
            VALUES (?, 1, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                tokens = tokens + 1,
                last_received_at = excluded.last_received_at
            """,
            (user_id, datetime.utcnow().isoformat()),
        )
        cur = conn.execute(
            "SELECT tokens FROM user_tokens WHERE user_id = ?",
            (user_id,),
        )
        row = cur.fetchone()
        conn.commit()
        return row[0] if row else 0


def get_user_token_balance(user_id: int) -> int:
    """Get a user's token balance."""
    init_db()
    with _connect() as conn:
        cur = conn.execute(
            "SELECT tokens FROM user_tokens WHERE user_id = ?",
            (user_id,),
        )
        row = cur.fetchone()
        return row[0] if row else 0


def deduct_user_tokens(user_id: int, amount: int) -> tuple[bool, int]:
    """Deduct tokens from a user. Returns (success, new_balance).

    Returns (False, current_balance) if user doesn't have enough tokens.
    """
    if isinstance(amount, bool) or not isinstance(amount, int) or amount <= 0:
        raise ValueError("Token amount must be a positive integer")
    init_db()
    with _connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        cur = conn.execute(
            "SELECT tokens FROM user_tokens WHERE user_id = ?",
            (user_id,),
        )
        row = cur.fetchone()
        current_balance = row[0] if row else 0

        if current_balance < amount:
            return (False, current_balance)

        conn.execute(
            "UPDATE user_tokens SET tokens = tokens - ? WHERE user_id = ?",
            (amount, user_id),
        )
        conn.commit()
        return (True, current_balance - amount)


def redeem_user_tokens(user_id: int, amount: int, credits: float) -> tuple[bool, int]:
    """Atomically exchange tokens for credits, returning (success, token balance)."""
    from hollingsbot.cost_tracking import validate_amount

    if isinstance(amount, bool) or not isinstance(amount, int) or amount <= 0:
        raise ValueError("Token amount must be a positive integer")
    validate_amount(credits)
    init_db()
    with _connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT tokens FROM user_tokens WHERE user_id = ?", (user_id,)).fetchone()
        balance = row[0] if row else 0
        if balance < amount:
            return False, balance
        conn.execute("UPDATE user_tokens SET tokens = tokens - ? WHERE user_id = ?", (amount, user_id))
        conn.execute(
            """
            INSERT INTO user_credits (user_id, balance, lifetime_spent, last_updated)
            VALUES (?, ?, 0, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                balance = balance + excluded.balance,
                last_updated = excluded.last_updated
            """,
            (user_id, credits, datetime.utcnow().isoformat()),
        )
        return True, balance - amount


def get_token_leaderboard(limit: int = 10) -> list[tuple[int, int]]:
    """Get the top token holders.

    Returns:
        List of (user_id, tokens) tuples, sorted by tokens descending.
    """
    init_db()
    with _connect() as conn:
        cur = conn.execute(
            """
            SELECT user_id, tokens FROM user_tokens
            WHERE tokens > 0
            ORDER BY tokens DESC
            LIMIT ?
            """,
            (limit,),
        )
        return [(row[0], row[1]) for row in cur.fetchall()]


def resolve_user_by_display_name(display_name: str, channel_id: int | None = None) -> int | None:
    """Try to resolve a display name to a user ID from cached messages.

    Searches for exact match (case-insensitive) in author_name.
    If channel_id provided, prefers matches from that channel.
    """
    init_db()
    with _connect() as conn:
        # Try channel-specific search first if channel_id provided
        if channel_id:
            cur = conn.execute(
                """
                SELECT author_id FROM cached_messages
                WHERE channel_id = ? AND author_name = ? COLLATE NOCASE
                ORDER BY timestamp DESC LIMIT 1
                """,
                (channel_id, display_name),
            )
            row = cur.fetchone()
            if row:
                return row[0]

        # Fall back to global search
        cur = conn.execute(
            """
            SELECT author_id FROM cached_messages
            WHERE author_name = ? COLLATE NOCASE
            ORDER BY timestamp DESC LIMIT 1
            """,
            (display_name,),
        )
        row = cur.fetchone()
        return row[0] if row else None


# ------------------------- Channel clear points -------------------------
# `!clear` marks a message; chat history (what the bots read) starts after it, even once the
# bot restarts and backfills from Discord. The summary cache reads the same table.


def advance_channel_clear_point(conn: sqlite3.Connection, channel_id: int, message_id: int) -> int:
    """Advance a clear watermark within the caller's transaction, never restoring old chat."""
    conn.execute(
        """
        INSERT INTO channel_clear_points (channel_id, clear_after_message_id, cleared_at)
        VALUES (?, ?, ?)
        ON CONFLICT(channel_id) DO UPDATE SET
            clear_after_message_id = excluded.clear_after_message_id,
            cleared_at = excluded.cleared_at
        WHERE excluded.clear_after_message_id > channel_clear_points.clear_after_message_id
        """,
        (channel_id, message_id, datetime.now().timestamp()),
    )
    return conn.execute(
        "SELECT clear_after_message_id FROM channel_clear_points WHERE channel_id = ?", (channel_id,)
    ).fetchone()[0]


def set_channel_clear_point(channel_id: int, message_id: int) -> int:
    """Forget the channel's chat up to ``message_id`` and return the effective cutoff."""
    init_db()
    with _connect() as conn:
        return advance_channel_clear_point(conn, channel_id, message_id)


def get_channel_clear_point(channel_id: int) -> int | None:
    """The last message ID ``!clear`` forgot in this channel, or None."""
    init_db()
    with _connect() as conn:
        row = conn.execute(
            "SELECT clear_after_message_id FROM channel_clear_points WHERE channel_id = ?",
            (channel_id,),
        ).fetchone()
        return row[0] if row else None


def get_channel_clear_time(channel_id: int) -> float | None:
    """When this channel was last cleared, as a Unix timestamp."""
    init_db()
    with _connect() as conn:
        row = conn.execute(
            "SELECT cleared_at FROM channel_clear_points WHERE channel_id = ?",
            (channel_id,),
        ).fetchone()
        return float(row[0]) if row else None
