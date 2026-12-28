import asyncio
import logging
import os
import random
import re
import sqlite3
import time
from contextlib import contextmanager
from typing import Optional, Union

import discord
from aiohttp import web
from discord import app_commands
from discord.ext import commands, tasks
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("mimic_bot")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DISCORD_TOKEN = os.getenv("DISCORD_TOKEN", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
DEFAULT_GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
]
EXCLUDED_CHANNEL_IDS_RAW = os.getenv("EXCLUDED_CHANNEL_IDS", "").strip()
DEFAULT_EXCLUDED_CHANNEL_NAMES = ["kho-quiz"]


def _parse_excluded_names() -> list[str]:
    names: list[str] = list(DEFAULT_EXCLUDED_CHANNEL_NAMES)
    raw = os.getenv("EXCLUDED_CHANNEL_NAMES", "").strip()
    if not raw:
        return names
    for tok in re.split(r"[,\s]+", raw):
        cleaned = tok.strip().lstrip("#").lower()
        if cleaned and cleaned not in names:
            names.append(cleaned)
    return names


EXCLUDED_CHANNEL_NAMES = _parse_excluded_names()


def _parse_model_list() -> list[str]:
    raw_models = os.getenv("GEMINI_MODELS", "").strip()
    raw_single = os.getenv("GEMINI_MODEL", "").strip()

    models: list[str] = []
    if raw_single:
        models.append(raw_single)
    if raw_models:
        for tok in re.split(r"[,\s]+", raw_models):
            tok = tok.strip()
            if tok and tok not in models:
                models.append(tok)
    for fallback in DEFAULT_GEMINI_MODELS:
        if fallback not in models:
            models.append(fallback)
    return models


GEMINI_MODELS = _parse_model_list()


def _parse_float(name: str, default: float, min_val: float, max_val: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        return max(min_val, min(max_val, val))
    except ValueError:
        logger.warning("Giá trị %s='%s' không hợp lệ, dùng mặc định %s", name, raw, default)
        return default


def _parse_int(name: str, default: int, min_val: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
        return max(min_val, val)
    except ValueError:
        logger.warning("Giá trị %s='%s' không hợp lệ, dùng mặc định %s", name, raw, default)
        return default


def _parse_id_set(name: str, default_ids: set[int]) -> set[int]:
    ids = set(default_ids)
    raw = os.getenv(name, "").strip()
    if not raw:
        return ids
    for token in re.split(r"[,\s]+", raw):
        token = token.strip()
        if not token:
            continue
        try:
            ids.add(int(token))
        except ValueError:
            logger.warning("Bỏ qua ID không hợp lệ trong %s: %s", name, token)
    return ids


TRIGGER_CHANCE = _parse_float("TRIGGER_CHANCE", 0.08, 0.0, 1.0)
COOLDOWN_SECONDS = _parse_int("COOLDOWN_SECONDS", 900, 0)
ROTATION_HOURS = _parse_int("ROTATION_HOURS", 12, 1)
MIN_MESSAGES_FOR_PERSONA = _parse_int("MIN_MESSAGES_FOR_PERSONA", 30, 5)
MAX_MESSAGES_PER_USER = _parse_int("MAX_MESSAGES_PER_USER", 150, 20)
PROFILE_UPDATE_THRESHOLD = _parse_int("PROFILE_UPDATE_THRESHOLD", 45, 10)
DB_PATH = os.getenv("DB_PATH", "mimic_data.db").strip() or "mimic_data.db"
ALLOWED_SCAN_USER_IDS = _parse_id_set("ALLOWED_SCAN_USER_IDS", {1567761225943613483})

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
COMMAND_RE = re.compile(r"^(?:/|[mM][!?.$/-]|[!?.$%][a-zA-Z0-9_]+)")
CUSTOM_EMOJI_RE = re.compile(r"<a?:([a-zA-Z0-9_]+):\d+>")
BARE_OR_FULL_EMOJI_RE = re.compile(
    r"(<a?:[a-zA-Z0-9_]+:\d+>)|(?<!\d):([a-zA-Z0-9_]{2,32}):(?!\d)"
)
WHITESPACE_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# SQLite Storage (Sliding Window + Style Profile + Bot State)
# ---------------------------------------------------------------------------
class MimicStorage:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        db_dir = os.path.dirname(os.path.abspath(db_path))
        if db_dir and not os.path.exists(db_dir):
            os.makedirs(db_dir, exist_ok=True)
        self._init_db()

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path, timeout=15)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id INTEGER PRIMARY KEY,
                    last_display_name TEXT NOT NULL DEFAULT '',
                    style_profile TEXT NOT NULL DEFAULT '',
                    new_msg_since_profile INTEGER NOT NULL DEFAULT 0,
                    profile_updated_at REAL NOT NULL DEFAULT 0,
                    opted_out INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    discord_message_id INTEGER
                );
                """
            )
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(messages)").fetchall()
            }
            if "discord_message_id" not in cols:
                conn.execute("ALTER TABLE messages ADD COLUMN discord_message_id INTEGER;")

            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_user_id ON messages(user_id, created_at DESC, id DESC);"
            )
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_messages_discord_id
                ON messages(discord_message_id)
                WHERE discord_message_id IS NOT NULL;
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS excluded_channels (
                    channel_id INTEGER PRIMARY KEY,
                    added_at REAL NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS bot_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    def get_state(self, key: str, default: str = "") -> str:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT value FROM bot_state WHERE key = ?", (key,)
            ).fetchone()
            return row["value"] if row else default

    def set_state(self, key: str, value: str) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO bot_state (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, str(value)),
            )

    def sync_env_excluded_channels(self, raw_env: str) -> None:
        last_synced = self.get_state("last_env_excluded_channels", "__UNSET__")
        if raw_env == last_synced:
            return

        now = time.time()
        tokens = [t.strip() for t in re.split(r"[,\s]+", raw_env) if t.strip()]
        parsed_ids: list[int] = []
        for token in tokens:
            try:
                parsed_ids.append(int(token))
            except ValueError:
                logger.warning("Bỏ qua channel ID không hợp lệ trong EXCLUDED_CHANNEL_IDS: %s", token)

        with self._conn() as conn:
            for cid in parsed_ids:
                conn.execute(
                    "INSERT OR IGNORE INTO excluded_channels (channel_id, added_at) VALUES (?, ?)",
                    (cid, now),
                )
        self.set_state("last_env_excluded_channels", raw_env)

    def get_excluded_channels(self) -> set[int]:
        with self._conn() as conn:
            rows = conn.execute("SELECT channel_id FROM excluded_channels").fetchall()
            return {int(r["channel_id"]) for r in rows}

    def toggle_excluded_channel(self, channel_id: int) -> bool:
        """Returns True if added to blacklist, False if removed from blacklist."""
        with self._conn() as conn:
            existing = conn.execute(
                "SELECT 1 FROM excluded_channels WHERE channel_id = ?", (channel_id,)
            ).fetchone()
            if existing:
                conn.execute(
                    "DELETE FROM excluded_channels WHERE channel_id = ?", (channel_id,)
                )
                return False
            conn.execute(
                "INSERT INTO excluded_channels (channel_id, added_at) VALUES (?, ?)",
                (channel_id, time.time()),
            )
            return True

    def is_opted_out(self, user_id: int) -> bool:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT opted_out FROM users WHERE user_id = ?", (user_id,)
            ).fetchone()
            return bool(row and row["opted_out"])

    def get_opted_out_user_ids(self) -> set[int]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT user_id FROM users WHERE opted_out = 1"
            ).fetchall()
            return {int(r["user_id"]) for r in rows}

    def toggle_opt_out(self, user_id: int, display_name: str) -> bool:
        """Returns new opted_out state (True = opted out, False = opted in)."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT opted_out FROM users WHERE user_id = ?", (user_id,)
            ).fetchone()
            new_state = 0 if (row and row["opted_out"]) else 1
            conn.execute(
                """
                INSERT INTO users (user_id, last_display_name, opted_out)
                VALUES (?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    last_display_name = excluded.last_display_name,
                    opted_out = excluded.opted_out
                """,
                (user_id, display_name, new_state),
            )
            return bool(new_state)

    @staticmethod
    def _prune_user_messages(conn: sqlite3.Connection, user_id: int, max_messages: int) -> None:
        conn.execute(
            """
            DELETE FROM messages
            WHERE user_id = ?
              AND id NOT IN (
                  SELECT id FROM messages
                  WHERE user_id = ?
                  ORDER BY created_at DESC, id DESC
                  LIMIT ?
              )
            """,
            (user_id, user_id, max_messages),
        )

    def add_message_sliding_window(
        self,
        user_id: int,
        display_name: str,
        content: str,
        max_messages: int,
        discord_message_id: Optional[int] = None,
        created_at: Optional[float] = None,
    ) -> tuple[int, int]:
        """
        Store a message for user_id and prune old ones beyond max_messages.
        Returns (total_messages_for_user, new_msg_since_profile).
        """
        ts = created_at if created_at is not None else time.time()
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO messages (user_id, content, created_at, discord_message_id)
                VALUES (?, ?, ?, ?)
                """,
                (user_id, content, ts, discord_message_id),
            )
            inserted = cur.rowcount > 0
            conn.execute(
                """
                INSERT INTO users (user_id, last_display_name, new_msg_since_profile)
                VALUES (?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    last_display_name = excluded.last_display_name,
                    new_msg_since_profile = users.new_msg_since_profile + ?
                """,
                (user_id, display_name, 1 if inserted else 0, 1 if inserted else 0),
            )
            if inserted:
                self._prune_user_messages(conn, user_id, max_messages)

            count_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM messages WHERE user_id = ?", (user_id,)
            ).fetchone()
            user_row = conn.execute(
                "SELECT new_msg_since_profile FROM users WHERE user_id = ?", (user_id,)
            ).fetchone()
            return int(count_row["cnt"]), int(user_row["new_msg_since_profile"])

    def add_scanned_messages_batch(
        self,
        items: list[tuple[int, str, str, float, int]],
        max_messages: int,
    ) -> int:
        """
        Batch-insert scanned historical messages:
        each item is (user_id, display_name, content, created_at, discord_message_id).
        Deduplicates by discord_message_id, skips items older than an already-full
        sliding window, and prunes each user's window to max_messages.
        Returns total newly inserted messages.
        """
        if not items:
            return 0

        by_user: dict[int, list[tuple[str, str, float, int]]] = {}
        for user_id, display_name, content, created_at, discord_message_id in items:
            by_user.setdefault(user_id, []).append(
                (display_name, content, created_at, discord_message_id)
            )

        total_inserted = 0
        with self._conn() as conn:
            for user_id, user_items in by_user.items():
                existing_rows = conn.execute(
                    """
                    SELECT created_at, discord_message_id
                    FROM messages
                    WHERE user_id = ?
                    """,
                    (user_id,),
                ).fetchall()
                existing_ids = {
                    int(r["discord_message_id"])
                    for r in existing_rows
                    if r["discord_message_id"] is not None
                }
                window_full = len(existing_rows) >= max_messages
                min_existing_ts = (
                    min(float(r["created_at"]) for r in existing_rows)
                    if existing_rows
                    else 0.0
                )

                # Deduplicate within batch and against DB, keep newest up to max_messages
                dedup_batch: dict[int, tuple[str, str, float, int]] = {}
                for display_name, content, created_at, discord_message_id in user_items:
                    if discord_message_id in existing_ids:
                        continue
                    if window_full and created_at <= min_existing_ts:
                        continue
                    dedup_batch[discord_message_id] = (
                        display_name,
                        content,
                        created_at,
                        discord_message_id,
                    )

                if not dedup_batch:
                    continue

                candidates = sorted(
                    dedup_batch.values(),
                    key=lambda x: (x[2], x[3]),
                    reverse=True,
                )[:max_messages]

                added_cnt = 0
                latest_name = candidates[0][0]
                for display_name, content, created_at, discord_message_id in reversed(candidates):
                    cur = conn.execute(
                        """
                        INSERT OR IGNORE INTO messages (user_id, content, created_at, discord_message_id)
                        VALUES (?, ?, ?, ?)
                        """,
                        (user_id, content, created_at, discord_message_id),
                    )
                    if cur.rowcount > 0:
                        added_cnt += 1
                        latest_name = display_name

                if added_cnt > 0:
                    total_inserted += added_cnt
                    conn.execute(
                        """
                        INSERT INTO users (user_id, last_display_name, new_msg_since_profile)
                        VALUES (?, ?, ?)
                        ON CONFLICT(user_id) DO UPDATE SET
                            last_display_name = excluded.last_display_name,
                            new_msg_since_profile = users.new_msg_since_profile + ?
                        """,
                        (user_id, latest_name, added_cnt, added_cnt),
                    )
                    self._prune_user_messages(conn, user_id, max_messages)

        return total_inserted

    def get_user_info(self, user_id: int) -> Optional[dict]:
        with self._conn() as conn:
            row = conn.execute(
                """
                SELECT u.*, (SELECT COUNT(*) FROM messages m WHERE m.user_id = u.user_id) AS msg_count
                FROM users u
                WHERE u.user_id = ?
                """,
                (user_id,),
            ).fetchone()
            return dict(row) if row else None

    def get_user_messages(self, user_id: int, limit: int = 150) -> list[str]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT content FROM messages
                WHERE user_id = ?
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
            # Return chronologically (oldest -> newest)
            return [r["content"] for r in reversed(rows)]

    def save_style_profile(self, user_id: int, profile: str) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                UPDATE users
                SET style_profile = ?,
                    new_msg_since_profile = 0,
                    profile_updated_at = ?
                WHERE user_id = ?
                """,
                (profile, time.time(), user_id),
            )

    def get_eligible_user_ids(self, min_messages: int) -> list[int]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT u.user_id
                FROM users u
                JOIN messages m ON m.user_id = u.user_id
                WHERE u.opted_out = 0
                GROUP BY u.user_id
                HAVING COUNT(m.id) >= ?
                """,
                (min_messages,),
            ).fetchall()
            return [int(r["user_id"]) for r in rows]


# ---------------------------------------------------------------------------
# Text Cleaning & Helpers
# ---------------------------------------------------------------------------
def clean_discord_text(message: discord.Message) -> str:
    """Convert raw Discord message into clean readable text for learning/context."""
    text = message.content or ""

    # Replace user mentions with display names
    for member in message.mentions:
        text = re.sub(rf"<@!?{member.id}>", f"@{member.display_name}", text)
    # Replace channel mentions
    for ch in message.channel_mentions:
        text = re.sub(rf"<#{ch.id}>", f"#{ch.name}", text)
    # Replace role mentions
    for role in message.role_mentions:
        text = re.sub(rf"<@&{role.id}>", f"@{role.name}", text)

    # Simplify custom emojis <:name:id> -> :name:
    text = CUSTOM_EMOJI_RE.sub(r":\1:", text)
    return WHITESPACE_RE.sub(" ", text).strip()


def filter_message_for_learning(message: discord.Message) -> Optional[str]:
    """Return cleaned message if valid for learning, otherwise None."""
    cleaned = clean_discord_text(message)
    if not cleaned:
        return None
    if COMMAND_RE.match(cleaned):
        return None

    # Remove URLs; reject pure-link spam or ultra-short remnants
    without_urls = WHITESPACE_RE.sub(" ", URL_RE.sub("", cleaned)).strip()
    if len(without_urls) < 2:
        return None

    return without_urls[:400]


def sanitize_webhook_username(name: str) -> str:
    """Ensure username complies with Discord webhook naming restrictions."""
    cleaned = re.sub(r"discord", "disc0rd", name, flags=re.IGNORECASE)
    cleaned = re.sub(r"clyde", "clyd3", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip()[:80]
    return cleaned or "Member"


def _strip_wrapping_quotes(text: str) -> str:
    if len(text) >= 2 and (
        (text[0] == '"' and text[-1] == '"')
        or (text[0] == "'" and text[-1] == "'")
        or (text[0] == "`" and text[-1] == "`")
    ):
        return text[1:-1].strip()
    return text


def clean_generated_reply(raw_text: str, persona_name: str) -> str:
    """Strip unwanted quotes, prefixes, or extra lines from Gemini output."""
    text = raw_text.strip()
    # Take first non-empty line if Gemini outputs multiple paragraphs
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    text = _strip_wrapping_quotes(lines[0])

    # Strip accidental "DisplayName: ..." prefix
    prefix = f"{persona_name}:"
    if text.lower().startswith(prefix.lower()):
        text = text[len(prefix):].strip()

    text = _strip_wrapping_quotes(text)
    return text[:350]


def resolve_custom_emojis(text: str, guild: Optional[discord.Guild]) -> str:
    """
    Replace bare :emoji_name: tokens with server custom emoji format (<:name:id> / <a:name:id>).
    Preserve already-formatted custom emojis and remove unknown :emoji_name: tokens.
    """
    if not text:
        return ""

    emojis = getattr(guild, "emojis", ()) if guild is not None else ()
    exact_map = {e.name: e for e in emojis}
    lower_map = {e.name.lower(): e for e in emojis}

    def _replace(match: re.Match) -> str:
        full_emoji = match.group(1)
        if full_emoji:
            return full_emoji
        name = match.group(2)
        emoji = exact_map.get(name) or lower_map.get(name.lower())
        return str(emoji) if emoji is not None else ""

    resolved = BARE_OR_FULL_EMOJI_RE.sub(_replace, text)
    return WHITESPACE_RE.sub(" ", resolved).strip()


def is_scan_authorized(interaction: discord.Interaction) -> bool:
    """Allow server owner, Administrator, or explicitly whitelisted user IDs."""
    if interaction.user.id in ALLOWED_SCAN_USER_IDS:
        return True
    if interaction.guild is not None:
        if interaction.guild.owner_id == interaction.user.id:
            return True
        if (
            isinstance(interaction.user, discord.Member)
            and interaction.user.guild_permissions.administrator
        ):
            return True
    return False


# ---------------------------------------------------------------------------
# Bot Class
# ---------------------------------------------------------------------------
class MimicBot(commands.Bot):
    def __init__(self) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        intents.guilds = True

        super().__init__(command_prefix="!", intents=intents)

        self.storage = MimicStorage(DB_PATH)
        self.storage.sync_env_excluded_channels(EXCLUDED_CHANNEL_IDS_RAW)
        self.excluded_channels: set[int] = self.storage.get_excluded_channels()

        self.genai_client = genai.Client(api_key=GEMINI_API_KEY)
        self.model_candidates: list[str] = list(GEMINI_MODELS)
        self.active_model: str = self.model_candidates[0]
        self.disabled_models: set[str] = set()
        self.model_cooldowns: dict[str, float] = {}
        self._last_model_discovery_at: float = 0.0
        self.mimic_lock = asyncio.Lock()
        self.profiling_users: set[int] = set()
        self.webhook_cache: dict[int, discord.Webhook] = {}
        self._web_runner: Optional[web.AppRunner] = None

    async def setup_hook(self) -> None:
        await self._start_healthcheck_server()
        self._register_commands()
        await self.tree.sync()
        logger.info("Đã đồng bộ Slash Commands.")
        self.persona_rotation_loop.start()

    async def close(self) -> None:
        if self.persona_rotation_loop.is_running():
            self.persona_rotation_loop.cancel()
        if self._web_runner is not None:
            await self._web_runner.cleanup()
        await super().close()

    async def _start_healthcheck_server(self) -> None:
        """Bind to $PORT if provided (required for Render Web Service)."""
        port_raw = os.getenv("PORT", "").strip()
        if not port_raw:
            return
        try:
            port = int(port_raw)
        except ValueError:
            logger.warning("PORT='%s' không hợp lệ, bỏ qua healthcheck server.", port_raw)
            return

        async def handle_health(_request: web.Request) -> web.Response:
            return web.Response(text="Mimic Bot is running!")

        app = web.Application()
        app.router.add_get("/", handle_health)
        app.router.add_get("/health", handle_health)
        self._web_runner = web.AppRunner(app)
        await self._web_runner.setup()
        site = web.TCPSite(self._web_runner, "0.0.0.0", port)
        await site.start()
        logger.info("Healthcheck HTTP server đang lắng nghe tại 0.0.0.0:%s", port)

    async def on_ready(self) -> None:
        logger.info(
            "Bot đã đăng nhập: %s (ID: %s) | %s | Xác suất: %.0f%% | Cooldown: %ss",
            self.user,
            self.user.id if self.user else "?",
            self._format_excluded_summary(),
            TRIGGER_CHANCE * 100,
            COOLDOWN_SECONDS,
        )
        # Ensure an initial persona is chosen if eligible users already exist
        await self.ensure_or_rotate_persona(force=False)

    def is_channel_excluded(
        self, channel: discord.abc.GuildChannel | discord.Thread
    ) -> bool:
        if channel.id in self.excluded_channels:
            return True
        name = (getattr(channel, "name", "") or "").lower()
        if any(pat in name for pat in EXCLUDED_CHANNEL_NAMES):
            return True
        if isinstance(channel, discord.Thread):
            if channel.parent_id and channel.parent_id in self.excluded_channels:
                return True
            if channel.parent is not None:
                parent_name = (getattr(channel.parent, "name", "") or "").lower()
                if any(pat in parent_name for pat in EXCLUDED_CHANNEL_NAMES):
                    return True
        return False

    def _format_excluded_summary(self) -> str:
        parts = [f"#{pat}" for pat in EXCLUDED_CHANNEL_NAMES]
        parts.extend(f"<#{cid}>" for cid in sorted(self.excluded_channels))
        excluded_text = ", ".join(parts) if parts else "không có"
        return f"Toàn bộ kênh (trừ: {excluded_text})"

    # -----------------------------------------------------------------------
    # Persona Management & Gemini Summarization
    # -----------------------------------------------------------------------
    def get_current_persona_id(self) -> Optional[int]:
        raw = self.storage.get_state("current_persona_user_id", "")
        if not raw:
            return None
        try:
            return int(raw)
        except ValueError:
            return None

    def get_persona_selected_at(self) -> float:
        raw = self.storage.get_state("persona_selected_at", "0")
        try:
            return float(raw)
        except ValueError:
            return 0.0

    def get_last_mimic_at(self) -> float:
        raw = self.storage.get_state("last_mimic_at", "0")
        try:
            return float(raw)
        except ValueError:
            return 0.0

    async def _resolve_member(self, guild: discord.Guild, user_id: int) -> Optional[discord.Member]:
        member = guild.get_member(user_id)
        if member is not None:
            return member
        try:
            return await guild.fetch_member(user_id)
        except (discord.NotFound, discord.Forbidden, discord.HTTPException):
            return None

    async def _is_user_in_any_guild(self, user_id: int) -> bool:
        if not self.guilds:
            return True
        for guild in self.guilds:
            if await self._resolve_member(guild, user_id) is not None:
                return True
        return False

    async def ensure_or_rotate_persona(self, force: bool = False) -> Optional[int]:
        now = time.time()
        current_id = self.get_current_persona_id()
        selected_at = self.get_persona_selected_at()
        rotation_seconds = ROTATION_HOURS * 3600

        # Validate current persona is still eligible and not opted out
        if current_id is not None and not force:
            info = self.storage.get_user_info(current_id)
            still_valid = (
                info is not None
                and not info["opted_out"]
                and info["msg_count"] >= MIN_MESSAGES_FOR_PERSONA
                and (now - selected_at) < rotation_seconds
            )
            if still_valid:
                return current_id

        eligible = self.storage.get_eligible_user_ids(MIN_MESSAGES_FOR_PERSONA)
        if not eligible:
            if current_id is not None:
                self.storage.set_state("current_persona_user_id", "")
            return None

        # Filter to members actually present in at least one guild
        present_candidates = [uid for uid in eligible if await self._is_user_in_any_guild(uid)]
        pool = present_candidates or eligible

        if current_id in pool and len(pool) > 1:
            pool = [uid for uid in pool if uid != current_id]

        chosen_id = random.choice(pool)
        self.storage.set_state("current_persona_user_id", str(chosen_id))
        self.storage.set_state("persona_selected_at", str(now))

        info = self.storage.get_user_info(chosen_id)
        logger.info(
            "Đã chọn người nhập vai mới: %s (ID: %s)",
            info["last_display_name"] if info else "?",
            chosen_id,
        )

        if info and (not info["style_profile"] or info["new_msg_since_profile"] >= 15):
            asyncio.create_task(self.update_style_profile(chosen_id))

        return chosen_id

    @tasks.loop(minutes=15)
    async def persona_rotation_loop(self) -> None:
        await self.ensure_or_rotate_persona(force=False)

    @persona_rotation_loop.before_loop
    async def before_persona_rotation(self) -> None:
        await self.wait_until_ready()

    @staticmethod
    def _is_permanent_model_error(exc: Exception) -> bool:
        code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        if code == 404:
            return True
        msg = str(exc).lower()
        return any(
            marker in msg
            for marker in (
                "404",
                "not_found",
                "no longer available",
                "not found for api version",
                "not supported for generatecontent",
            )
        )

    async def _discover_fallback_models(self) -> list[str]:
        """Query Gemini API for live flash models if configured candidates fail."""
        now = time.time()
        if (now - self._last_model_discovery_at) < 1800:
            return []
        self._last_model_discovery_at = now
        discovered: list[str] = []
        try:
            pager = await self.genai_client.aio.models.list()
            async for m in pager:
                name = (getattr(m, "name", "") or "").removeprefix("models/")
                if not name or "gemini" not in name or "flash" not in name:
                    continue
                if any(bad in name for bad in ("tts", "image", "audio", "live", "embedding")):
                    continue
                actions = getattr(m, "supported_actions", None)
                if actions is not None and "generateContent" not in actions:
                    continue
                if name not in self.model_candidates and name not in self.disabled_models:
                    discovered.append(name)
        except Exception as exc:
            logger.warning("Không thể tự dò danh sách model Gemini: %s", exc)
            return []

        if discovered:
            # Prefer newer/lite models first
            discovered.sort(reverse=True)
            self.model_candidates.extend(discovered)
            logger.info("Đã tự dò thêm model Gemini dự phòng: %s", discovered)
        return discovered

    async def _generate_with_fallback(
        self,
        contents: str,
        config: types.GenerateContentConfig,
    ) -> Optional[str]:
        """Try active and fallback Gemini models; switch automatically on errors."""
        now = time.time()
        ordered: list[str] = []
        if self.active_model in self.model_candidates:
            ordered.append(self.active_model)
        for m in self.model_candidates:
            if m not in ordered:
                ordered.append(m)

        candidates = [
            m
            for m in ordered
            if m not in self.disabled_models and self.model_cooldowns.get(m, 0.0) <= now
        ]

        # If all models are temporarily on cooldown, still try them in order as a last resort
        if not candidates:
            candidates = [m for m in ordered if m not in self.disabled_models]

        if not candidates:
            await self._discover_fallback_models()
            candidates = [m for m in self.model_candidates if m not in self.disabled_models]

        tried_discovery = False
        idx = 0
        while idx < len(candidates):
            model_name = candidates[idx]
            idx += 1
            try:
                response = await self.genai_client.aio.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
                text = (response.text or "").strip() if response else ""
                if self.active_model != model_name:
                    logger.info("Đã chuyển model Gemini đang dùng sang: %s", model_name)
                    self.active_model = model_name
                self.model_cooldowns.pop(model_name, None)
                return text or None
            except Exception as exc:
                if self._is_permanent_model_error(exc):
                    self.disabled_models.add(model_name)
                    logger.warning(
                        "Model '%s' không khả dụng (404/retired), tự động chuyển sang model khác: %s",
                        model_name,
                        exc,
                    )
                else:
                    self.model_cooldowns[model_name] = time.time() + 60
                    logger.warning(
                        "Model '%s' gặp lỗi tạm thời, thử model dự phòng tiếp theo: %s",
                        model_name,
                        exc,
                    )

                if idx >= len(candidates) and not tried_discovery:
                    tried_discovery = True
                    new_models = await self._discover_fallback_models()
                    candidates.extend(new_models)

        logger.error("Tất cả các model Gemini (%s) đều thất bại.", self.model_candidates)
        return None

    async def update_style_profile(self, user_id: int) -> None:
        if user_id in self.profiling_users:
            return
        self.profiling_users.add(user_id)
        try:
            messages = self.storage.get_user_messages(user_id, limit=MAX_MESSAGES_PER_USER)
            if len(messages) < 10:
                return

            info = self.storage.get_user_info(user_id)
            display_name = info["last_display_name"] if info else str(user_id)
            sample_block = "\n".join(f"- {m}" for m in messages[-100:])

            prompt = (
                f"Dưới đây là các tin nhắn gần đây của thành viên '{display_name}' trên Discord:\n"
                f"{sample_block}\n\n"
                "Hãy phân tích và tóm tắt ngắn gọn (khoảng 4-6 gạch đầu dòng, tối đa 150 từ) "
                "Style Profile của người này để mô phỏng chính xác:\n"
                "1. Cách viết tắt / chính tả / có dấu hay không dấu / viết hoa.\n"
                "2. Từ lóng, thán từ, câu cửa miệng hay dùng.\n"
                "3. Emoji, kaomoji hoặc dấu câu đặc trưng.\n"
                "4. Giọng điệu và thái độ giao tiếp (nhây, cộc lốc, cà khịa, thân thiện...)."
            )

            profile_text = await self._generate_with_fallback(
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=(
                        "Bạn là chuyên gia phân tích văn phong chat tiếng Việt/Anh trên Discord. "
                        "Chỉ tóm tắt đặc điểm ngôn ngữ thực tế từ dữ liệu, ngắn gọn và súc tích."
                    ),
                    temperature=0.3,
                    max_output_tokens=300,
                ),
            )
            if profile_text:
                self.storage.save_style_profile(user_id, profile_text)
                logger.info("Đã cập nhật Style Profile cho %s (ID: %s)", display_name, user_id)
        except Exception as exc:
            logger.exception("Lỗi khi tóm tắt Style Profile cho %s: %s", user_id, exc)
        finally:
            self.profiling_users.discard(user_id)

    async def generate_mimic_reply(
        self,
        persona_id: int,
        persona_name: str,
        channel_context: list[str],
    ) -> Optional[str]:
        info = self.storage.get_user_info(persona_id)
        if not info:
            return None

        style_profile = info["style_profile"].strip()
        if not style_profile:
            await self.update_style_profile(persona_id)
            info = self.storage.get_user_info(persona_id)
            style_profile = (info["style_profile"] if info else "").strip()

        recent_samples = self.storage.get_user_messages(persona_id, limit=10)
        samples_text = "\n".join(f"- {m}" for m in recent_samples) or "(Chưa có mẫu)"
        context_text = "\n".join(channel_context) or "(Không có ngữ cảnh)"

        system_instruction = (
            f"Bạn đang nhập vai hoàn toàn thành viên Discord tên '{persona_name}'. "
            "TUYỆT ĐỐI KHÔNG đóng vai trợ lý AI, không giải thích, không xin lỗi, không lịch sự kiểu máy móc.\n"
            "Chỉ trả về DUY NHẤT 1 câu chat ngắn tự nhiên (tối đa 1-2 câu ngắn) để chen vào cuộc trò chuyện hiện tại, "
            "viết đúng kiểu viết tắt, từ lóng, emoji, dấu câu và giọng điệu của người này."
        )

        prompt = (
            f"### Style Profile của {persona_name}:\n"
            f"{style_profile or '(Suy ra trực tiếp từ các tin nhắn mẫu bên dưới)'}\n\n"
            f"### 10 tin nhắn mẫu gần nhất của {persona_name}:\n"
            f"{samples_text}\n\n"
            "### 8-10 tin nhắn gần nhất trong kênh hiện tại:\n"
            f"{context_text}\n\n"
            f"Hãy viết 1 câu ngắn tiếp theo mà {persona_name} sẽ nhắn ngay lúc này (chỉ xuất nội dung câu chat, không kèm tên hay ngoặc kép):"
        )

        raw_text = await self._generate_with_fallback(
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.95,
                max_output_tokens=120,
            ),
        )
        if not raw_text:
            return None
        reply = clean_generated_reply(raw_text, persona_name)
        return reply or None

    # -----------------------------------------------------------------------
    # Webhook Sending
    # -----------------------------------------------------------------------
    async def _get_or_create_webhook(
        self, channel: discord.abc.GuildChannel | discord.Thread
    ) -> Optional[discord.Webhook]:
        webhook_channel = channel.parent if isinstance(channel, discord.Thread) else channel
        if not isinstance(webhook_channel, (discord.TextChannel, discord.VoiceChannel)):
            return None

        cached = self.webhook_cache.get(webhook_channel.id)
        if cached is not None:
            return cached

        try:
            webhooks = await webhook_channel.webhooks()
            for wh in webhooks:
                if wh.name == "MimicBot Webhook" and wh.token:
                    self.webhook_cache[webhook_channel.id] = wh
                    return wh

            wh = await webhook_channel.create_webhook(
                name="MimicBot Webhook",
                reason="Mimic Bot gửi tin nhắn nhập vai thành viên",
            )
            self.webhook_cache[webhook_channel.id] = wh
            return wh
        except discord.Forbidden:
            logger.error(
                "Thiếu quyền 'Manage Webhooks' tại kênh #%s (%s). Hãy cấp quyền trong Discord!",
                webhook_channel.name,
                webhook_channel.id,
            )
            return None
        except discord.HTTPException as exc:
            logger.error("Không thể tạo/lấy webhook tại #%s: %s", webhook_channel.name, exc)
            return None

    async def send_via_webhook(
        self,
        channel: discord.TextChannel | discord.VoiceChannel | discord.Thread,
        member: discord.Member,
        content: str,
    ) -> bool:
        webhook = await self._get_or_create_webhook(channel)
        if webhook is None:
            return False

        username = sanitize_webhook_username(member.display_name)
        avatar_url = member.display_avatar.url
        send_kwargs: dict = {
            "content": content,
            "username": username,
            "avatar_url": avatar_url,
            "allowed_mentions": discord.AllowedMentions.none(),
        }
        if isinstance(channel, discord.Thread):
            send_kwargs["thread"] = channel

        try:
            await webhook.send(**send_kwargs)
            return True
        except discord.NotFound:
            # Webhook was deleted externally -> invalidate cache and retry once
            parent_id = channel.parent_id if isinstance(channel, discord.Thread) else channel.id
            self.webhook_cache.pop(parent_id, None)
            webhook = await self._get_or_create_webhook(channel)
            if webhook is None:
                return False
            try:
                await webhook.send(**send_kwargs)
                return True
            except discord.HTTPException as exc:
                logger.error("Lỗi gửi webhook sau khi tạo lại: %s", exc)
                return False
        except discord.HTTPException as exc:
            logger.error("Lỗi khi gửi tin nhắn qua webhook: %s", exc)
            return False

    # -----------------------------------------------------------------------
    # Message Listener (Learn + Cooldown + Probability Trigger)
    # -----------------------------------------------------------------------
    async def on_message(self, message: discord.Message) -> None:
        if message.guild is None:
            return
        if message.author.bot or message.webhook_id is not None:
            return
        if message.type not in (discord.MessageType.default, discord.MessageType.reply):
            return
        if not isinstance(
            message.channel,
            (discord.TextChannel, discord.VoiceChannel, discord.Thread),
        ):
            return
        if self.is_channel_excluded(message.channel):
            return

        perms = message.channel.permissions_for(message.guild.me)
        if not perms.view_channel or not perms.read_message_history:
            return

        # 1. Learn message (respecting opt-out & sliding window)
        user_id = message.author.id
        display_name = message.author.display_name
        if not self.storage.is_opted_out(user_id):
            cleaned = filter_message_for_learning(message)
            if cleaned:
                total_cnt, new_cnt = self.storage.add_message_sliding_window(
                    user_id=user_id,
                    display_name=display_name,
                    content=cleaned,
                    max_messages=MAX_MESSAGES_PER_USER,
                    discord_message_id=message.id,
                    created_at=message.created_at.timestamp(),
                )
                if (
                    total_cnt >= MIN_MESSAGES_FOR_PERSONA
                    and new_cnt >= PROFILE_UPDATE_THRESHOLD
                ):
                    asyncio.create_task(self.update_style_profile(user_id))

        # 2. Check permissions to reply, cooldown & probability trigger
        can_send = perms.send_messages_in_threads if isinstance(message.channel, discord.Thread) else perms.send_messages
        if not (can_send and perms.manage_webhooks):
            return
        now = time.time()
        if (now - self.get_last_mimic_at()) < COOLDOWN_SECONDS:
            return
        if random.random() >= TRIGGER_CHANCE:
            return

        if self.mimic_lock.locked():
            return

        async with self.mimic_lock:
            # Re-check cooldown inside lock to avoid concurrent triggers
            now = time.time()
            if (now - self.get_last_mimic_at()) < COOLDOWN_SECONDS:
                return

            persona_id = await self.ensure_or_rotate_persona(force=False)
            if persona_id is None:
                return

            member = await self._resolve_member(message.guild, persona_id)
            if member is None:
                # Persona user is not in this guild -> rotate once
                persona_id = await self.ensure_or_rotate_persona(force=True)
                if persona_id is None:
                    return
                member = await self._resolve_member(message.guild, persona_id)
                if member is None:
                    return

            # Gather 8-10 recent messages from the channel as context
            history_lines: list[str] = []
            try:
                recent_msgs = [m async for m in message.channel.history(limit=10)]
                for hist_msg in reversed(recent_msgs):
                    if hist_msg.type not in (discord.MessageType.default, discord.MessageType.reply):
                        continue
                    txt = clean_discord_text(hist_msg)
                    if not txt:
                        continue
                    history_lines.append(f"{hist_msg.author.display_name}: {txt[:200]}")
            except discord.Forbidden:
                logger.warning("Thiếu quyền Read Message History tại kênh %s", message.channel.id)
                return

            if not history_lines:
                return

            reply = await self.generate_mimic_reply(
                persona_id=persona_id,
                persona_name=member.display_name,
                channel_context=history_lines[-10:],
            )
            if not reply:
                return

            reply = resolve_custom_emojis(reply, message.guild)
            if not reply:
                return

            sent = await self.send_via_webhook(message.channel, member, reply)
            if sent:
                self.storage.set_state("last_mimic_at", str(time.time()))
                logger.info(
                    "Đã nhập vai '%s' tại #%s: %s",
                    member.display_name,
                    message.channel.name,
                    reply,
                )

    # -----------------------------------------------------------------------
    # Slash Commands
    # -----------------------------------------------------------------------
    def _register_commands(self) -> None:
        @self.tree.error
        async def on_app_command_error(
            interaction: discord.Interaction, error: app_commands.AppCommandError
        ) -> None:
            if isinstance(error, app_commands.MissingPermissions):
                if "administrator" in error.missing_permissions:
                    msg = "Bạn cần quyền **Administrator (Quản trị viên)** hoặc là chủ server để dùng lệnh này."
                else:
                    msg = "Bạn cần quyền **Manage Server (Quản lý máy chủ)** để dùng lệnh này."
            elif isinstance(error, app_commands.CheckFailure):
                msg = (
                    "Bạn không có quyền dùng lệnh này. Chỉ **Chủ server**, thành viên có quyền "
                    "**Administrator**, hoặc người dùng được cấp phép mới có thể chạy `/mimic-scan`."
                )
            else:
                logger.exception("Lỗi slash command: %s", error)
                msg = "Đã xảy ra lỗi khi thực hiện lệnh."

            if interaction.response.is_done():
                await interaction.followup.send(msg, ephemeral=True)
            else:
                await interaction.response.send_message(msg, ephemeral=True)

        @self.tree.command(
            name="mimic-scan",
            description="Quét ngược lịch sử tin nhắn trong kênh không bị cấm để nạp dữ liệu nhập vai ngay.",
        )
        @app_commands.describe(limit="Số tin nhắn gần nhất cần quét (mặc định 500, tối đa 2000)")
        @app_commands.check(is_scan_authorized)
        async def mimic_scan(
            interaction: discord.Interaction,
            limit: app_commands.Range[int, 1, 2000] = 500,
        ) -> None:
            channel = interaction.channel
            if not isinstance(
                channel, (discord.TextChannel, discord.VoiceChannel, discord.Thread)
            ):
                await interaction.response.send_message(
                    "Lệnh này chỉ dùng được trong kênh văn bản, khung chat voice hoặc thread của server.",
                    ephemeral=True,
                )
                return

            if self.is_channel_excluded(channel):
                await interaction.response.send_message(
                    f"Kênh {channel.mention} nằm trong **danh sách bị cấm** nên bot không được phép quét.",
                    ephemeral=True,
                )
                return

            await interaction.response.defer(ephemeral=True)

            opted_out_ids = self.storage.get_opted_out_user_ids()
            scanned_items: list[tuple[int, str, str, float, int]] = []

            try:
                raw_messages = [m async for m in channel.history(limit=limit)]
            except discord.Forbidden:
                await interaction.followup.send(
                    f"Bot thiếu quyền **Read Message History** tại {channel.mention}.",
                    ephemeral=True,
                )
                return
            except discord.HTTPException as exc:
                logger.exception("Lỗi khi quét lịch sử kênh %s: %s", channel.id, exc)
                await interaction.followup.send(
                    "Không thể đọc lịch sử kênh từ Discord lúc này, hãy thử lại sau.",
                    ephemeral=True,
                )
                return

            # Iterate oldest -> newest so sliding window & display names reflect latest state
            for hist_msg in reversed(raw_messages):
                if hist_msg.author.bot or hist_msg.webhook_id is not None:
                    continue
                if hist_msg.type not in (discord.MessageType.default, discord.MessageType.reply):
                    continue
                if hist_msg.author.id in opted_out_ids:
                    continue
                cleaned = filter_message_for_learning(hist_msg)
                if not cleaned:
                    continue
                scanned_items.append(
                    (
                        hist_msg.author.id,
                        hist_msg.author.display_name,
                        cleaned,
                        hist_msg.created_at.timestamp(),
                        hist_msg.id,
                    )
                )

            added_count = self.storage.add_scanned_messages_batch(
                scanned_items, max_messages=MAX_MESSAGES_PER_USER
            )
            eligible_count = len(
                self.storage.get_eligible_user_ids(MIN_MESSAGES_FOR_PERSONA)
            )

            # Pick an initial persona immediately if none is active yet
            if self.get_current_persona_id() is None and eligible_count > 0:
                await self.ensure_or_rotate_persona(force=False)

            await interaction.followup.send(
                f"✅ Đã quét xong **{len(raw_messages)}** tin gần nhất tại {channel.mention}:\n"
                f"• **Tin nhắn mới đã thêm:** {added_count} tin\n"
                f"• **Thành viên đủ tối thiểu {MIN_MESSAGES_FOR_PERSONA} tin để nhập vai:** {eligible_count} người",
                ephemeral=True,
            )

        @self.tree.command(
            name="mimic-channel",
            description="Cấm hoặc bỏ cấm một kênh khỏi phạm vi hoạt động của Mimic Bot.",
        )
        @app_commands.describe(channel="Kênh văn bản hoặc voice muốn cấm/bỏ cấm Mimic Bot")
        @app_commands.checks.has_permissions(manage_guild=True)
        async def mimic_channel(
            interaction: discord.Interaction,
            channel: Union[discord.TextChannel, discord.VoiceChannel],
        ) -> None:
            excluded = self.storage.toggle_excluded_channel(channel.id)
            self.excluded_channels = self.storage.get_excluded_channels()

            action_text = "Đã **CẤM**" if excluded else "Đã **BỎ CẤM**"
            note = ""
            if not excluded and self.is_channel_excluded(channel):
                note = "\n*(Lưu ý: kênh này vẫn đang bị bỏ qua vì tên khớp từ khóa cấm)*"

            await interaction.response.send_message(
                f"{action_text} kênh {channel.mention}.{note}\n"
                f"**Phạm vi hoạt động hiện tại:** {self._format_excluded_summary()}",
                ephemeral=True,
            )

        @self.tree.command(
            name="mimic-status",
            description="Xem trạng thái nhập vai hiện tại, thời gian cooldown và xác suất.",
        )
        @app_commands.checks.has_permissions(manage_guild=True)
        async def mimic_status(interaction: discord.Interaction) -> None:
            now = time.time()
            persona_id = self.get_current_persona_id()
            persona_label = "Chưa chọn (chưa đủ người có dữ liệu)"
            if persona_id is not None:
                info = self.storage.get_user_info(persona_id)
                member = (
                    await self._resolve_member(interaction.guild, persona_id)
                    if interaction.guild
                    else None
                )
                name = (
                    member.display_name
                    if member
                    else (info["last_display_name"] if info else "Không rõ")
                )
                msg_count = info["msg_count"] if info else 0
                persona_label = f"**{name}** (`{persona_id}`) — {msg_count} tin nhắn mẫu"

            elapsed_cd = now - self.get_last_mimic_at()
            remaining_cd = max(0, int(COOLDOWN_SECONDS - elapsed_cd))
            if remaining_cd == 0:
                cooldown_text = "Sẵn sàng ngay (0 phút)"
            else:
                mins, secs = divmod(remaining_cd, 60)
                cooldown_text = f"Còn **{mins} phút {secs} giây**"

            selected_at = self.get_persona_selected_at()
            if persona_id and selected_at > 0:
                rot_remaining = max(0, int(ROTATION_HOURS * 3600 - (now - selected_at)))
                rot_h, rot_rem = divmod(rot_remaining, 3600)
                rot_m = rot_rem // 60
                rotation_text = f"Còn {rot_h} giờ {rot_m} phút (chu kỳ {ROTATION_HOURS}h)"
            else:
                rotation_text = f"Chu kỳ {ROTATION_HOURS}h"

            eligible_count = len(self.storage.get_eligible_user_ids(MIN_MESSAGES_FOR_PERSONA))
            channels_display = self._format_excluded_summary()

            embed = discord.Embed(
                title="🦎 Mimic Bot — Trạng thái hiện tại",
                color=discord.Color.green(),
            )
            embed.add_field(name="Đang nhập vai", value=persona_label, inline=False)
            embed.add_field(name="Cooldown", value=cooldown_text, inline=True)
            embed.add_field(
                name="Xác suất kích hoạt",
                value=f"**{TRIGGER_CHANCE * 100:.1f}%** (mỗi tin nhắn)",
                inline=True,
            )
            embed.add_field(name="Đổi vai tiếp theo", value=rotation_text, inline=False)
            embed.add_field(
                name="Người đủ dữ liệu",
                value=f"{eligible_count} thành viên (tối thiểu {MIN_MESSAGES_FOR_PERSONA} tin)",
                inline=True,
            )
            embed.add_field(
                name="Model Gemini",
                value=f"**{self.active_model}** (dự phòng: {len(self.model_candidates)} model)",
                inline=True,
            )
            embed.add_field(name="Phạm vi kênh", value=channels_display, inline=False)

            await interaction.response.send_message(embed=embed, ephemeral=True)

        @self.tree.command(
            name="mimic-optout",
            description="Tắt hoặc bật việc Mimic Bot học tin nhắn và nhập vai bạn.",
        )
        async def mimic_optout(interaction: discord.Interaction) -> None:
            opted_out = self.storage.toggle_opt_out(
                interaction.user.id, interaction.user.display_name
            )
            if opted_out and self.get_current_persona_id() == interaction.user.id:
                await self.ensure_or_rotate_persona(force=True)

            if opted_out:
                msg = "Bạn đã **TẮT** chế độ học tin nhắn. Mimic Bot sẽ không học hay nhập vai bạn nữa."
            else:
                msg = "Bạn đã **BẬT** lại chế độ học tin nhắn cho Mimic Bot."
            await interaction.response.send_message(msg, ephemeral=True)


def main() -> None:
    if not DISCORD_TOKEN:
        raise SystemExit("Lỗi: Thiếu biến môi trường DISCORD_TOKEN.")
    if not GEMINI_API_KEY:
        raise SystemExit("Lỗi: Thiếu biến môi trường GEMINI_API_KEY.")

    bot = MimicBot()
    bot.run(DISCORD_TOKEN, log_handler=None)


if __name__ == "__main__":
    main()
