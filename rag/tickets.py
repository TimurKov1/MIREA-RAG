import asyncio
import logging
import os
from contextlib import asynccontextmanager

from psycopg import AsyncConnection, Error
from psycopg.rows import dict_row

TICKET_TEXT_LIMIT = 2000

SCHEMA = """
CREATE TABLE IF NOT EXISTS support_tickets (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id bigint NOT NULL,
    chat_id bigint NOT NULL,
    question text NOT NULL,
    status text NOT NULL CHECK (status IN ('draft', 'waiting', 'assigned', 'answered', 'cancelled')),
    operator_id bigint,
    operator_message_id bigint UNIQUE,
    edit_message_id bigint,
    reply_draft text,
    answer text,
    answer_delivered boolean NOT NULL DEFAULT false,
    revision integer NOT NULL DEFAULT 0
);
CREATE UNIQUE INDEX IF NOT EXISTS support_one_draft ON support_tickets (user_id) WHERE status = 'draft';
CREATE INDEX IF NOT EXISTS support_user_tickets ON support_tickets (user_id, id DESC);
CREATE TABLE IF NOT EXISTS support_events (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    ticket_id bigint NOT NULL REFERENCES support_tickets(id),
    kind text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    next_attempt timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    UNIQUE (ticket_id, kind)
);
CREATE INDEX IF NOT EXISTS support_pending_events ON support_events (id) WHERE finished_at IS NULL;
"""

STATUS_LABELS = {"waiting": "Ожидает оператора", "assigned": "В работе", "answered": "Ответ готов"}
VISIBLE = ("waiting", "assigned", "answered")
TICKET_TOOLS = ("get_ticket_status", "list_my_tickets")


def status_label(ticket):
    return "Ответ получен" if ticket["answer_delivered"] else STATUS_LABELS[ticket["status"]]


def user_card(ticket):
    body = f"Обращение №{ticket['id']} · {status_label(ticket)}\n{ticket['question']}"
    if ticket["answer"]:
        body += f"\n\nОтвет оператора\n{ticket['answer']}"
    return body


class TicketStore:
    def __init__(self, dsn):
        self.dsn = dsn

    @classmethod
    def from_env(cls):
        dsn = os.getenv("TICKETS_DATABASE_URL")
        return cls(dsn) if dsn else None

    @asynccontextmanager
    async def connection(self):
        async with await AsyncConnection.connect(self.dsn, row_factory=dict_row, connect_timeout=5) as conn:
            yield conn

    async def initialize(self):
        async with self.connection() as conn:
            await conn.execute(SCHEMA)

    async def one(self, query, params):
        async with self.connection() as conn:
            return await (await conn.execute(query, params)).fetchone()

    async def draft(self, user_id, chat_id, question):
        return await self.one(
            """INSERT INTO support_tickets (user_id, chat_id, question, status) VALUES (%s, %s, %s, 'draft')
            ON CONFLICT (user_id) WHERE status='draft' DO UPDATE SET user_id=EXCLUDED.user_id RETURNING *""",
            (user_id, chat_id, question),
        )

    async def find_draft(self, ticket_id, user_id):
        return await self.one(
            "SELECT * FROM support_tickets WHERE id=%s AND user_id=%s AND status='draft'", (ticket_id, user_id)
        )

    async def edit_prompt(self, ticket_id, user_id, revision, message_id):
        return await self.one(
            """UPDATE support_tickets SET edit_message_id=%s, revision=revision+1
            WHERE id=%s AND user_id=%s AND revision=%s AND status='draft' RETURNING id""",
            (message_id, ticket_id, user_id, revision),
        )

    async def edit_draft(self, user_id, message_id, question):
        return await self.one(
            """UPDATE support_tickets SET question=%s, edit_message_id=NULL, revision=revision+1
            WHERE user_id=%s AND edit_message_id=%s AND status='draft' RETURNING *""",
            (question, user_id, message_id),
        )

    async def cancel(self, ticket_id, user_id, revision):
        return await self.one(
            """UPDATE support_tickets SET status='cancelled'
            WHERE id=%s AND user_id=%s AND revision=%s AND status='draft' RETURNING id""",
            (ticket_id, user_id, revision),
        )

    async def submit(self, ticket_id, user_id, revision):
        async with self.connection() as conn:
            ticket = await (await conn.execute(
                """SELECT * FROM support_tickets WHERE id=%s AND user_id=%s FOR UPDATE""", (ticket_id, user_id)
            )).fetchone()
            if ticket is None or ticket["status"] == "cancelled":
                return None
            if ticket["status"] == "draft":
                if not ticket["question"] or ticket["revision"] != revision:
                    return None
                await conn.execute("UPDATE support_tickets SET status='waiting' WHERE id=%s", (ticket_id,))
                await conn.execute(
                    "INSERT INTO support_events (ticket_id, kind) VALUES (%s, 'submitted')", (ticket_id,)
                )
                ticket["status"] = "waiting"
            return ticket

    async def take(self, ticket_id, operator_id, message_id):
        return await self.one(
            """WITH assigned AS (
                UPDATE support_tickets SET status='assigned', operator_id=%s
                WHERE id=%s AND operator_message_id=%s AND status='waiting' RETURNING *
            ), queued AS (
                INSERT INTO support_events (ticket_id, kind) SELECT id, 'assigned' FROM assigned
            ) SELECT * FROM assigned""",
            (operator_id, ticket_id, message_id),
        )

    async def draft_answer(self, operator_id, message_id, answer):
        return await self.one(
            """UPDATE support_tickets SET reply_draft=%s, revision=revision+1
            WHERE operator_id=%s AND operator_message_id=%s AND status='assigned' RETURNING *""",
            (answer, operator_id, message_id),
        )

    async def answer(self, ticket_id, operator_id, revision):
        return await self.one(
            """WITH answered AS (
                UPDATE support_tickets SET status='answered', answer=reply_draft, reply_draft=NULL
                WHERE id=%s AND operator_id=%s AND revision=%s AND status='assigned' AND reply_draft IS NOT NULL
                RETURNING *
            ), queued AS (
                INSERT INTO support_events (ticket_id, kind) SELECT id, 'answered' FROM answered
            ) SELECT * FROM answered""",
            (ticket_id, operator_id, revision),
        )

    async def by_card(self, message_id):
        return await self.one("SELECT * FROM support_tickets WHERE operator_message_id=%s", (message_id,))

    async def get(self, user_id, ticket_id):
        return await self.one(
            "SELECT * FROM support_tickets WHERE user_id=%s AND id=%s AND status=ANY(%s)",
            (user_id, ticket_id, list(VISIBLE)),
        )

    async def list(self, user_id, limit=10, *, open_only=False):
        statuses = VISIBLE[:2] if open_only else VISIBLE
        async with self.connection() as conn:
            return await (await conn.execute(
                "SELECT * FROM support_tickets WHERE user_id=%s AND status=ANY(%s) ORDER BY id DESC LIMIT %s",
                (user_id, list(statuses), limit),
            )).fetchall()

    async def deliver_next(self, deliver):
        async with self.connection() as conn:
            event = await (await conn.execute(
                """SELECT e.id AS event_id, e.kind, t.* FROM support_events e
                JOIN support_tickets t ON t.id=e.ticket_id
                WHERE e.finished_at IS NULL AND e.next_attempt<=now() AND NOT EXISTS (
                    SELECT 1 FROM support_events earlier
                    WHERE earlier.ticket_id=e.ticket_id AND earlier.id<e.id AND earlier.finished_at IS NULL
                ) ORDER BY e.id LIMIT 1 FOR UPDATE OF e SKIP LOCKED"""
            )).fetchone()
            if event is None:
                return False
            message_id, retry_after = await deliver(event)
            event_id, kind = event["event_id"], event["kind"]
            if retry_after is not None:
                await conn.execute(
                    "UPDATE support_events SET next_attempt=now() + make_interval(secs => %s) WHERE id=%s",
                    (retry_after, event_id),
                )
                return True
            if message_id is not None and kind == "submitted":
                await conn.execute(
                    "UPDATE support_tickets SET operator_message_id=%s WHERE id=%s", (message_id, event["id"])
                )
            if message_id is not None and kind == "answered":
                await conn.execute("UPDATE support_tickets SET answer_delivered=true WHERE id=%s", (event["id"],))
            await conn.execute("UPDATE support_events SET finished_at=now() WHERE id=%s", (event_id,))
            return True

    async def notifications(self, deliver):
        while True:
            try:
                if await self.deliver_next(deliver):
                    continue
            except Error:
                logging.warning("Не удалось обработать уведомления обращений", exc_info=True)
            await asyncio.sleep(2)
