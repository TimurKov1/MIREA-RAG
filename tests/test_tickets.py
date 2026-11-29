import asyncio
import os
from uuid import uuid4

import pytest
from psycopg import AsyncConnection, sql
from psycopg.conninfo import make_conninfo

from rag.tickets import TicketStore, status_label

pytestmark = pytest.mark.anyio


@pytest.fixture
async def store():
    dsn = os.getenv("TEST_TICKETS_DATABASE_URL")
    if not dsn:
        pytest.skip("TEST_TICKETS_DATABASE_URL is required for PostgreSQL integration")
    name = "support_test_" + uuid4().hex
    schema = sql.Identifier(name)
    async with await AsyncConnection.connect(dsn, autocommit=True) as conn:
        await conn.execute(sql.SQL("CREATE SCHEMA {}").format(schema))
        try:
            scoped = TicketStore(make_conninfo(dsn, options=f"-c search_path={name}"))
            await scoped.initialize()
            yield scoped
        finally:
            await conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(schema))


async def test_ticket_lifecycle_ownership_concurrency_and_delivery(store):
    draft = await store.draft(10, 10, "Старый вопрос")
    ticket_id = draft["id"]
    assert await store.get(10, ticket_id) is None
    assert await store.edit_prompt(ticket_id, 10, draft["revision"], 701)
    draft = await store.edit_draft(10, 701, "Уточнённый вопрос")
    assert await store.submit(ticket_id, 10, draft["revision"] - 1) is None
    assert await store.submit(ticket_id, 20, draft["revision"]) is None

    first, second = await asyncio.gather(*(store.submit(ticket_id, 10, draft["revision"]) for _ in range(2)))
    assert first["status"] == second["status"] == "waiting"
    assert await store.get(20, ticket_id) is None

    delivered = []

    async def send(event):
        delivered.append((event["kind"], event["id"], event["chat_id"]))
        return 501, None

    assert await store.deliver_next(send)
    assert not await store.deliver_next(send)
    claims = await asyncio.gather(store.take(ticket_id, 30, 501), store.take(ticket_id, 40, 501))
    assigned, = [ticket for ticket in claims if ticket]
    operator_id = assigned["operator_id"]
    assert status_label(assigned) == "В работе"
    assert await store.draft_answer(50, 501, "Чужой ответ") is None
    first_reply = await store.draft_answer(operator_id, 501, "Первый черновик")
    last_reply = await store.draft_answer(operator_id, 501, "Уточните в деканате")
    assert await store.answer(ticket_id, operator_id, first_reply["revision"]) is None
    result = await store.answer(ticket_id, operator_id, last_reply["revision"])
    assert result["answer"] == "Уточните в деканате" and status_label(result) == "Ответ готов"
    assert await store.answer(ticket_id, operator_id, last_reply["revision"]) is None

    assert await store.deliver_next(send)

    async def unavailable(event):
        assert event["kind"] == "answered"
        return None, 30

    assert await store.deliver_next(unavailable)
    restarted = TicketStore(store.dsn)
    assert not await restarted.deliver_next(send)
    async with restarted.connection() as conn:
        await conn.execute("UPDATE support_events SET next_attempt=now() WHERE kind='answered'")
    assert await restarted.deliver_next(send)
    assert status_label(await restarted.get(10, ticket_id)) == "Ответ получен"
    assert [event[0] for event in delivered] == ["submitted", "assigned", "answered"]
    assert [row["id"] for row in await restarted.list(10)] == [ticket_id]
    assert not await restarted.list(10, open_only=True)
    assert not await restarted.list(20)


async def test_telegram_ticket_flow(store, monkeypatch):
    from itertools import count
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from aiogram import Bot
    from aiogram.methods import SendMessage
    from aiogram.types import Update

    from rag import bot as rag_bot
    from rag.telegram_format import CONTACT_OPERATOR, MY_TICKETS, NEW_DIALOG
    from rag.ticket_bot import TicketSettings, deliver_ticket_event

    client = Bot("123456:token")
    settings = TicketSettings(-1000, frozenset({30}))
    bot_user = {"id": client.id, "first_name": "Bot", "is_bot": True}
    chat_numbers = count(101)
    message_numbers = count(1)
    update_numbers = count(1)
    texts = []
    history = {10: [{"role": "user", "content": "Уточните <условия> договора & сроки"}]}

    async def telegram(bot, method, **kwargs):
        if isinstance(method, SendMessage):
            message_id = next(chat_numbers)
            texts.append((method, message_id))
            return SimpleNamespace(message_id=message_id)
        return True

    async def update(**payload):
        return await rag_bot.dp.feed_update(
            client, Update.model_validate({"update_id": next(update_numbers), **payload}),
            tickets=store, ticket_settings=settings, histories=history,
        )

    def user(user_id):
        return {"id": user_id, "first_name": "Test", "is_bot": False}

    def message(actor, chat_id, text, *, message_id=None, reply=None):
        author = user(actor) if isinstance(actor, int) else actor
        body = {
            "message_id": message_id or next(message_numbers), "date": 0, "from": author, "text": text,
            "chat": {"id": chat_id, "type": "private" if chat_id > 0 else "supergroup"},
        }
        if reply:
            body["reply_to_message"] = reply
        return body

    async def click(actor, method, msg_id):
        button = method.reply_markup.inline_keyboard[0][0]
        await update(callback_query={
            "id": str(next(message_numbers)), "from": user(actor), "chat_instance": "test",
            "data": button.callback_data, "message": message(bot_user, method.chat_id, method.text, message_id=msg_id),
        })

    async def deliver(event):
        return await deliver_ticket_event(client, settings, event)

    with monkeypatch.context() as patch:
        patch.setattr(client, "session", AsyncMock(side_effect=telegram))
        patch.setattr(rag_bot, "histories", history)
        await update(message=message(10, 10, "/start"))
        menu = texts[-1][0].reply_markup
        assert menu.is_persistent
        assert [[button.text for button in row] for row in menu.keyboard] == [[NEW_DIALOG], [CONTACT_OPERATOR, MY_TICKETS]]
        await update(message=message(10, 10, CONTACT_OPERATOR))
        preview, preview_id = texts[-1]
        assert "<b>Черновик обращения</b>" in preview.text and "&lt;условия&gt; договора &amp; сроки" in preview.text
        assert preview.parse_mode == "HTML" and preview.reply_markup.inline_keyboard[0][0].style == "success"
        assert not await store.deliver_next(deliver)
        await click(10, preview, preview_id)
        assert await store.deliver_next(deliver)
        card, card_id = texts[-1]
        assert card.chat_id == settings.staff_chat_id and "🟡 <b>Ожидает оператора</b>" in card.text
        await update(message=message(10, 10, MY_TICKETS))
        assert texts[-1][0].reply_markup.inline_keyboard[0][0].text.startswith("🟡")

        await click(50, card, card_id)
        assert (await store.list(10))[0]["status"] == "waiting"
        await click(30, card, card_id)
        assert await store.deliver_next(deliver)
        assert texts[-1][0].chat_id == 10 and "🔵 <b>В работе</b>" in texts[-1][0].text
        await update(message=message(10, 10, MY_TICKETS))
        assert texts[-1][0].reply_markup.inline_keyboard[0][0].style == "primary"

        await update(message=message(
            30, settings.staff_chat_id, "Подайте заявление <до пятницы>.",
            reply=message(bot_user, settings.staff_chat_id, card.text, message_id=card_id),
        ))
        answer, answer_id = texts[-1]
        assert answer.chat_id == settings.staff_chat_id
        await click(30, answer, answer_id)
        assert await store.deliver_next(deliver)
        assert texts[-1][0].chat_id == 10 and "Подайте заявление &lt;до пятницы&gt;." in texts[-1][0].text
        assert "🟢 <b>Ответ получен</b>" in texts[-1][0].text
        await update(message=message(10, 10, MY_TICKETS))
        assert texts[-1][0].reply_markup.inline_keyboard[0][0].style == "success"
        await update(message=message(10, 10, "/tickets 1"))
        assert "<b>Ответ оператора</b>" in texts[-1][0].text
        await update(message=message(10, 10, NEW_DIALOG))
        assert 10 not in history and "Начали сначала" in texts[-1][0].text
    await client.session.close()
