import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiogram.exceptions import TelegramBadRequest
from aiogram.methods import EditMessageText

from rag import bot

pytestmark = pytest.mark.anyio


@pytest.fixture
def message(monkeypatch):
    monkeypatch.setattr(bot, "histories", {})
    monkeypatch.setattr(bot, "locks", {})
    return SimpleNamespace(
        text="Какие документы нужны?",
        chat=SimpleNamespace(id=10),
        bot=SimpleNamespace(send_chat_action=AsyncMock()),
        answer=AsyncMock(),
    )


async def test_slow_reply_refreshes_typing_and_replaces_status(monkeypatch, message):
    monkeypatch.setattr(bot, "STATUS_DELAY", 0)
    monkeypatch.setattr(bot, "TYPING_INTERVAL", 0.01)
    shown = asyncio.Event()
    updated = asyncio.Event()
    typing_refreshed = asyncio.Event()
    status = SimpleNamespace(edit_text=AsyncMock())

    async def show_status(text):
        assert text == "Ищу источники…"
        shown.set()
        return status

    async def edit_status(text, **kwargs):
        if text == "Проверяю данные…":
            updated.set()

    async def refresh(chat_id, action):
        assert (chat_id, action) == (10, "typing")
        if message.bot.send_chat_action.await_count == 2:
            typing_refreshed.set()

    async def respond(*args, on_progress):
        on_progress("Ищу источники…")
        await shown.wait()
        on_progress("Проверяю данные…")
        await asyncio.gather(updated.wait(), typing_refreshed.wait())
        return "**Паспорт** [1]", [{"title": "Правила", "place": "https://example.test"}], message.text

    message.answer.side_effect = show_status
    status.edit_text.side_effect = edit_status
    message.bot.send_chat_action.side_effect = refresh
    monkeypatch.setattr(bot, "respond", respond)

    async with asyncio.timeout(2):
        await bot.handle(message, object(), object())

    message.answer.assert_awaited_once_with("Ищу источники…")
    assert status.edit_text.await_args_list[0].args == ("Проверяю данные…",)
    final = status.edit_text.await_args
    assert "<b>Паспорт</b>" in final.args[0] and "https://example.test" in final.args[0]
    assert final.kwargs["parse_mode"] == "HTML"
    assert bot.histories[10][-1]["content"] == "Паспорт [1]"


async def test_fast_reply_sends_no_status(monkeypatch, message):
    monkeypatch.setattr(bot, "STATUS_DELAY", 30)
    monkeypatch.setattr(bot, "respond", AsyncMock(return_value=("Ответ", [], message.text)))

    await bot.handle(message, object(), object())

    message.answer.assert_awaited_once_with("Ответ", parse_mode="HTML", disable_web_page_preview=True)


async def test_final_reply_is_sent_if_status_can_no_longer_be_edited(message):
    error = TelegramBadRequest(EditMessageText(text="Ответ"), "message to edit not found")
    status = SimpleNamespace(edit_text=AsyncMock(side_effect=error), delete=AsyncMock())

    await bot.send_reply(message, "**Ответ**", [], status)

    status.delete.assert_awaited_once()
    message.answer.assert_awaited_once_with("<b>Ответ</b>", parse_mode="HTML", disable_web_page_preview=True)
