import asyncio
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiogram.exceptions import TelegramBadRequest
from aiogram.methods import EditMessageText

from rag import bot
from rag.telegram_format import NEW_DIALOG, main_keyboard

pytestmark = pytest.mark.anyio


@pytest.fixture
def message(monkeypatch):
    monkeypatch.setattr(bot, "histories", {})
    monkeypatch.setattr(bot, "locks", {})
    return SimpleNamespace(
        text="Какие документы нужны?",
        chat=SimpleNamespace(id=10, type="private"),
        bot=SimpleNamespace(send_chat_action=AsyncMock()),
        answer=AsyncMock(),
    )


async def test_slow_reply_refreshes_typing_and_replaces_status(monkeypatch, message):
    bot.histories[10] = [{"role": "user", "content": "Предыдущий вопрос"}]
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

    message.answer.assert_awaited_once_with(
        "Ответ", parse_mode="HTML", disable_web_page_preview=True, reply_markup=main_keyboard(False),
    )
    assert message.answer.await_args.kwargs["reply_markup"].keyboard[0][0].text == NEW_DIALOG


async def test_first_slow_reply_shows_menu_in_final_message(message):
    status = SimpleNamespace(edit_text=AsyncMock(), delete=AsyncMock())
    menu = main_keyboard(True)

    await bot.send_reply(message, "Ответ", [], status, menu=menu)

    status.delete.assert_awaited_once()
    status.edit_text.assert_not_called()
    message.answer.assert_awaited_once_with(
        "Ответ", parse_mode="HTML", disable_web_page_preview=True, reply_markup=menu,
    )


async def test_final_reply_is_sent_if_status_can_no_longer_be_edited(message):
    error = TelegramBadRequest(EditMessageText(text="Ответ"), "message to edit not found")
    status = SimpleNamespace(edit_text=AsyncMock(side_effect=error), delete=AsyncMock())

    await bot.send_reply(message, "**Ответ**", [], status)

    status.delete.assert_awaited_once()
    message.answer.assert_awaited_once_with("<b>Ответ</b>", parse_mode="HTML", disable_web_page_preview=True)


async def test_handle_delivers_cited_originals_once_after_text(monkeypatch, message, tmp_path):
    file = tmp_path / "abcdef012345_BRW001.pdf"
    file.touch()
    second_file = tmp_path / "Правила.pdf"
    second_file.touch()
    url = "https://priem.mirea.ru/first"
    second_url = "https://priem.mirea.ru/second"
    sources = [
        {"title": "Сайт", "place": "https://priem.mirea.ru", "chunk_ids": ["page#0"]},
        {"title": "Приказ", "place": url, "chunk_ids": ["first#0", "first#1"]},
        {"title": "Отсутствующий файл", "place": url, "chunk_ids": ["missing#0"]},
        {"title": "Правила / приёма.pdf", "place": second_url, "chunk_ids": ["second#0"]},
    ]
    attachments = {
        "first": {"url": url, "path": file.name, "filename": "Приказ об оплате обучения.pdf"},
        "second": {"url": second_url, "path": second_file.name},
        "missing": {"url": url, "path": "Отсутствует.pdf"},
        "other": {"url": url, "path": "Не процитировано.pdf"},
    }
    (tmp_path / attachments["other"]["path"]).touch()
    monkeypatch.setattr(bot, "source_attachments", partial(bot.source_attachments, data_root=tmp_path))
    monkeypatch.setattr(bot, "STATUS_DELAY", 30)
    reply = "Ответ [1][2][3][4]"
    monkeypatch.setattr(bot, "respond", AsyncMock(return_value=(reply, sources, message.text)))
    uploads = []

    async def upload(document):
        message.answer.assert_awaited_once()
        uploads.append((document.path, document.filename))
        if document.path == file:
            raise OSError("upload failed")

    message.answer_document = AsyncMock(side_effect=upload)
    await bot.handle(message, object(), object(), attachments=attachments)

    assert uploads == [
        (file, "Приказ об оплате обучения.pdf"),
        (second_file, "Правила приёма.pdf"),
    ]
    assert url in message.answer.await_args.args[0]
    assert bot.histories[10][-1]["content"] == reply
