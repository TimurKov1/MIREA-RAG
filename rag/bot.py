import asyncio
import logging
import os
from contextlib import suppress
from functools import partial

from aiogram import Bot, Dispatcher, F, Router
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.filters import Command
from aiogram.types import FSInputFile, Message

from rag.agent import load_assistant
from rag.ask import HISTORY_TURNS, plain, respond
from rag.attachments import load_attachments, source_attachments
from rag.search import Searcher, open_searcher
from rag.telegram_format import NEW_DIALOG, format_reply, main_keyboard
from rag.ticket_bot import (
    TicketSettings, begin_ticket, deliver_ticket_event, operator_question, requests_operator, router as ticket_router,
)
from rag.tickets import TicketStore

GREETING = ("Здравствуйте! Я помощник приёмной комиссии РТУ МИРЭА. Задайте вопрос о поступлении: программы, баллы, "
            "стоимость, документы, сроки. Я отвечаю по материалам сайта priem.mirea.ru и указываю источники.")
TYPING_INTERVAL = 4.0
STATUS_DELAY = 1.5
STATUS_REQUEST_TIMEOUT = 3.0

dp = Dispatcher()
questions = Router(name="questions")
dp.include_routers(ticket_router, questions)
histories = {}
locks = {}


@dp.message(Command("start"))
async def start(message: Message, tickets=None):
    menu = main_keyboard(bool(tickets)) if message.chat.type == "private" else None
    await message.answer(GREETING, reply_markup=menu)


@dp.message(F.chat.type == "private", F.text == NEW_DIALOG)
@dp.message(Command("new"))
async def new(message: Message, tickets=None):
    chat_id = message.chat.id
    async with locks.setdefault(chat_id, asyncio.Lock()):
        histories.pop(chat_id, None)
        menu = main_keyboard(bool(tickets)) if message.chat.type == "private" else None
        await message.answer("Начали сначала. Задайте вопрос.", reply_markup=menu)


async def send(send_text, html_text, plain_text, *, reply_markup=None):
    """Отправляет часть ответа с разметкой; если Telegram её не принял, тот же текст без разметки."""
    markup = {"reply_markup": reply_markup} if reply_markup else {}
    try:
        await send_text(html_text, parse_mode="HTML", disable_web_page_preview=True, **markup)
    except TelegramBadRequest:
        logging.warning("Telegram не принял разметку, отправляю простым текстом")
        await send_text(plain_text[:4096], disable_web_page_preview=True, **markup)


async def keep_typing(message: Message):
    while True:
        try:
            await message.bot.send_chat_action(message.chat.id, "typing")
        except TelegramAPIError:
            logging.debug("Не удалось обновить индикатор набора", exc_info=True)
        await asyncio.sleep(TYPING_INTERVAL)


class ReplyProgress:
    def __init__(self, message: Message):
        self.message = message
        self.status = None
        self.text = "Обрабатываю вопрос…"
        self.changed = asyncio.Event()
        self.done = asyncio.Event()

    def update(self, text):
        if text != self.text:
            self.text = text
            self.changed.set()

    def stop(self):
        self.done.set()
        self.changed.set()

    async def watch(self):
        try:
            await asyncio.wait_for(self.done.wait(), timeout=STATUS_DELAY)
            return
        except TimeoutError:
            self.changed.set()

        displayed = None
        while True:
            await self.changed.wait()
            self.changed.clear()
            if self.done.is_set():
                return
            text = self.text
            if text == displayed:
                continue
            try:
                async with asyncio.timeout(STATUS_REQUEST_TIMEOUT):
                    if self.status is None:
                        self.status = await self.message.answer(text)
                    else:
                        await self.status.edit_text(text)
                displayed = text
            except (TelegramAPIError, TimeoutError):
                logging.debug("Не удалось обновить сообщение о ходе работы", exc_info=True)


async def send_reply(message: Message, text, sources, status, *, menu=None):
    first, *remaining = format_reply(text, sources)
    if status is None or menu is not None:
        await send(message.answer, *first, reply_markup=menu)
        if status is not None:
            with suppress(TelegramAPIError):
                await status.delete()
    else:
        try:
            await send(status.edit_text, *first)
        except TelegramAPIError:
            with suppress(TelegramAPIError):
                await status.delete()
            await send(message.answer, *first, reply_markup=menu)
    for part in remaining:
        await send(message.answer, *part)


async def send_attachments(message: Message, sources, attachments):
    for number, path, filename in source_attachments(sources, attachments):
        try:
            await message.answer_document(FSInputFile(path, filename=filename))
        except (TelegramAPIError, OSError, TimeoutError):
            logging.warning("Не удалось отправить вложение %s", path.name, exc_info=True)


@questions.message()
async def handle(message: Message, searcher: Searcher, graph, attachments=None, tickets=None, ticket_settings=None):
    if ticket_settings and message.chat.id == ticket_settings.staff_chat_id:
        return
    if not message.text:
        await message.answer("Я понимаю только текстовые вопросы.")
        return
    chat_id = message.chat.id
    async with locks.setdefault(chat_id, asyncio.Lock()):
        history = histories.get(chat_id, [])
        menu = main_keyboard(bool(tickets)) if not history and message.chat.type == "private" else None
        ticket_user = message.from_user.id if tickets and message.chat.type == "private" and message.from_user else None
        if ticket_user and requests_operator(message.text):
            previous = next((item["content"] for item in reversed(history) if item["role"] == "user"), "")
            await begin_ticket(message, tickets, operator_question(message.text, previous))
            return
        handoff = []
        support = {"ticket_user_id": ticket_user, "on_handoff": handoff.append} if ticket_user else {}
        progress = ReplyProgress(message)
        typing = asyncio.create_task(keep_typing(message))
        status = asyncio.create_task(progress.watch())
        try:
            text, found, _ = await respond(graph, searcher, chat_id, message.text, history, on_progress=progress.update, **support)
        except Exception:
            logging.exception("Не удалось обработать вопрос")
            text, found = "Сервис временно недоступен, попробуйте позже.", []
        finally:
            progress.stop()
            typing.cancel()
            with suppress(asyncio.CancelledError):
                await typing
            await status
        await send_reply(message, text.strip() or "Не удалось сформулировать ответ.", found, progress.status, menu=menu)
        histories[chat_id] = (history + [{"role": "user", "content": message.text}, {"role": "assistant", "content": plain(text)}])[-2 * HISTORY_TURNS:]
        if attachments:
            await send_attachments(message, found, attachments)
        if handoff:
            await begin_ticket(message, tickets, handoff[0], offer=True)


async def main():
    logging.basicConfig(level=logging.INFO)
    tickets = TicketStore.from_env()
    settings = TicketSettings.from_env() if tickets else None
    if tickets:
        await tickets.initialize()
    graph = await load_assistant()
    bot = Bot(os.environ["TELEGRAM_TOKEN"])
    async with open_searcher() as searcher:
        delivery = asyncio.create_task(tickets.notifications(partial(deliver_ticket_event, bot, settings))) if tickets else None
        try:
            await dp.start_polling(
                bot, searcher=searcher, graph=graph, attachments=load_attachments(),
                tickets=tickets, ticket_settings=settings, histories=histories, close_bot_session=False,
            )
        finally:
            if delivery:
                delivery.cancel()
                with suppress(asyncio.CancelledError):
                    await delivery
            await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
