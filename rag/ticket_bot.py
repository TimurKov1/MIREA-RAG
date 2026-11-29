import asyncio
import logging
import os
import re
from contextlib import suppress
from dataclasses import dataclass

from aiogram import F, Router
from aiogram.dispatcher.event.bases import SkipHandler
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest, TelegramForbiddenError, TelegramRetryAfter
from aiogram.filters import Command, CommandObject
from aiogram.types import CallbackQuery, ForceReply, InlineKeyboardButton, InlineKeyboardMarkup, Message

from rag.telegram_format import CONTACT_OPERATOR, MY_TICKETS, escape, main_keyboard
from rag.tickets import TICKET_TEXT_LIMIT, status_label

router = Router(name="tickets")
PRIVATE = F.chat.type == "private"
DRAFT_PROMPT = "Ответьте на это сообщение текстом, который нужно передать оператору."
STATUS_ICONS = {"waiting": "🟡", "assigned": "🔵", "answered": "🟢"}
STATUS_STYLES = {"assigned": "primary", "answered": "success"}
OPERATOR_REQUEST = re.compile(
    r"\b(?:позов(?:и|ите)|позвать|вызов(?:и|ите)|вызвать|подключ(?:и|ите|ить)|приглас(?:и|ите|ить))\s+(?:(?:живого|мне)\s+)?"
    r"(?:оператора|куратора|сотрудника|человека)\b|"
    r"\b(?:свяж(?:и|ите)\s+меня|соедин(?:и|ите)\s+меня|связаться|поговорить)\s+с\s+"
    r"(?:оператором|куратором|сотрудником|человеком)\b|"
    r"\b(?:хочу|нужен|нужна)\s+(?:(?:живой|живого)\s+)?(?:оператор[а-я]*|куратор[а-я]*)\b|"
    r"\b(?:обратиться|написать)\s+(?:к\s+)?(?:оператору|куратору|сотруднику)\b|"
    r"\b(?:созда(?:й|йте|ть)|отправ(?:ь|ьте|ить)|оформ(?:и|ите|ить))\s+(?:мне\s+)?обращение\b|"
    r"\b(?:talk|speak|connect me)\s+to\s+(?:a\s+)?(?:human|support agent)\b",
    re.IGNORECASE,
)


def requests_operator(text):
    return text.strip(" !?.").casefold() in {"оператор", "куратор", "человек"} or bool(OPERATOR_REQUEST.search(text))


def operator_question(text, previous):
    request = OPERATOR_REQUEST.search(text)
    if request:
        rest = (text[:request.start()] + " " + text[request.end():]).strip(" ,.!?:—-")
        if rest.casefold() not in {"", "пожалуйста", "хочу", "прошу", "можно", "можешь", "можете"}:
            return rest
    return previous


@dataclass
class TicketSettings:
    staff_chat_id: int
    operators: frozenset[int]

    @classmethod
    def from_env(cls):
        staff_chat_id = int(os.environ["TICKETS_STAFF_CHAT_ID"])
        operators = frozenset(int(value.strip()) for value in os.environ["TICKETS_OPERATOR_IDS"].split(","))
        if staff_chat_id >= 0 or not all(operator > 0 for operator in operators):
            raise ValueError("Для обращений нужны ID закрытой группы и Telegram ID операторов")
        return cls(staff_chat_id, operators)

    def is_operator(self, chat_id, user_id):
        return chat_id == self.staff_chat_id and user_id in self.operators


def ticket_button(text, action, ticket, *, style=None):
    return InlineKeyboardButton(text=text, callback_data=f"ticket:{action}:{ticket['id']}:{ticket['revision']}", style=style)


def ticket_header(ticket_id, status, label):
    return f"<b>Обращение №{ticket_id}</b>\n{STATUS_ICONS[status]} <b>{label}</b>"


def ticket_card(ticket, *, staff=False):
    label = "Ответ сохранён" if staff and ticket["status"] == "answered" else status_label(ticket)
    header = ticket_header(ticket["id"], ticket["status"], label)
    body = f"{header}\n\n<b>Вопрос</b>\n{escape(ticket['question'])}"
    if ticket["answer"] and not staff:
        body += f"\n\n<b>Ответ оператора</b>\n{escape(ticket['answer'])}"
    return body


async def ask_for_question(message, tickets, ticket):
    prompt = await message.answer(
        DRAFT_PROMPT,
        reply_markup=ForceReply(selective=message.chat.type != "private"),
    )
    await tickets.edit_prompt(ticket["id"], ticket["user_id"], ticket["revision"], prompt.message_id)


async def preview(message, tickets, ticket):
    if not ticket["question"]:
        await ask_for_question(message, tickets, ticket)
        return
    await message.answer(
        f"<b>Черновик обращения</b>\n\n<b>Вопрос</b>\n{escape(ticket['question'])}",
        parse_mode="HTML",
        reply_markup=InlineKeyboardMarkup(inline_keyboard=[
            [ticket_button("Отправить оператору", "submit", ticket, style="success")],
            [ticket_button("Изменить", "edit", ticket), ticket_button("Отменить", "cancel", ticket, style="danger")],
        ]),
    )


async def begin_ticket(message, tickets, question, *, offer=False):
    initial_question = question.strip()
    if len(initial_question) > TICKET_TEXT_LIMIT:
        initial_question = ""
    ticket = await tickets.draft(message.from_user.id, message.chat.id, initial_question)
    if offer:
        await message.answer(
            "Можно передать вопрос оператору.",
            reply_markup=InlineKeyboardMarkup(inline_keyboard=[
                [ticket_button("Создать обращение", "preview", ticket, style="primary")],
            ]),
        )
    else:
        await preview(message, tickets, ticket)


@router.message(Command("operator"), PRIVATE)
@router.message(PRIVATE, F.text == CONTACT_OPERATOR)
async def operator_command(message: Message, command: CommandObject | None = None, tickets=None, histories=None):
    if tickets is None:
        await message.answer("Обращения к оператору сейчас недоступны.")
        return
    previous = next(
        (item["content"] for item in reversed((histories or {}).get(message.chat.id, ())) if item["role"] == "user"),
        "",
    )
    await begin_ticket(message, tickets, command.args if command and command.args else previous)


@router.message(Command("tickets"), PRIVATE)
@router.message(PRIVATE, F.text == MY_TICKETS)
async def tickets_command(message: Message, command: CommandObject | None = None, tickets=None):
    if tickets is None:
        await message.answer("Обращения к оператору сейчас недоступны.")
        return
    if command and command.args:
        raw_id = command.args.strip().removeprefix("#").removeprefix("№")
        ticket = await tickets.get(message.from_user.id, int(raw_id)) if re.fullmatch(r"[0-9]{1,18}", raw_id) else None
        await show_ticket(message, ticket)
        return
    rows = await tickets.list(message.from_user.id)
    if not rows:
        await message.answer("У вас пока нет обращений.", reply_markup=main_keyboard(True))
        return
    await message.answer(
        "<b>Мои обращения</b>",
        parse_mode="HTML",
        reply_markup=InlineKeyboardMarkup(inline_keyboard=[
            [ticket_button(
                f"{STATUS_ICONS[ticket['status']]} №{ticket['id']} · {status_label(ticket)}",
                "view", ticket, style=STATUS_STYLES.get(ticket["status"]),
            )]
            for ticket in rows
        ]),
    )


async def show_ticket(message, ticket):
    await message.answer(
        ticket_card(ticket) if ticket else "Обращение не найдено.",
        parse_mode="HTML",
        reply_markup=main_keyboard(True),
    )


@router.message(PRIVATE, F.reply_to_message.text == DRAFT_PROMPT, F.text, ~F.text.startswith("/"))
async def edit_user_draft(message: Message, tickets=None):
    if tickets is None:
        raise SkipHandler
    question = message.text.strip()
    if not question or len(question) > TICKET_TEXT_LIMIT:
        await message.answer(f"Введите текст обращения до {TICKET_TEXT_LIMIT} символов.")
        return
    ticket = await tickets.edit_draft(message.from_user.id, message.reply_to_message.message_id, question)
    if not ticket:
        raise SkipHandler
    await preview(message, tickets, ticket)


@router.message(F.chat.type.in_({"group", "supergroup"}), F.reply_to_message, F.text)
async def prepare_operator_answer(message: Message, tickets=None, ticket_settings=None):
    if not ticket_settings or message.chat.id != ticket_settings.staff_chat_id:
        raise SkipHandler
    if not message.from_user or not ticket_settings.is_operator(message.chat.id, message.from_user.id):
        return
    card_id = message.reply_to_message.message_id
    ticket = await tickets.by_card(card_id)
    if not ticket:
        return
    if ticket["operator_id"] != message.from_user.id or ticket["status"] != "assigned":
        await message.reply("Ответ может подготовить назначенный оператор, пока обращение в работе.")
        return
    answer = message.text.strip()
    if not answer or len(answer) > TICKET_TEXT_LIMIT:
        await message.reply(f"Введите ответ до {TICKET_TEXT_LIMIT} символов.")
        return
    ticket = await tickets.draft_answer(message.from_user.id, card_id, answer)
    if ticket:
        await message.reply(
            f"<b>Черновик ответа · №{ticket['id']}</b>\n\n{escape(answer)}",
            parse_mode="HTML",
            reply_markup=InlineKeyboardMarkup(inline_keyboard=[
                [ticket_button("Отправить пользователю", "answer", ticket, style="success")],
            ]),
        )


@router.callback_query(F.data.startswith("ticket:"))
async def ticket_callback(callback: CallbackQuery, tickets=None, ticket_settings=None):
    parsed = re.fullmatch(r"ticket:([a-z]+):([0-9]{1,18}):([0-9]{1,9})", callback.data or "")
    message = callback.message
    if not tickets or not parsed or not isinstance(message, Message):
        await callback.answer("Действие недоступно", show_alert=True)
        return
    action, raw_id, raw_revision = parsed.groups()
    ticket_id, revision = int(raw_id), int(raw_revision)
    actor = callback.from_user.id
    if action in {"take", "answer"}:
        if not ticket_settings or not ticket_settings.is_operator(message.chat.id, actor):
            await callback.answer("Действие доступно оператору", show_alert=True)
            return
        if action == "take":
            ticket = await tickets.take(ticket_id, actor, message.message_id)
            if not ticket:
                await callback.answer("Обращение уже взяли или закрыли", show_alert=True)
                return
            await callback.answer("Вы взяли обращение")
            with suppress(TelegramAPIError):
                await message.edit_text(
                    ticket_card(ticket, staff=True) + "\n\n<i>Отправьте ответ реплаем на эту карточку.</i>",
                    parse_mode="HTML",
                )
        else:
            ticket = await tickets.answer(ticket_id, actor, revision)
            if not ticket:
                await callback.answer("Этот черновик больше не актуален", show_alert=True)
                return
            await callback.answer("Ответ сохранён")
            with suppress(TelegramAPIError):
                await message.edit_reply_markup(reply_markup=None)
            with suppress(TelegramAPIError):
                await message.bot.edit_message_text(
                    ticket_card(ticket, staff=True), chat_id=message.chat.id, message_id=ticket["operator_message_id"],
                    parse_mode="HTML",
                )
        return

    if message.chat.type != "private" or message.chat.id != actor:
        await callback.answer("Откройте личный чат с ботом", show_alert=True)
        return
    if action == "view":
        ticket = await tickets.get(actor, ticket_id)
        await callback.answer()
        await show_ticket(message, ticket)
        return
    if action == "submit":
        ticket = await tickets.submit(ticket_id, actor, revision)
        if ticket:
            await callback.answer(f"Обращение №{ticket_id}")
            with suppress(TelegramAPIError):
                await message.edit_text(ticket_card(ticket), parse_mode="HTML")
            return
    elif action == "cancel":
        if await tickets.cancel(ticket_id, actor, revision):
            await callback.answer("Черновик отменён")
            with suppress(TelegramAPIError):
                await message.edit_text("Черновик обращения отменён.")
            return
    elif action in {"preview", "edit"}:
        ticket = await tickets.find_draft(ticket_id, actor)
        if ticket and (action == "preview" or ticket["revision"] == revision):
            await callback.answer()
            if action == "preview":
                await preview(message, tickets, ticket)
            else:
                await ask_for_question(message, tickets, ticket)
            return
    await callback.answer("Действие устарело. Откройте /operator.", show_alert=True)


async def deliver_ticket_event(bot, settings, event):
    kind, ticket_id = event["kind"], event["id"]
    try:
        async with asyncio.timeout(20):
            if kind == "submitted":
                sent = await bot.send_message(
                    settings.staff_chat_id, ticket_card(event, staff=True),
                    parse_mode="HTML",
                    reply_markup=InlineKeyboardMarkup(inline_keyboard=[
                        [ticket_button("Взять в работу", "take", event, style="primary")],
                    ]),
                )
            else:
                if kind == "assigned":
                    text = ticket_header(ticket_id, "assigned", "В работе")
                else:
                    header = ticket_header(ticket_id, "answered", "Ответ получен")
                    text = f"{header}\n\n<b>Ответ оператора</b>\n{escape(event['answer'])}"
                sent = await bot.send_message(
                    event["chat_id"], text, parse_mode="HTML",
                    reply_markup=InlineKeyboardMarkup(inline_keyboard=[
                        [ticket_button("Открыть обращение", "view", event)],
                    ]),
                )
        return sent.message_id, None
    except TelegramRetryAfter as error:
        return None, max(1, error.retry_after)
    except (TelegramForbiddenError, TelegramBadRequest):
        logging.warning("Telegram отклонил уведомление %s по обращению №%s", kind, ticket_id)
        return None, 60 if kind == "submitted" else None
    except (TelegramAPIError, TimeoutError):
        logging.warning("Повторим уведомление %s по обращению №%s", kind, ticket_id)
        return None, 30
