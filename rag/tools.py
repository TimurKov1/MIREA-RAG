from typing import Annotated, Literal

from pydantic import BaseModel, Field

from rag.programs import YEAR, Program, load_programs
from rag.search import tokenize
from rag.tool_results import Source, ToolResult

LEVELS = Literal["бакалавриат", "специалитет", "магистратура", "аспирантура"]
SORT = Literal["budget_places", "paid_places", "pass_budget", "price", "name"]
LIMIT = 20
ABOUT_CHARS = 3000


class Filters(BaseModel):
    """Условия отбора программ. Не заданные поля не учитываются."""
    level: LEVELS | None = Field(None, description="уровень образования")
    institute: str | None = Field(None, description="часть названия института, например «информационных технологий»")
    city: str | None = Field(None, description="часть названия города")
    form: str | None = Field(None, description="форма обучения: очная, очно-заочная, заочная")
    name_contains: str | None = Field(None, description="слово из названия направления или программы, например «безопасность»")
    code_prefix: str | None = Field(None, description="начало кода направления, например «09.03»")
    exam_subject: str | None = Field(None, description="предмет вступительного испытания, например «Физика»")
    duration_years: int | None = Field(None, description="срок обучения в целых годах", ge=1, le=7)
    duration_months: int | None = Field(None, description="срок обучения в месяцах, если он не целое число лет: 5 лет 6 месяцев = 66", ge=1, le=96)
    min_budget_places: int | None = Field(None, description="не меньше стольких бюджетных мест", ge=0)
    max_budget_places: int | None = Field(None, ge=0)
    min_paid_places: int | None = Field(None, ge=0)
    max_paid_places: int | None = Field(None, ge=0)
    min_pass_budget: int | None = Field(None, description="проходной балл на бюджет в прошлом году не ниже", ge=0)
    max_pass_budget: int | None = Field(None, description="проходной балл на бюджет в прошлом году не выше", ge=0)
    min_price: int | None = Field(None, description="базовая стоимость обучения в год не ниже, рублей", ge=0)
    max_price: int | None = Field(None, description="базовая стоимость обучения в год не выше, рублей", ge=0)


def matches(p: Program, f: Filters) -> bool:
    text = lambda *parts: " ".join(x for x in parts if x).lower()
    checks = [
        f.level is None or p.level == f.level,
        f.institute is None or f.institute.lower() in (p.institute or "").lower(),
        f.city is None or f.city.lower() in (p.city or "").lower(),
        f.form is None or f.form.lower() == (p.form or "").lower(),
        f.name_contains is None or f.name_contains.lower() in text(p.direction, p.name),
        f.code_prefix is None or p.code.startswith(f.code_prefix),
        f.exam_subject is None or any(f.exam_subject.lower() in e.subject.lower() for e in p.exams),
        f.duration_years is None or p.duration_months == f.duration_years * 12,
        f.duration_months is None or p.duration_months == f.duration_months,
    ]
    ranges = [(p.budget_places, f.min_budget_places, f.max_budget_places), (p.paid_places, f.min_paid_places, f.max_paid_places),
              (p.pass_budget, f.min_pass_budget, f.max_pass_budget), (p.price, f.min_price, f.max_price)]
    for value, low, high in ranges:
        if low is not None or high is not None:
            checks.append(value is not None and (low is None or value >= low) and (high is None or value <= high))
    return all(checks)


def program_parts(items, separator="\n"):
    parts = []
    for program, text in items:
        if parts:
            parts.append(separator)
        parts.extend([program_source(program), f" {text}"])
    return parts


def describe(p: Program, full=False):
    parts = [p.title, p.level, p.institute or "институт не указан"]
    parts.append(f"места {YEAR}: бюджет {p.budget_places if p.budget_places is not None else 'нет данных'}, платные {p.paid_places if p.paid_places is not None else 'нет данных'}")
    parts.append(f"проходной в прошлом году: на бюджет {p.pass_budget if p.pass_budget is not None else 'нет данных'}, на платное {p.pass_paid if p.pass_paid is not None else 'нет данных'}")
    parts.append(f"базовая цена в год: {p.price} руб." if p.price else "цена: нет данных")
    if full:
        parts += [f"форма: {p.form}, {p.city}", f"срок обучения: {duration_text(p.duration_months)}"]
        if p.prices:
            parts.append("цены: " + ", ".join(f"{k} {v}" for k, v in p.prices.items()))
        if p.avg_pass_budget is not None:
            parts.append(f"средний проходной за три года: {p.avg_pass_budget}")
        if p.pass_budget_by_year:
            parts.append("проходной на бюджет по годам: " + ", ".join(f"{y}: {s}" for y, s in sorted(p.pass_budget_by_year.items())))
        if p.exams:
            parts.append("вступительные испытания: " + "; ".join(f"{e.subject} (мин. {e.min_score})" for e in p.exams))
    text = "; ".join(parts)
    if full and p.about:
        about = "\n".join(f"{name}: {body}" for name, body in p.about.items())
        text += "\n\nО программе:\n" + (about if len(about) <= ABOUT_CHARS else about[:ABOUT_CHARS].rsplit(" ", 1)[0] + " …")
    return text


def duration_text(months):
    if not months:
        return "нет данных"
    if months % 12:
        return f"{months} мес."
    years = months // 12
    return f"{years} {'год' if years == 1 else 'года' if years < 5 else 'лет'}"


def name_score(query_tokens, p: Program):
    tokens = set(tokenize(f"{p.code} {p.direction} {p.name}"))
    return sum(1 for t in query_tokens if t in tokens) / len(query_tokens) if query_tokens else 0


def program_source(program):
    return Source(
        title=program.title,
        place=program.url,
        text="",
        chunk_ids=[f"pages/priem.mirea.ru/{program.file}#0"] if program.file else [],
    )


def resolve(programs, query, level=None):
    """Программа по названию или коду: ("one", программа, похожие), ("many", [(оценка, программа)], лучшая оценка) или ("none", None, None)."""
    tokens = tokenize(query)
    pool = [p for p in programs if level is None or p.level == level]
    exact = [p for p in pool if set(tokenize(p.name)) == set(tokens) or set(tokenize(f"{p.direction} {p.name}")) == set(tokens) or p.code in query]
    if len(exact) == 1:
        p = exact[0]
        similar = [q for s, q in sorted(((name_score(tokens, q), q) for q in pool if q is not p), key=lambda sp: -sp[0]) if s >= 0.99][:3]
        return "one", p, similar
    scored = sorted(((name_score(tokens, p), p) for p in (exact or pool)), key=lambda sp: -sp[0])
    scored = [(s, p) for s, p in scored if s > 0][:5]
    if not scored:
        return "none", None, None
    best = scored[0][0]
    top = [p for s, p in scored if s == best]
    if best >= 0.99 and len(top) == 1:
        return "one", top[0], []
    return "many", scored, best


async def find_programs(
    filters: Filters | None = None,
    sort_by: Annotated[SORT, Field(description="Поле сортировки результата")] = "name",
    descending: Annotated[bool, Field(description="Сортировка по убыванию")] = False,
    limit: Annotated[int, Field(ge=1, le=LIMIT, description="Число программ в результате")] = 10,
) -> ToolResult:
    """Отбирает и сортирует программы по баллам, местам, цене, институту, уровню и предметам.
    Подходит для вопросов о перечнях, самых дорогих программах и программах с наибольшим числом мест.
    """
    criteria = filters or Filters()
    rows = [p for p in load_programs() if matches(p, criteria)]
    if not rows:
        return ToolResult(parts=["Не найдено ни одной программы с такими условиями."])
    field = "title" if sort_by == "name" else sort_by

    def sort_value(program):
        return getattr(program, field)

    known = [p for p in rows if sort_value(p) is not None]
    unknown = [p for p in rows if sort_value(p) is None]
    shown = (sorted(known, key=sort_value, reverse=descending) + unknown)[:limit]
    return ToolResult(parts=[
        f"Найдено программ: {len(rows)}, показано {len(shown)} (данные на {YEAR} год).\n",
        *program_parts((p, describe(p)) for p in shown),
    ])


async def count_programs(
    filters: Filters | None = None,
    group_by: Literal["level", "institute", "city", "form"] | None = None,
    count: Annotated[Literal["programs", "directions"], Field(description="Программы (профили) или направления по уникальному коду")] = "programs",
) -> ToolResult:
    """Считает программы или уникальные направления по условиям, с разбивкой по уровню, институту, городу или форме."""
    criteria = filters or Filters()
    rows = [p for p in load_programs() if matches(p, criteria)]
    unit = lambda group: len({p.code for p in group}) if count == "directions" else len(group)
    what = "Направлений подготовки" if count == "directions" else "Программ"
    if group_by is None:
        return ToolResult(parts=[f"{what} с такими условиями: {unit(rows)}."])
    groups = {}
    for p in rows:
        groups.setdefault(getattr(p, group_by) or "не указано", []).append(p)
    return ToolResult(parts=[
        f"{what} с такими условиями: {unit(rows)}. По полю «{group_by}»:\n"
        + "\n".join(f"- {k}: {unit(g)}" for k, g in sorted(groups.items(), key=lambda kv: -unit(kv[1]))),
    ])


async def get_program(
    query: Annotated[str, Field(min_length=2, description="Название или код программы")],
    level: LEVELS | None = None,
) -> ToolResult:
    """Показывает карточку программы по названию или коду с местами, баллами по годам и ценами.
    В карточке также есть срок, предметы, содержание обучения, карьерные возможности, практики и партнёры.
    При неоднозначном названии показывает варианты для уточнения.
    """
    kind, found, extra = resolve(load_programs(), query, level)
    if kind == "none":
        return ToolResult(parts=["Программа с таким названием не найдена."])
    if kind == "one":
        parts = program_parts([(found, describe(found, full=True))])
        if extra:
            parts.append("\nЕсть программы с похожим названием: ")
            parts.extend(program_parts(((p, f"{p.title} ({p.level})") for p in extra), separator="; "))
        return ToolResult(parts=parts)
    head = ("Подходит несколько программ, нужно уточнить (уровень, институт или название):" if extra >= 0.99
            else "Точного совпадения с названием нет. Ближайшие по названию (возможно, нужной программы в базе нет):")
    return ToolResult(parts=[head + "\n", *program_parts((p, describe(p)) for _, p in found)])


async def compare_programs(
    names: Annotated[list[str], Field(min_length=2, max_length=5, description="Названия или коды программ")],
    level: LEVELS | None = None,
) -> ToolResult:
    """Сравнивает от двух до пяти программ по местам, проходным баллам, цене, сроку и вступительным испытаниям."""
    catalog = load_programs()
    programs = []
    for name in names:
        kind, found, extra = resolve(catalog, name, level)
        if kind == "none":
            return ToolResult(parts=[f"Программа «{name}» не найдена. Уточните название."])
        if kind == "many":
            return ToolResult(parts=[
                f"Название «{name}» подходит к нескольким программам, сравнить нельзя, пока не уточнено (уровень, институт или полное название):\n",
                *program_parts((p, describe(p)) for _, p in found),
            ])
        programs.append(found)
    items = []
    for program in programs:
        text = f"{describe(program)}; срок обучения: {duration_text(program.duration_months)}"
        if program.exams:
            text += "; вступительные испытания: " + "; ".join(f"{e.subject} (мин. {e.min_score})" for e in program.exams)
        items.append((program, text))
    metrics = [("проходной балл на бюджет в прошлом году", "pass_budget", "выше"), ("проходной балл на платное в прошлом году", "pass_paid", "выше"),
               ("бюджетных мест", "budget_places", "больше"), ("платных мест", "paid_places", "больше"), ("базовая цена в год, руб.", "price", "выше")]
    compare = []
    for label, field, word in metrics:
        values = [(p, getattr(p, field)) for p in programs if getattr(p, field) is not None]
        if len(values) < 2:
            continue
        top = max(v for _, v in values)
        winners = [p.name for p, v in values if v == top]
        result = "одинаково у всех" if len(winners) == len(values) else f"{word} у: {', '.join(winners)}"
        compare.append(f"- {label}: " + "; ".join(f"{p.name} {v}" for p, v in values) + f" ({result})")
    return ToolResult(parts=[
        f"Сравнение программ (данные на {YEAR} год):\n",
        *program_parts(items),
        "\n\nИтог по показателям:\n" + "\n".join(compare),
    ])
