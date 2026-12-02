"""Отсев шаблонных разделов РПД перед проверкой на оригинальность.

Идея: идём по тексту документа слева направо и помним, в каком мы разделе: «шаблонном» (титульный лист,
оглавление, объём часов, списки литературы и т. д.) или «содержательном». Раздел определяется по его
заголовку («8. Перечень основной и дополнительной учебной литературы...»). Фрагмент, который в основном
лежит в шаблонном разделе, в проверку не попадает и в процент оригинальности не входит.

Если в документе не нашлось ни одного знакомого заголовка, фильтр ничего не отбрасывает.

Перед этим выполняется первичная проверка: является ли файл рабочей программой дисциплины вообще
(ensure_is_rpd). Если нет, файл не принимается ни на проверку, ни в эталонную базу.
"""
from __future__ import annotations

import bisect
import logging
import re
from collections import defaultdict

from .pdf_service import TargetChunk

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------------------------
# НАСТРОЙКИ. Это обычные регулярные выражения: фраза из заголовка без номера раздела.
# Номер раздела («8.», «5.2.») искать не нужно: он подставляется автоматически.
# Чтобы начать (или перестать) исключать раздел, добавьте (или удалите) строку в нужном списке.
# ---------------------------------------------------------------------------------------------

# ---- ЭТАП 1. Первичная проверка: это вообще рабочая программа дисциплины? ----
# Заголовки, которые должны быть в любой РПД (номер раздела подставляется автоматически).
# Документ считается РПД, если найдено не меньше RPD_MIN_SHARE этих заголовков.
# Для другого шаблона РПД (другой вуз, другой год) просто поправьте этот список.
RPD_REQUIRED_HEADINGS = [
    r"Наименование дисциплины",                                           # 1.
    r"Перечень планируемых результатов",                                  # 2.
    r"Место дисциплины в структуре",                                      # 3.
    r"Объ[её]м дисциплины",                                               # 4.
    r"Содержание дисциплины",                                             # 5.1.
    r"Учебно\W{0,3}тематический план",                                    # 5.2.
    r"Содержание семинаров",                                              # 5.3.
    r"Перечень учебно\W{0,3}методического обеспечения",                   # 6.
    r"Перечень вопросов, отводимых",                                      # 6.1.
    r"Перечень вопросов, заданий",                                        # 6.2.
    r"Фонд оценочных средств",                                            # 7.
    r"Перечень основной и дополнительной учебной литературы",             # 8.
    r"Перечень ресурсов информационно\W{0,3}телекоммуникационной сети",   # 9.
    r"Методические указания",                                             # 10.
    r"Перечень информационных технологий",                                # 11.
    r"Описание материально\W{0,3}технической базы",                       # 12.
]
RPD_MIN_SHARE = 0.85  # 85%: из 16 заголовков можно пропустить не больше двух

NOT_RPD_MESSAGE = (
    "Загруженный документ не является рабочей программой дисциплины. "
    "Проверьте содержание файла и повторите попытку."
)

# ---- ЭТАП 2. Отсев шаблонных разделов ----
# Шаблонные разделы: в них нет авторского содержания, проверять их не нужно.
EXCLUDED_HEADINGS = [
    r"Наименование дисциплины",                                   # 1. только название
    r"Место дисциплины в структуре",                              # 3. типовая фраза
    r"Объ[её]м дисциплины",                                       # 4. таблица часов
    r"Учебно\W{0,3}тематический план",                            # 5.2. таблица часов
    r"Перечень основной и дополнительной учебной литературы",     # 8. списки литературы и НПА
    r"Перечень ресурсов информационно\W{0,3}телекоммуникационной сети",  # 9. ссылки на ЭБС
    r"Перечень информационных технологий",                        # 11. ПО и справочные системы
    r"Описание материально\W{0,3}технической базы",               # 12. типовое описание
]

# Содержательные разделы: после такого заголовка проверка снова включается.
CONTENT_HEADINGS = [
    r"Перечень планируемых результатов",                          # 2. компетенции
    r"Содержание дисциплины",                                     # 5., 5.1.
    r"Содержание семинаров",                                      # 5.3.
    r"Перечень учебно\W{0,3}методического обеспечения",           # 6.
    r"Перечень вопросов",                                         # 6.1., 6.2.
    r"Фонд оценочных средств",                                    # 7.
    r"Методические указания",                                     # 10.
]

# Страница с 3 и более «точками-заполнителями» (......) считается оглавлением.
TOC_LEADERS_MIN = 3

# Фрагмент, где больше такой доли «цифровых» слов (часы, з.е., 50/34/16), считается таблицей часов.
NUMERIC_SHARE_LIMIT = 0.30

# Фрагмент, где больше такой доли слов-ссылок (http://..., сайт.ru), считается списком ссылок.
LINKS_SHARE_LIMIT = 0.25

# Если в «пограничном» фрагменте после отсева шаблонной части осталось меньше слов, он отбрасывается целиком.
MIN_WORDS_AFTER_TRIM = 15

# ---------------------------------------------------------------------------------------------

_NUMBER = r"(?<![\w.])\d{1,2}(?:\.\d{1,2})*\.?\s*"
_EXCLUDED_RE = re.compile(_NUMBER + "(?:" + "|".join(EXCLUDED_HEADINGS) + ")", re.I)
_CONTENT_RE = re.compile(_NUMBER + "(?:" + "|".join(CONTENT_HEADINGS) + ")", re.I)
_REQUIRED_RES = [re.compile(_NUMBER + "(?:" + title + ")", re.I) for title in RPD_REQUIRED_HEADINGS]
_LEADERS_RE = re.compile(r"[.…]{4,}")
_NUMERIC_TOKEN_RE = re.compile(r"[\d/.,%–\-]+")
_LINK_TOKEN_RE = re.compile(r"(?i)https?:|www\.|%[0-9a-f]{2}|\.(?:ru|com|org|pdf)\b")


def _page_words(chunks: list[TargetChunk]) -> list[str]:
    """Собирает слова страницы из её фрагментов (фрагменты перекрываются, это учитывается)."""
    size = max(c.word_end for c in chunks)
    words = [""] * size
    for chunk in chunks:
        for i, word in enumerate(chunk.text.split()):
            if chunk.word_start + i < size:
                words[chunk.word_start + i] = word
    return words


def _excluded_flags(words: list[str], excluded_now: bool) -> tuple[list[bool], bool]:
    """Для каждого слова страницы: лежит ли оно в шаблонном разделе. Возвращает флаги и состояние на конец страницы."""
    text = " ".join(words)
    events = sorted(
        [(m.start(), True) for m in _EXCLUDED_RE.finditer(text)]
        + [(m.start(), False) for m in _CONTENT_RE.finditer(text)]
    )
    positions = [pos for pos, _ in events]

    flags: list[bool] = []
    offset = 0
    for word in words:
        index = bisect.bisect_right(positions, offset) - 1
        flags.append(events[index][1] if index >= 0 else excluded_now)
        offset += len(word) + 1
    return flags, (events[-1][1] if events else excluded_now)


def _readable(pattern: str) -> str:
    """Регулярное выражение заголовка -> текст для журнала."""
    return pattern.replace(r"\W{0,3}", "-").replace("[её]", "е")


class NotRpdError(ValueError):
    """Загруженный файл не похож на рабочую программу дисциплины."""


def rpd_structure_share(chunks: list[TargetChunk]) -> tuple[float, list[str]]:
    """Доля обязательных заголовков РПД, найденных в тексте, и список ненайденных."""
    by_page: dict[int, list[TargetChunk]] = defaultdict(list)
    for chunk in chunks:
        by_page[chunk.page].append(chunk)

    texts = []
    for page in sorted(by_page):
        text = " ".join(_page_words(by_page[page]))
        if len(_LEADERS_RE.findall(text)) >= TOC_LEADERS_MIN:  # оглавление не считается: заголовки ищем в самом тексте
            continue
        texts.append(text)
    full_text = " ".join(texts)

    missing = [title for title, regex in zip(RPD_REQUIRED_HEADINGS, _REQUIRED_RES) if not regex.search(full_text)]
    share = 1 - len(missing) / len(RPD_REQUIRED_HEADINGS)
    return share, missing


def ensure_is_rpd(chunks: list[TargetChunk]) -> float:
    """Этап 1: пропускает только документы, похожие на РПД. Иначе выбрасывает NotRpdError."""
    share, missing = rpd_structure_share(chunks)
    if share < RPD_MIN_SHARE:
        logger.warning(
            "Документ не опознан как РПД: найдено %.0f%% обязательных заголовков (нужно %.0f%%). Не найдены: %s",
            share * 100, RPD_MIN_SHARE * 100, "; ".join(_readable(m) for m in missing),
        )
        raise NotRpdError(NOT_RPD_MESSAGE)
    logger.info("Документ опознан как РПД: найдено %.0f%% обязательных заголовков", share * 100)
    return share


def select_checked_chunks(chunks: list[TargetChunk]) -> list[TargetChunk]:
    """Оставляет только фрагменты содержательных разделов."""
    by_page: dict[int, list[TargetChunk]] = defaultdict(list)
    for chunk in chunks:
        by_page[chunk.page].append(chunk)

    page_flags: dict[int, list[bool]] = {}
    found_heading = False
    excluded_now = True  # до первого заголовка идут титульный лист и оглавление

    for page in sorted(by_page):
        words = _page_words(by_page[page])
        text = " ".join(words)

        if len(_LEADERS_RE.findall(text)) >= TOC_LEADERS_MIN:  # оглавление: целиком мимо, заголовки в нём не считаются
            page_flags[page] = [True] * len(words)
            continue

        if _EXCLUDED_RE.search(text) or _CONTENT_RE.search(text):
            found_heading = True
        page_flags[page], excluded_now = _excluded_flags(words, excluded_now)

    if not found_heading:  # структура документа не распознана: ничего не отбрасываем
        return list(chunks)

    kept: list[TargetChunk] = []
    for chunk in chunks:
        flags = page_flags[chunk.page][chunk.word_start : chunk.word_end]
        tokens = chunk.text.split()
        content_idx = [i for i, excluded in enumerate(flags) if not excluded]
        if len(content_idx) < MIN_WORDS_AFTER_TRIM:
            continue

        first, last = content_idx[0], content_idx[-1]
        if first > 0 or last < len(tokens) - 1:  # пограничный фрагмент: оставляем только содержательную часть
            chunk = TargetChunk(
                chunk_index=chunk.chunk_index,
                page=chunk.page,
                text=" ".join(tokens[first : last + 1]),
                word_start=chunk.word_start + first,
                word_end=chunk.word_start + last + 1,
            )
            tokens = tokens[first : last + 1]

        numeric = sum(1 for t in tokens if _NUMERIC_TOKEN_RE.fullmatch(t))
        if numeric / len(tokens) > NUMERIC_SHARE_LIMIT:  # таблица часов, «уехавшая» в содержательный раздел
            continue
        links = sum(1 for t in tokens if _LINK_TOKEN_RE.search(t))
        if links / len(tokens) > LINKS_SHARE_LIMIT:  # список ссылок на сайты и приказы
            continue
        kept.append(chunk)
    return kept
