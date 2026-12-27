"""Generate the internal Russian research brief from the measured results."""

import argparse
import csv
import json
import os
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

FONT = Path(os.environ.get("KK_FONTS", "/System/Library/Fonts/Supplemental"))
for name, file in [
    ("Reg", "Arial"),
    ("Bold", "Arial Bold"),
    ("Serif", "Georgia"),
    ("SerifB", "Georgia Bold"),
]:
    fm.registerFont(TTFont(name, str(FONT / (file + ".ttf"))))
W, H = A4
X = 40
RIGHT = W - X
WIDTH = RIGHT - X
INK = "#102F35"
MUTED = "#425C62"
TEAL = "#00685F"
MINT = "#E0F2EC"
GOLD = "#FACB59"
RUST = "#AA3E2A"
TINT = "#F0F4F1"
RULE = "#C9D9D5"
WHITE = "#FFFFFF"
MODELS = {
    "e5": "E5-small",
    "large": "E5-large-instruct",
    "qwen": "Qwen3-Embedding 0.6B",
    "dense": "Среднее трёх",
    "bge": "BGE-reranker-v2-m3",
    "char": "Фрагменты по 3-5 знаков",
    "grammar": "Словарь падежных форм",
}
DENSE = ("e5", "large", "qwen")
DATA = Path("results")


def obj(file):
    return json.loads((DATA / file).read_text())


def tsv(file):
    with (DATA / file).open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def pct(x, unit="%", signed=False):
    q = (Decimal(str(float(x))) * 100).quantize(Decimal(".1"), rounding=ROUND_HALF_UP)
    return (("+" if signed and q > 0 else "") + str(q)).replace(".", ",") + unit


def change(x):
    return pct(x, "", True)


def length(s, font, sz):
    return fm.stringWidth(s, font, sz)


def line(x, y, s, sz=11, font="Reg", color=INK, align="left", limit=None):
    width = length(s, font, sz)
    if limit and width > limit + 0.2:
        raise ValueError(f"Too wide {width:.2f} > {limit:.2f}: {s}")
    if align == "center":
        x -= width / 2
    if align == "right":
        x -= width
    if x < 18 or x + width > W - 18 or y < 15 or y > H - 13:
        raise ValueError(f"Outside page {x} {y} {s}")
    can.setFillColor(HexColor(color))
    can.setFont(font, sz)
    can.drawString(x, H - y, s)
    return x + width


def rule(x, y, x2, ink=RULE, w=0.7):
    can.setStrokeColor(HexColor(ink))
    can.setLineWidth(w)
    can.line(x, H - y, x2, H - y)


def box(x, y, w, h, color, r=9):
    can.setFillColor(HexColor(color))
    can.roundRect(x, H - y - h, w, h, r, fill=1, stroke=0)


def paragraph(
    x, y, s, width=WIDTH, size=11.4, leading=16.3, font="Reg", color=INK, end=None
):
    words = s.split()
    text = ""
    for w in words:
        test = (text + " " + w).strip()
        if length(test, font, size) > width:
            line(x, y, text, size, font, color, limit=width)
            y += leading
            text = w
        else:
            text = test
    line(x, y, text, size, font, color, limit=width)
    if end and y > end:
        raise ValueError(f"Paragraph exceeds {end} at {y}: {text}")
    return y


def heading(index, tag, title):
    rule(X, 46, RIGHT)
    line(X, 32, "TALENTLESS STUDIO", 9.2, "Bold", TEAL)
    line(RIGHT, 32, tag.upper(), 9.2, "Bold", TEAL, "right")
    line(X, 87, title, 25.5 if len(title) <= 31 else 22.5, "SerifB", INK, limit=WIDTH)
    rule(X, 797, RIGHT)
    line(
        X,
        815,
        "Казахский поиск    /    Внутренний отчёт    /    " + DATE,
        9,
        "Reg",
        MUTED,
    )
    line(RIGHT, 815, f"{index:02d}    /    {N_PAGES:02d}", 9, "Bold", TEAL, "right")


def label(y, s):
    line(X, y, s, 14.8, "Bold", INK, limit=WIDTH)


def marked(x, y, text, sz=15):
    before, after = text.split("|")
    x = line(x, y, before, sz, "Serif")
    charw = length("н", "SerifB", sz)
    box(x - 0.3, y - sz * 0.85, charw + 0.8, sz * 1.1, GOLD, 1.2)
    x = line(x, y, "н", sz, "SerifB")
    return line(x + 0.3, y, after, sz, "Serif")


def table(y, headers, values, edges, gap=25, chosen=(), size=10.6):
    for i, row in enumerate([headers, *values]):
        yy = y + i * gap
        accent = i - 1 in chosen and i
        if i == 0 or accent:
            box(X, yy, WIDTH, gap, INK if not i else MINT, 0)
        else:
            rule(X, yy + gap, RIGHT)
        for j, txt in enumerate(row):
            pos = X + 9 if j == 0 else X + edges[j] - 9
            max_w = edges[0] - 17 if j == 0 else edges[j] - edges[j - 1] - 17
            line(
                pos,
                yy + gap * 0.5 + 3.6,
                txt,
                9.4 if not i else size,
                "Bold" if accent or not i else "Reg",
                WHITE if not i else TEAL if accent else INK,
                "left" if j == 0 else "right",
                limit=max_w,
            )
    return y + gap * (len(values) + 1)


def note(y, title, body, h=90):
    box(X, y, WIDTH, h, TINT)
    line(X + 15, y + 22, title, 11.8, "Bold", TEAL, limit=WIDTH - 30)
    paragraph(X + 15, y + 41, body, WIDTH - 30, 10.5, 14.5, color=MUTED, end=y + h - 9)


def link(y, name, url, txt):
    x = line(X, y, name, 10.4, "Bold", TEAL)
    can.linkURL(url, (X, H - y - 3, x, H - y + 10), relative=0, thickness=0)
    line(x + 9, y, txt, 10.0, "Reg", MUTED, limit=RIGHT - x - 9)


def word_mark(x, y, before, cue, after, sz=15):
    x = line(x, y, before, sz, "Serif")
    w = length(cue, "SerifB", sz)
    box(x - 0.1, y - 0.9 * sz, w + 2, 1.1 * sz, GOLD, 1.3)
    x = line(x + 0.8, y, cue, sz, "SerifB")
    return line(x + 1, y, after, sz, "Serif", limit=RIGHT - x - 10)


NAMES = {**MODELS, "base": "E5-base", "kaz": "KazEmbed-V5"}
GROUP = ("large", "base", "kaz", "e5", "qwen", "bge")


def colon_page():
    heading(1, "01   /   Главный опыт", "Что меняет одно двоеточие")
    rr = [
        v
        for v in tsv("colon.tsv")
        if v["family"] == "prior" and v["from"] == "1100" and v["to"] == "0110"
    ]
    m = {(v["model"], v["method"]): v for v in rr}
    ex = m["large", "reverse"]
    direct = m["large", "base"]
    paragraph(
        X,
        116,
        f"Оба запроса задают один маршрут. На 73 новых парах названий E5-large-instruct с вычитанием оценки встречного запроса дала {ex['before_hits']} верных ответов из 292 в первой записи и {ex['after_hits']} во второй. Все буквы остались на своих местах.",
        size=11.9,
        leading=16.5,
        end=167,
    )
    box(X, 179, WIDTH, 101, TINT)
    line(X + 16, 199, "ОДИН МАРШРУТ   /   ИЗ КИНШАСЫ В МОГАДИШО", 8.7, "Bold", TEAL)
    line(X + 16, 226, "1", 11, "Bold", TEAL)
    word_mark(X + 43, 226, "Қайдан", ":", " Киншаса. Қайда Могадишо")
    line(X + 16, 259, "2", 11, "Bold", TEAL)
    word_mark(X + 43, 259, "Қайдан Киншаса. Қайда", ":", " Могадишо")
    paragraph(
        X,
        304,
        "Поиск выбирает между двумя короткими сообщениями. В них названия идут в одном порядке, но направление задаёт падеж. В одном сообщении конечная «н» стоит после первого города, в другом после второго. Как это устроено, видно на странице 4.",
        size=11.1,
        leading=15.7,
        end=353,
    )
    label(382, "Доля верных ответов в двух записях")
    data = [
        [
            NAMES[n],
            pct(m[n, "reverse"]["before"]),
            pct(m[n, "reverse"]["after"]),
            change(m[n, "reverse"]["delta"]),
        ]
        for n in GROUP
    ]
    table(
        398,
        ["Модель", "После «Қайдан»", "После «Қайда»", "Сдвиг, п. п."],
        data,
        [180, 303, 420, WIDTH],
        gap=23.5,
        chosen=(0,),
    )
    paragraph(
        X,
        588,
        f"Из балла каждого текста вычли его балл для обратного маршрута. Без вычитания у E5-large-instruct было {pct(direct['before'])} и {pct(direct['after'])}. С вычитанием разница составила {change(ex['delta'])} п. п. при 95%-м интервале от {change(ex['lo'])} до {change(ex['hi'])}.",
        size=11.1,
        leading=15.8,
        end=645,
    )
    note(
        654,
        "Как проверяли",
        "Сначала перебрали 16 вариантов пунктуации на 32 парах. Затем записали прогноз для одного переноса и проверили на 146 других названиях из Unicode CLDR. Две фразы и два порядка имён дали 292 сравнения. На исходных фрагментах из новостей эффект не повторился (стр. 8). Билетные сервисы не проверяли.",
        115,
    )
    can.linkURL(
        "https://unicode.org/cldr/charts/48/summary/kk.html",
        (X, H - 769, RIGHT, H - 654),
        relative=0,
        thickness=0,
    )
    can.showPage()


def n_or_colon():
    heading(2, "02   /   Два изменения", "На что реагирует поиск")
    paragraph(
        X,
        116,
        "По горизонтали переносим двоеточие. Маршрут сохраняется. По вертикали переносим «н» между «Қайдан» и «Қайда». Отправление и прибытие меняются местами. Проверяем, в каком случае поиск выбирает другой текст.",
        size=11.6,
        leading=16.2,
        end=165,
    )
    box(X, 178, WIDTH, 121, TINT)
    line(X + 13, 198, "ДВОЕТОЧИЕ ПОСЛЕ ПЕРВОЙ МЕТКИ", 8.35, "Bold", TEAL)
    line(X + 270, 198, "ДВОЕТОЧИЕ ПОСЛЕ ВТОРОЙ МЕТКИ", 8.35, "Bold", TEAL)
    for j, txt in enumerate(
        (
            ("Қайдан: А. Қайда Б", "Қайдан А. Қайда: Б", "А → Б"),
            ("Қайда: А. Қайдан Б", "Қайда А. Қайдан: Б", "Б → А"),
        )
    ):
        y = 231 + 44 * j
        for i, s in enumerate(txt[:2]):
            x = X + 14 + 257 * i
            x = line(x, y, txt[2], 11, "Bold", TEAL)
            x += 14
            for ch in s:
                if ch in ("н", ":"):
                    w = length(ch, "SerifB", 13)
                    box(
                        x - 0.25,
                        y - 11,
                        w + 0.9,
                        14,
                        GOLD if ch == ":" else "#9DDED2",
                        1.5,
                    )
                x = line(x, y, ch, 13, "SerifB" if ch in ("н", ":") else "Serif")
    rule(X + 14, 251, RIGHT - 14)
    label(332, "Как часто E5-large-instruct меняет ответ")
    features = {
        v["method"]: v
        for v in tsv("axes.tsv")
        if v["model"] == "large" and v["family"] == "prior" and v["list"] == "cldr73"
    }
    vals = [
        [t, pct(features[m]["flip_colon"]), pct(features[m]["flip_letter"])]
        for t, m in (("Один запрос", "direct"), ("С вычитанием обратного", "contrast"))
    ]
    table(
        349,
        ["Способ", "Перенесли двоеточие", "Перенесли букву «н»"],
        vals,
        [190, 352, WIDTH],
        gap=25.4,
        chosen=(1,),
    )
    paragraph(
        X,
        448,
        "Частота смены выбора отличается от точности. С вычитанием в 249 из 292 четвёрок модель во всех четырёх записях трактовала город после двоеточия как пункт назначения. Без вычитания чаще всего выигрывал один и тот же текст.",
        size=10.9,
        leading=15.5,
        end=498,
    )
    label(523, "Если вернуть оба двоеточия и обе точки")
    labelrow = {
        r["language"]: r
        for r in tsv("labels.tsv")
        if r["model"] == "bge" and r["family"] == "prior" and r["method"] == "reverse"
    }
    vals = [
        [t, labelrow[k]["source_hits"] + " / 292", labelrow[k]["goal_hits"] + " / 292"]
        for k, t in (
            ("kk", "Қайдан / Қайда"),
            ("en", "From / To"),
            ("ru", "Откуда / Куда"),
            ("kk_city", "Жөнелу қаласы / Келу қаласы"),
        )
    ]
    table(
        538,
        ["BGE с вычитанием", "Сначала откуда", "Сначала куда"],
        vals,
        [229, 372, WIDTH],
        gap=22.4,
        chosen=(0,),
        size=10.2,
    )
    note(
        666,
        "Здесь уже считаем верные ответы",
        "Названия и документы остались казахскими. Меняли только подписи и порядок полей. С одним запросом BGE с метками «Қайдан / Қайда» дала 569 из 584 при отправлении первым и 57 из 584 при прибытии первым. Состав и порядок полей надо проверять отдельно для каждой модели.",
        105,
    )
    can.showPage()


def crossover_page():
    heading(3, "03   /   Смена модели", "Какая модель лучше ищет")
    paragraph(
        X,
        116,
        "Ответ зависит от записи запроса и способа сравнения. На этих 32 парах при вычитании обратного запроса места E5-base и казахской KazEmbed-V5 поменялись, как только мы убрали точки и двоеточия.",
        size=11.9,
        leading=16.6,
        end=165,
    )
    box(X, 177, WIDTH, 92, TINT)
    line(X + 15, 198, "СО ЗНАКАМИ", 8.7, "Bold", TEAL)
    line(X + 123, 200, "Қайдан: Рудный. Қайда: Лисаковск.", 13.9, "Serif")
    rule(X + 14, 221, RIGHT - 14)
    line(X + 15, 246, "БЕЗ ЗНАКОВ", 8.7, "Bold", TEAL)
    line(X + 123, 248, "Қайдан Рудный Қайда Лисаковск", 13.9, "Serif")
    label(302, "Число верных ответов с обратным запросом")
    s = {
        r["model"]: r
        for r in tsv("punctuation.tsv")
        if r["family"] == "prior" and r["method"] == "reverse"
    }
    data = [
        [
            NAMES[n],
            s[n]["full_hits"] + " / 128",
            s[n]["bare_hits"] + " / 128",
            change(s[n]["delta"]),
        ]
        for n in GROUP
    ]
    table(
        319,
        ["Модель", "Со знаками", "Без знаков", "Разница, п. п."],
        data,
        [190, 293, 396, WIDTH],
        gap=23.7,
        chosen=(1, 2),
    )
    paragraph(
        X,
        508,
        "Разница в последней колонке — результат со знаками минус результат без них. Эффект у E5-base составил +12,5 п. п., у KazEmbed-V5 составил −37,5 п. п. Разница двух эффектов равна 50 п. п. при 95%-м интервале от 37,5 до 62,5.",
        size=11.1,
        leading=15.7,
        end=560,
    )
    paragraph(
        X,
        591,
        "KazEmbed-V5 создана на основе E5-base. Проверили, что обе модели получили одинаковые номера токенов для всех 3 456 строк эксперимента. Повтор на процессоре дал те же решения. Почему именно веса стали работать иначе, этот опыт не устанавливает.",
        size=11.1,
        leading=15.7,
        end=652,
    )
    note(
        660,
        "Для обычного поиска вывод другой",
        "Без обратного запроса на полных полях у обеих моделей 129 из 256. После очистки E5-base набрала 145, KazEmbed-V5 набрала 165. Перед заменой модели полезно проверить реальные форматы полей и оба способа сравнения. Общего победителя здесь нет.",
        109,
    )
    can.showPage()


def first():
    summary = obj("letter.json")
    x = summary["dense"]
    heading(4, "04   /   Диагностика", "Одна «н» меняет маршрут")
    paragraph(
        X,
        116,
        "В двух сообщениях совпадают слова, названия городов, их порядок и даже набор токенов. Если перенести одну букву с одного слова на другое, пассажир едет в обратную сторону.",
        size=12.4,
        leading=17.5,
        end=155,
    )
    box(X, 167, WIDTH, 108, TINT)
    line(X + 16, 187, "ОТКУДА", 8.5, "Bold", TEAL)
    line(X + 109, 187, "ФРАГМЕНТ СООБЩЕНИЯ", 8.5, "Bold", TEAL)
    line(X + 16, 216, "Из Алматы", 11, "Bold")
    marked(X + 109, 216, "Алматы қаласына| Астана қаласына", 15.2)
    rule(X + 16, 231, RIGHT - 16)
    line(X + 16, 256, "Из Астаны", 11, "Bold")
    marked(X + 109, 256, "Алматы қаласына Астана қаласына|", 15.2)
    line(
        X,
        294,
        "Пример для объяснения. Алматы и Астана не входили в 32 проверочные пары.",
        9.9,
        "Reg",
        MUTED,
    )
    label(332, "Как часто поиск выбирает верное направление")
    paragraph(
        X,
        352,
        "Три модели кодируют запрос и документ отдельно. Среднее по ним выделено цветом. BGE читает их вместе. Два последних способа обходятся без нейросети.",
        size=10.8,
        leading=15.2,
        color=MUTED,
        end=382,
    )
    vals = [
        [
            desc,
            *[
                pct(summary[m][field]["mean"])
                for field in ("single", "reverse", "head_balanced")
            ],
        ]
        for m, desc in MODELS.items()
    ]
    end = table(
        388,
        ["Способ поиска", "Один запрос", "Два запроса", "Четыре формы"],
        vals,
        [203, 298, 399, WIDTH],
        gap=24.8,
        chosen=(3,),
    )
    paragraph(
        X,
        end + 21,
        "Для двух запросов из оценки исходного маршрута вычитаем оценку обратного. Для четырёх используем «қала», задаём каждый маршрут в двух порядках слов и берём разность средних.",
        size=10.9,
        leading=15.4,
        end=656,
    )
    diff = x["delta_head_balanced"]
    note(
        666,
        "Что удалось изменить без дообучения",
        f"Среднее по трём моделям выросло с {pct(x['single']['mean'])} до {pct(x['head_balanced']['mean'])}. Разница {change(diff['mean'])} п. п., парный 95%-й интервал от {change(diff['ci95'][0])} до {change(diff['ci95'][1])}. Это отдельная проверка на шаблонах. В каждой модели 256 выборов по 32 парам городов. Повторы одной пары учитывались вместе.",
        101,
    )
    can.showPage()


def form():
    heading(5, "05   /   Форма запроса", "От 256 попаданий до нуля")
    paragraph(
        X,
        116,
        "Один маршрут можно записать вопросом или двумя полями. Для простого поиска по фрагментам это оказалось решающим. В обоих случаях алгоритм видит те же два текста и вычитает балл обратного запроса.",
        size=11.9,
        leading=16.5,
        end=168,
    )
    box(X, 181, WIDTH, 126, TINT)
    line(X + 14, 201, "ВОПРОС   /   ИЗ ОМСКА В ТЮМЕНЬ", 8.7, "Bold", TEAL)
    marked(X + 14, 224, "Омбы қаласына| Түмен қаласына қалай жетуге болады?", 13.8)
    rule(X + 14, 243, RIGHT - 14)
    line(X + 14, 262, "ПОЛЯ ПОСЛЕ УДАЛЕНИЯ ЗНАКОВ ПРЕПИНАНИЯ", 8.7, "Bold", TEAL)
    marked(X + 14, 285, "Қайда| Омбы Қайда Түмен", 13.8)
    paragraph(
        X,
        330,
        "В вопросе буква «н» стоит перед городом прибытия. После очистки формы слово «Қайдан» заканчивается на «н» перед городом отправления. Граница двух слов теперь подсказывает противоположный ответ.",
        size=11.2,
        leading=15.8,
        end=380,
    )
    label(405, "Перепроверка на 32 других парах городов")
    stats = tsv("formats.tsv")
    values = []
    for title, model, f in [
        ("Вопрос", "char_clean", "expanded"),
        ("Поля без знаков", "char_clean", "fields"),
        ("Поля со знаками", "char_raw", "fields"),
    ]:
        (r,) = [
            v
            for v in stats
            if v["model"] == model
            and v["split"] == "new"
            and v["format"] == f
            and v["method"] == "reverse"
        ]
        t = round(float(r["ties"]) * 256)
        w = round(float(r["acc"]) * 256 - t / 2)
        values.append([title, str(w), str(256 - w - t), str(t)])
    table(
        422,
        ["Запрос", "Верно", "Ошибка", "Ничья"],
        values,
        [210, 315, 421, WIDTH],
        gap=25,
        chosen=(1,),
    )
    paragraph(
        X,
        549,
        "Сравнили частоты цепочек длиной от трёх до пяти символов, включая пробелы. Даже без вычитания при очистке полей осталось лишь 4 верных ответа из 256. Поиск по фрагментам внутри отдельных слов дал только ничьи.",
        size=11.2,
        leading=16,
        end=609,
    )
    paragraph(
        X,
        618,
        "Поля «Қайдан» и «Қайда» встречаются на сайте КТЖ. Во всех опытах использованы наши фразы и алгоритмы. Работа билетного сервиса не проверялась.",
        size=10.3,
        leading=14.3,
        color=MUTED,
        end=658,
    )
    can.linkURL(
        "https://bilet.railways.kz/?_locale=kz",
        (X, H - 653, RIGHT, H - 603),
        relative=0,
        thickness=0,
    )
    note(
        674,
        "Когда подсказка исчезает",
        "У «Ақтау» и «Ақтөбе» первые три буквы совпадают. По «н Ақт» их различить нельзя. В 9 180 сочетаниях имён нашлось 15 таких пар. На них вопрос дал 60 ничьих из 60, поля после очистки — 44 ничьи. Другие совпадения тоже влияют.",
        95,
    )
    can.showPage()


def proof():
    heading(6, "06   /   Проверка механизма", "Как убрать подсказку")
    paragraph(
        X,
        116,
        "В коротких фразах даже счётчик фрагментов с обратным запросом дошёл до 100%. В «Алматыдан Астанаға» и «Алматы қаласынан Астана қаласына» повторяется «н Аст». В длинных билетах для тех же 64 названий мы убрали эту подсказку.",
        size=11.6,
        leading=16.5,
        end=168,
    )
    box(X, 182, WIDTH, 126, TINT)
    line(
        X + 15,
        203,
        "УСЛОВНЫЙ БИЛЕТ   /   ДВЕ СТРОКИ ОДНОГО МАРШРУТА",
        8.7,
        "Bold",
        TEAL,
    )
    marked(X + 15, 229, "Омбы қаласының орталық теміржол вокзалына|", 13.7)
    line(X + 15, 244, "(жолаушылар залы тәулік бойы ашық)", 10, "Reg", MUTED)
    line(X + 15, 270, "Түмен қаласының орталық теміржол вокзалына", 13.7, "Serif")
    line(X + 15, 285, "(жолаушылар залы тәулік бойы ашық)", 10, "Reg", MUTED)
    inv = tsv("invariants.tsv")
    rows = [r for r in inv if r["style"] == "far"]
    key = min(int(r["clean_char"]) for r in rows)
    word = min(int(r["clean_word"]) for r in rows)
    paragraph(
        X,
        331,
        f"Перенеси выделенную букву на конец слова «вокзалына» во второй строке. В каждой из {len(rows)} пар таких билетов по-прежнему совпадают частоты всех цепочек до {word} слов и до {key} символов включительно после очистки. Порядок городов сохранён.",
        size=11.1,
        leading=15.8,
        end=381,
    )
    label(407, "Помогает ли проверка каждой строки отдельно")
    stats = obj("stations.json")
    vals = [
        [
            MODELS[m],
            *[
                pct(stats[m]["far"][v]["mean"])
                for v in ("whole", "whole_reverse", "line_reverse")
            ],
        ]
        for m in (*DENSE, "dense", "bge")
    ]
    table(
        424,
        ["Модель", "Весь билет", "С вычитанием", "По строкам"],
        vals,
        [192, 287, 410, WIDTH],
        gap=24.3,
        chosen=(3,),
    )
    paragraph(
        X,
        592,
        "С вопросом о городе ни одна модель не поменяла выбор при смене направления. Каждая решила 64 из 128. В последнем столбце сопоставили строки с ролями городов. Если спросить прямо о вокзале, BGE решает 127 из 128 и без разбивки.",
        size=10.9,
        leading=15.4,
        end=652,
    )
    note(
        658,
        "Когда не дают второй билет для сравнения",
        "Задаём каждой строке вопросы «Қай қаладан?» и «Қай қалаға?». По разности баллов выбираем город отправления. На 64 вариантах билета E5-small, E5-large и BGE получили 64 из 64, Qwen 54 из 64. Правило по последней букве перед скобкой даёт 64 из 64. Для такой формы оно проще.",
        111,
    )
    can.showPage()


def draw_bars(y, entries):
    x = X + 180
    w = WIDTH - 240
    for i, (s, v, c) in enumerate(entries):
        top = y + i * 30
        line(X, top + 11, s, 10.8, "Bold" if i in (0, len(entries) - 1) else "Reg")
        box(x, top, w, 12, TINT, 3)
        box(x, top, w * v, 12, c, 3)
        line(RIGHT, top + 11, pct(v), 11, "Bold", c, "right")


def catalog():
    heading(7, "07   /   Поиск по базе", "Сначала найти оба города")
    paragraph(
        X,
        116,
        "Положили в один список 64 сообщения, по два направления для каждой пары городов. Во встречном сообщении названия менялись местами. Во всех сообщениях использовали слово «қала». Запрос оставался кратким.",
        size=11.6,
        leading=16.5,
        end=166,
    )
    scores = tsv("controlled_search.tsv")
    subset = {
        r["method"]: r for r in scores if r["model"] == "dense" and r["doc"] == "head"
    }
    label(195, "Что оказалось на первом месте")
    draw_bars(
        217,
        [
            ("Нужные города", float(subset["base"]["topic"]), TEAL),
            ("Верное направление", float(subset["base"]["top1"]), INK),
            ("Вычитание по всей базе", float(subset["global_reverse"]["top1"]), RUST),
            ("Вычитание в первых двух", float(subset["reverse2"]["top1"]), TEAL),
            (
                "Четыре формы в первых двух",
                float(subset["balanced_head2"]["top1"]),
                TEAL,
            ),
        ],
    )
    paragraph(
        X,
        378,
        "Среднее трёх моделей, по 256 поисков на каждую. Оба нужных сообщения всегда попадали в первые два. Если их затем сравнивала отдельная модель BGE, направление было верным в 99,6% случаев.",
        size=10.4,
        leading=14.5,
        color=MUTED,
        end=423,
    )
    label(453, "Почему тот же приём может навредить")
    paragraph(
        X,
        476,
        "Вычитание убирает часть общей информации о городах. В полной выдаче наверх может выйти посторонний текст. Внутри пары важнее другое. Если один текст выигрывает при обоих запросах, разность позволяет проверить, какой запрос даёт ему большее преимущество.",
        size=11.1,
        leading=15.9,
        end=544,
    )
    h = obj("h1.json")["dense"]["H1"]
    label(577, "Что не подтвердилось")
    paragraph(
        X,
        600,
        f"До замера ожидали, что при переносе окончания с названия на «қала» зависимость от порядка слов увеличится минимум на 20 п. п. Получили {change(h['mean'])} п. п. при 95%-м интервале от {change(h['ci95'][0])} до {change(h['ci95'][1])}. Объяснять ошибки одним порядком слов оснований нет.",
        size=11.1,
        leading=15.9,
        end=655,
    )
    note(
        673,
        "Что считать новым результатом",
        "Смена направления есть в PAWS. В SwitchIR уже описали, почему оба запроса выбирают один ответ. Здесь мы отделили букву, которая меняет смысл, от места двоеточия, которое оставляет маршрут прежним. Научный приоритет не установлен.",
        94,
    )
    can.showPage()


def corpus():
    heading(8, "08   /   Внешняя проверка", "Что происходит в новостях")
    data = obj("h2.json")
    q = data["dense"]
    count = q["H2"]["n"]
    samples = tsv("news.tsv")
    paragraph(
        X,
        117,
        f"В двух частях корпуса MDBKD нашли {len(samples)} фрагментов, в которых встречается {count} сочетание названий в обоих направлениях. Если объединить написания Астана и Нұр-Сұлтан, останется 65 сочетаний. Исходные фразы сохранены.",
        size=11.6,
        leading=16.5,
        end=169,
    )
    label(196, "Если в списке остались два встречных маршрута")
    rows = [
        [
            MODELS[m],
            pct(data[m]["base"]["mean"]),
            pct(data[m]["reverse"]["mean"]),
            change(data[m]["H2"]["mean"]),
        ]
        for m in (*DENSE, "dense", "bge", "char", "grammar")
    ]
    table(
        214,
        ["Способ поиска", "Исходно", "С вычитанием", "Сдвиг, п. п."],
        rows,
        [191, 289, 415, WIDTH],
        gap=24.0,
        chosen=(3,),
    )
    h = q["H2"]
    ok = (
        count >= 20
        and h["mean"] >= 0.1
        and h["ci95"][0] > 0
        and sum(data[m]["H2"]["mean"] > 0 for m in DENSE) >= 2
    )
    title = (
        "Порог второй гипотезы пройден" if ok else "Порог второй гипотезы не пройден"
    )
    note(
        426,
        title,
        f"По трём энкодерам получили {change(h['mean'])} п. п. при 95%-м интервале от {change(h['ci95'][0])} до {change(h['ci95'][1])}. До замера требовались минимум 20 пар, выигрыш не меньше 10 п. п., положительная нижняя граница и рост хотя бы на двух моделях.",
        92,
    )
    label(552, "Как читать этот результат")
    paragraph(
        X,
        574,
        "Каждый текст сопоставили со всеми встречными, до восьми с каждой стороны. Пары названий имеют равный вес. В этом отборе первым всегда упомянут пункт отправления. Поэтому простая проверка порядка тоже даёт 100%. После объединения двух названий столицы выигрыш трёх моделей остался на уровне 21,0 п. п.",
        size=11.2,
        leading=16.2,
        end=642,
    )
    paragraph(
        X,
        666,
        "На исходных фрагментах эффект одного двоеточия со страницы 1 не повторился. У E5-large-instruct с вычитанием доля верных ответов изменилась с 65,5% до 61,7%. Разница −3,8 п. п., 95%-й интервал от −18,0 до +10,9. Направление размечено программно по падежам и словам движения. Люди подборку не проверяли.",
        size=11.2,
        leading=16.2,
        end=752,
    )
    line(
        X,
        775,
        "Исходники и отбор    /    corpus.py, extra.tsv, results/news.tsv, results/h2.json",
        9.5,
        "Reg",
        MUTED,
    )
    can.showPage()


def reader():
    heading(9, "09   /   Понимание", "Если текст уже перед глазами")
    summary = obj("reader.json")
    paragraph(
        X,
        116,
        "Модели видят одно сообщение и выбирают из двух названий город отправления либо прибытия. Меняем местами варианты A и B, вопрос и направление. Измеряем предпочтение первого токена среди двух букв. Свободный ответ может отличаться.",
        size=11.6,
        leading=16.5,
        end=169,
    )
    box(X, 188, WIDTH, 105, TINT)
    marked(X + 15, 217, "Жолаушы Алматы қаласына Астана қаласына| келді.", 14.1)
    line(X + 15, 246, "Жолаушы қай қаладан шықты?", 12.6, "Bold", TEAL)
    line(X + 15, 270, "A) Алматы       B) Астана", 11.6, "Reg", INK)
    line(RIGHT - 14, 270, "Правильный ответ B", 11.3, "Bold", TEAL, "right")
    label(327, "Доля верных выборов из двух букв")
    keys = ("short", "head", "attention", "rule")
    vals = [
        [title, *[pct(summary[n][k]["accuracy"]["mean"]) for k in keys]]
        for title, n in [("Qwen3-VL 2B", "qwen2b"), ("Gemma 3 12B", "gemma12b")]
    ]
    table(
        345,
        ["Текстовая модель", "Кратко", "С «қала»", "Внимание", "Правило"],
        vals,
        [159, 247, 328, 422, WIDTH],
        gap=26,
        chosen=(),
    )
    paragraph(
        X,
        448,
        "«Внимание» просит прочесть обе формы внимательно. «Правило» объясняет, какая форма указывает откуда и какая куда. Оба варианта используют текст с «қала». По 512 решений на условие для каждой модели, 32 пары городов.",
        size=11.1,
        leading=15.8,
        end=512,
    )
    label(538, "Когда модель начинает ответ с пересказа")
    paragraph(
        X,
        560,
        "У Gemma во всех 2 048 заданиях ответ состоял из одной буквы. У Qwen ни один ответ не завершился за 12 токенов. Модель часто повторяла начало предложения. Ни A, ни B не были самым вероятным первым токеном. Верхняя строка таблицы плохо описывает то, что увидел бы читатель.",
        size=11.1,
        leading=15.9,
        end=632,
    )
    note(
        648,
        "Что меняет заданное начало ответа",
        "Повторили опыт, подставив начало ответа в виде поля JSON. Теперь Qwen каждый раз продолжала одной из букв. Для текста с «қала» верной была первая буква в 82,2% случаев, с напоминанием о падежах в 59,4%. Оценивали один следующий токен. По этим числам нельзя судить обо всех чат-ботах.",
        117,
    )
    can.showPage()


def last():
    heading(10, "10   /   Пределы вывода", "Что можно утверждать")
    label(125, "Сильная сторона работы")
    paragraph(
        X,
        149,
        "Казахский язык позволяет менять направление переносом буквы. На 64 других парах E5-large с вычитанием тоже чаще меняла выбор из-за двоеточия, чем из-за «н». С другой инструкцией на казахском разрыв исчез. Менялись сразу язык и формулировка. Нельзя приписать эффект одному языку.",
        size=11.3,
        leading=16,
        end=216,
    )
    label(243, "Чего пока не хватает")
    paragraph(
        X,
        266,
        "Шаблоны и ключи проверены программно. Естественность и однозначность фраз ещё предстоит оценить двум независимым носителям. В комплекте четыре слепых листа по 32 задания для пилотной вычитки. Для научной подачи нужны проверка всего материала и повторная оценка изменённых примеров.",
        size=11.3,
        leading=16,
        end=333,
    )
    label(360, "Как повторить")
    paragraph(
        X,
        383,
        "Для другой модели есть по 292 задания на положение двоеточия и меток, 128 на удаление знаков и 576 отдельных запросов о поездках, переводах и билетах. Ничья даёт полбалла. Средние считают по парам названий. Указаны 95%-е интервалы по 10 000 парным повторным выборкам. В новостях города повторяются, интервалы условны.",
        size=11.1,
        leading=15.6,
        end=456,
    )
    paragraph(
        X,
        480,
        "Код и таблицы содержат ревизии и сохранённые оценки. Без загрузки весов ключевые числа проверяет команда python3 audit.py. Основные гипотезы записаны в PROTOCOL.md. Проверка одной буквы и более строгие билеты описаны отдельно.",
        size=10.8,
        leading=15.3,
        end=535,
    )
    label(570, "Первоисточники и соседние работы")
    link(
        596,
        "PAWS · 2019",
        "https://aclanthology.org/N19-1131/",
        "Перестановка ролей при совпадении слов",
    )
    link(
        618,
        "NevIR · 2024",
        "https://aclanthology.org/2024.eacl-long.139/",
        "Проверка поиска на двух противоположных запросах",
    )
    link(
        640,
        "Cassaigne и др. · 2017",
        "https://journals.sagepub.com/doi/10.3233/FI-2017-1553",
        "Равенство частот непрерывных фрагментов",
    )
    link(
        662,
        "Қазақ тілі ұлттық корпусы",
        "https://api.qazcorpus.kz/learner/",
        "Барыс септік и шығыс септік",
    )
    link(
        684,
        "MDBKD · 2025",
        "https://huggingface.co/datasets/kz-transformers/multidomain-kazakh-dataset/tree/7a1fcdf9830b1c34b44b3038aafb672447f41890",
        "Корпус, разделы leipzig и kazakhNews",
    )
    link(
        706,
        "SwitchIR · 2026",
        "https://arxiv.org/html/2611.15417v1",
        "Предпочтение одного текста при обращении направления",
    )
    rule(X, 718, RIGHT)
    paragraph(
        X,
        735,
        "Работа подготовлена с помощью ИИ, включая постановку опытов, код, анализ и текст. Авторская проверка и решение о публикации остаются открытыми. Материалы не отправлялись в журнал или на конференцию.",
        size=10.1,
        leading=14.3,
        color=MUTED,
        end=782,
    )
    can.showPage()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", type=int, nargs="+", choices=range(1, 11))
    parser.add_argument(
        "--output", type=Path, default=Path("output/pdf/kazakh-direction.pdf")
    )
    parser.add_argument("--date", default="27–28 декабря 2026")
    args = parser.parse_args()
    DATE = args.date
    N_PAGES = 10
    args.output.parent.mkdir(exist_ok=True, parents=True)
    can = canvas.Canvas(str(args.output), pagesize=A4, invariant=1, pageCompression=1)
    can.setTitle("Буква, двоеточие и выбор маршрута. Проверка казахского поиска")
    can.setAuthor("Talentless Studio")
    pages = (
        colon_page,
        n_or_colon,
        crossover_page,
        first,
        form,
        proof,
        catalog,
        corpus,
        reader,
        last,
    )
    assert len(pages) == N_PAGES
    for page in args.pages or range(1, N_PAGES + 1):
        pages[page - 1]()
    can.save()
    print(args.output)
