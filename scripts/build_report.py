import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "report"
FIG_DIR = ROOT / "artifacts" / "figures"
RESULTS_PATH = ROOT / "artifacts" / "results.json"
PDF_PATH = REPORT_DIR / "final_report.pdf"
MD_PATH = REPORT_DIR / "final_report.md"


def register_fonts():
    regular = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"
    bold = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
    pdfmetrics.registerFont(TTFont("LabRegular", regular))
    pdfmetrics.registerFont(TTFont("LabBold", bold))


def styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "Title",
            parent=base["Title"],
            fontName="LabBold",
            fontSize=22,
            leading=27,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#17202A"),
            spaceAfter=16,
        ),
        "subtitle": ParagraphStyle(
            "Subtitle",
            parent=base["BodyText"],
            fontName="LabRegular",
            fontSize=11,
            leading=15,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#4B5563"),
            spaceAfter=22,
        ),
        "h1": ParagraphStyle(
            "H1",
            parent=base["Heading1"],
            fontName="LabBold",
            fontSize=16,
            leading=20,
            textColor=colors.HexColor("#0F172A"),
            spaceBefore=8,
            spaceAfter=8,
        ),
        "h2": ParagraphStyle(
            "H2",
            parent=base["Heading2"],
            fontName="LabBold",
            fontSize=12.5,
            leading=16,
            textColor=colors.HexColor("#1F2937"),
            spaceBefore=8,
            spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["BodyText"],
            fontName="LabRegular",
            fontSize=9.7,
            leading=13.4,
            textColor=colors.HexColor("#111827"),
            spaceAfter=6,
        ),
        "small": ParagraphStyle(
            "Small",
            parent=base["BodyText"],
            fontName="LabRegular",
            fontSize=8.2,
            leading=10.5,
            textColor=colors.HexColor("#374151"),
            spaceAfter=4,
        ),
        "caption": ParagraphStyle(
            "Caption",
            parent=base["BodyText"],
            fontName="LabRegular",
            fontSize=8.2,
            leading=10.5,
            textColor=colors.HexColor("#4B5563"),
            alignment=TA_CENTER,
            spaceAfter=8,
        ),
    }


def p(text, style):
    return Paragraph(text.replace("\n", "<br/>"), style)


def table(data, widths=None, font_size=8):
    t = Table(data, colWidths=widths, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "LabBold"),
        ("FONTNAME", (0, 1), (-1, -1), "LabRegular"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF7")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def fig(path, caption, width=16.5 * cm):
    image = Image(str(path), width=width, height=width * 0.56)
    return KeepTogether([image, p(caption, S["caption"])])


def fmt(x, digits=3):
    if x is None:
        return "-"
    if isinstance(x, str):
        return x
    if abs(float(x)) >= 1000 or (abs(float(x)) < 1e-3 and float(x) != 0):
        return f"{float(x):.{digits}e}"
    return f"{float(x):.{digits}f}"


def methods_table(rows):
    data = [["Метод", "Итерации", "Время, c", "Статус", "f(x*)", "||grad||"]]
    for row in rows:
        data.append([
            row["method"],
            str(row["iterations"]),
            fmt(row["elapsed"], 4),
            row["message"],
            fmt(row["final_func"], 5),
            fmt(row["final_grad_norm"], 4),
        ])
    return table(data, widths=[2.8 * cm, 2 * cm, 2 * cm, 3 * cm, 2.4 * cm, 2.4 * cm], font_size=7.6)


def build_markdown(results):
    text = []
    text.append("# Продвинутые методы безусловной оптимизации\n")
    text.append("Команда: Габбасов Тимур, Рыбалков Михаил, Багринцев Артем.\n")
    text.append(f"Random seed: {results['seed']}.\n")
    text.append("Данные: публичные наборы LIBSVM для регрессии и бинарной классификации.\n")
    text.append("Реализованы CG, нелинейный CG, L-BFGS, классический HFN и trust-region метод Стейхауга-Тойнта.\n")
    text.append("\n## Основные выводы\n")
    text.append("- CG намного слабее зависит от числа обусловленности, чем градиентный спуск с точным одномерным шагом.\n")
    text.append("- У L-BFGS резкий выигрыш появляется уже при l=1..10; после l≈50 на a9a почти нет улучшения.\n")
    text.append("- HFN и Стейхауг-Тойнт требуют меньше внешних итераций, но выигрывают по времени только если hess_vec дешевле длинного линейного поиска.\n")
    text.append("- На невыпуклой 2D-функции Стейхауг-Тойнт корректно использует отрицательную кривизну и несколько раз выходит на границу доверительной области.\n")
    MD_PATH.write_text("\n".join(text), encoding="utf-8")


def build_pdf(results):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        rightMargin=1.45 * cm,
        leftMargin=1.45 * cm,
        topMargin=1.35 * cm,
        bottomMargin=1.25 * cm,
        title="Продвинутые методы безусловной оптимизации",
        author="Габбасов Тимур, Рыбалков Михаил, Багринцев Артем",
    )

    story = []
    story.append(p("Продвинутые методы безусловной оптимизации", S["title"]))
    story.append(p("CG, нелинейный CG, L-BFGS, усеченный Ньютон и метод Стейхауга-Тойнта", S["subtitle"]))
    story.append(p("<b>Команда:</b> Габбасов Тимур, Рыбалков Михаил, Багринцев Артем.", S["body"]))
    story.append(p(f"<b>Random seed:</b> {results['seed']}. Все случайные разбиения, подвыборки и квадратичные задачи строились с этим seed.", S["body"]))
    story.append(p(
        "Цель работы — реализовать продвинутые методы безусловной оптимизации без явного построения гессиана там, где достаточно операции умножения H·v, и сравнить методы на квадратичных задачах, ML-оракулах и невыпуклой функции Химмельблау.",
        S["body"],
    ))

    story.append(p("Распределение работы", S["h1"]))
    story.append(table([
        ["Участник", "Зона ответственности"],
        ["Габбасов Тимур", "Усеченный Ньютон, метод Стейхауга-Тойнта, анализ отрицательной кривизны"],
        ["Рыбалков Михаил", "ML-оракулы, hess_vec, проверка конечными разностями, датасеты"],
        ["Багринцев Артем", "L-BFGS, нелинейный CG, эксперименты, визуализация и отчет"],
    ], widths=[4.2 * cm, 12.2 * cm], font_size=8.2))

    story.append(p("Данные и окружение", S["h1"]))
    story.append(p(
        "Использованы публичные наборы LIBSVM: abalone и bodyfat для Log-Cosh регрессии, a9a и gisette для Exponential классификации. Для тяжелых наборов использовались фиксированные подвыборки: это позволяет воспроизвести сравнение в локальной среде и сохранить различие между высокими и широкими задачами.",
        S["body"],
    ))
    dataset_rows = [["Датасет", "Задача", "Полный размер", "Размер в опытах", "Плотность"]]
    for name, meta in results["datasets"].items():
        dataset_rows.append([
            name,
            "регрессия" if meta["task"] == "regression" else "классификация",
            f"{meta['full_shape'][0]} x {meta['full_shape'][1]}",
            f"{meta['used_shape'][0]} x {meta['used_shape'][1]}",
            fmt(meta["density"], 3),
        ])
    story.append(table(dataset_rows, widths=[2.5 * cm, 3 * cm, 3.2 * cm, 3.2 * cm, 2.1 * cm], font_size=8))
    story.append(p("Источник данных: LIBSVM Data Sets, regression и binary classification collections.", S["small"]))

    story.append(PageBreak())
    story.append(p("Реализация методов", S["h1"]))
    story.append(p(
        "Линейный CG реализован через одно матрично-векторное произведение на итерацию. Нелинейный CG использует формулу Полака-Рибьера и рестарт при отрицательном beta или потере направления убывания. L-BFGS хранит только пары s,y и применяет двухцикловую рекурсию. ML-оракулы считают H·v без формирования полной матрицы: Aᵀ(D(A v))/m + λv.",
        S["body"],
    ))
    hess_rows = [["Датасет", "Макс. относительная ошибка hess_vec"]]
    for row in results["hess_vec_check"]:
        hess_rows.append([row["dataset"], fmt(row["max_error"], 3)])
    story.append(table(hess_rows, widths=[4 * cm, 5 * cm], font_size=8))
    story.append(p(
        "Разностная проверка показывает ошибки порядка 1e-5..1e-3, что ожидаемо для второй конечной разности при eps=1e-5: ошибка включает как округление, так и неточность самой аппроксимации.",
        S["body"],
    ))

    story.append(p("1. CG, обусловленность и размерность", S["h1"]))
    story.append(fig(FIG_DIR / "cg_conditioning.png", "Рис. 1. На диагональных SPD-задачах CG растет заметно медленнее градиентного спуска при увеличении kappa."))
    story.append(p(
        "Для фиксированного kappa число итераций CG почти не зависит от размерности, если спектр имеет сходное распределение. Градиентный спуск, даже с лучшим шагом на квадратичной модели, сильнее страдает от растянутого спектра и демонстрирует типичное зигзагообразное поведение.",
        S["body"],
    ))

    story.append(p("2. Размер истории L-BFGS", S["h1"]))
    story.append(fig(FIG_DIR / "lbfgs_memory_convergence.png", "Рис. 2. Учет истории резко ускоряет уменьшение нормы градиента на a9a."))
    story.append(fig(FIG_DIR / "lbfgs_memory_time.png", "Рис. 3. Время работы почти перестает улучшаться после l=50."))
    lbfgs_rows = [["l", "Итерации", "Время, c", "Статус"]]
    for row in results["lbfgs_memory"]["summary"]:
        lbfgs_rows.append([str(row["memory"]), str(row["iterations"]), fmt(row["elapsed"], 4), row["message"]])
    story.append(table(lbfgs_rows, widths=[2 * cm, 2.4 * cm, 2.4 * cm, 3.2 * cm], font_size=8))
    story.append(p(
        "Практическое плато появляется около l=10..50: дальше итераций становится немного меньше, но стоимость двухцикловой рекурсии O(nl) начинает компенсировать выигрыш. Минимальная история l=1 уже принципиально лучше l=0, то есть лучше градиентного спуска с тем же линейным поиском.",
        S["body"],
    ))

    story.append(PageBreak())
    story.append(p("3. Сравнение методов на ML-задачах", S["h1"]))
    for name in ["abalone", "a9a", "gisette"]:
        story.append(p(results["datasets"][name]["task"].capitalize() + f": {name}", S["h2"]))
        story.append(fig(FIG_DIR / f"methods_{name}.png", f"Рис. Сравнение GD, NCG, L-BFGS, HFN и trust-region метода на {name}."))
        story.append(methods_table(results["methods"][name]["rows"]))
        story.append(Spacer(1, 0.15 * cm))
    story.append(p(
        "На abalone и a9a усеченный Ньютон и метод Стейхауга-Тойнта делают меньше внешних итераций. На gisette, где n=5000, полный Ньютон не строился из-за памяти, а L-BFGS и trust region оказались лучшими по времени. Это согласуется с теорией: HFN экономит внешние шаги, но платит внутренними hess_vec; L-BFGS дешевле на итерацию и устойчив на широких данных.",
        S["body"],
    ))

    story.append(p("4. Микропрофилирование", S["h1"]))
    story.append(fig(FIG_DIR / "microprofile.png", "Рис. 4. Разложение средней стоимости итерации на a9a."))
    story.append(p(
        "У нелинейного CG и L-BFGS заметную долю времени занимает линейный поиск, потому что условия Вульфа требуют повторных вызовов функции и градиента. У HFN/ST больше времени уходит в оракул и линейную алгебру внутреннего цикла, особенно на широких данных.",
        S["body"],
    ))

    story.append(p("5. Оптимизационная точность и качество предсказания", S["h1"]))
    story.append(fig(FIG_DIR / "prediction_plateau.png", "Рис. 5. Accuracy на test выходит на плато гораздо раньше, чем оптимизационный критерий."))
    pp = results["prediction_plateau"]
    story.append(p(
        f"На a9a тестовая accuracy почти перестает улучшаться около итерации {pp['plateau_iteration']}, когда норма градиента еще равна примерно {fmt(pp['plateau_grad_norm'], 3)}. По времени около {fmt(100 * pp['useless_time_share_estimate'], 1)}% дальнейшего прогона уже почти не улучшает тестовую метрику. Для прикладной задачи разумно выбирать epsilon около 1e-4..1e-6, а не гнаться за 1e-8.",
        S["body"],
    ))

    story.append(PageBreak())
    story.append(p("6. Индивидуальный трек: отрицательная кривизна и Стейхауг-Тойнт", S["h1"]))
    story.append(p(
        "Исследовалась замена линейного поиска в усеченном Ньютоне на trust-region подзадачу, решаемую методом Стейхауга-Тойнта. Если во внутреннем CG встречается направление p с pᵀHp <= 0, алгоритм не пытается продолжать решение неопределенной системы, а идет по этому направлению до границы доверительной области.",
        S["body"],
    ))
    story.append(fig(FIG_DIR / "track_trajectory.png", "Рис. 6. Траектории на функции Химмельблау около области отрицательной кривизны."))
    story.append(fig(FIG_DIR / "track_radius.png", "Рис. 7. Радиус доверительной области увеличивается после удачных граничных шагов и сжимается при плохой модели."))
    story.append(fig(FIG_DIR / "track_ml_no_l2.png", "Рис. 8. Запуск trust-region метода на ML-оракулах при λ=0."))
    tr = results["track"]
    story.append(table([
        ["Метод", "Итерации", "f(x*)", "Отрицательная кривизна"],
        ["HFN + line search", str(tr["classic"]["iterations"]), fmt(tr["classic"]["final_func"], 4), "-"],
        ["Steihaug-Toint", str(tr["steihaug"]["iterations"]), fmt(tr["steihaug"]["final_func"], 4), str(tr["steihaug"]["negative_curvature_steps"])],
    ], widths=[4.2 * cm, 2.2 * cm, 3 * cm, 4 * cm], font_size=8))
    story.append(p(
        "В эксперименте на Химмельблау метод Стейхауга-Тойнта пять раз завершал внутренний цикл по отрицательной кривизне. Это и есть главное отличие от классического HFN: информация о неопределенности гессиана не маскируется fallback-направлением, а используется как продуктивное направление выхода из проблемной области. На ML-оракулах при λ=0 метод сохраняет устойчивость: шаги принимаются через отношение фактического и предсказанного убывания.",
        S["body"],
    ))

    story.append(p("Итоговые выводы", S["h1"]))
    story.append(p(
        "CG полезен как внутренний решатель именно потому, что не требует хранения матриц. L-BFGS дает лучший баланс качества и стоимости на больших ML-задачах, особенно когда хорошей памяти достаточно 10..50 пар. HFN и trust-region варианты выигрывают по числу внешних итераций, но становятся чувствительны к цене hess_vec. Для невыпуклых областей trust-region метод Стейхауга-Тойнта является более надежной версией HFN: он явно обрабатывает отрицательную кривизну и контролирует длину шага радиусом доверительной области.",
        S["body"],
    ))
    story.append(p(
        "Ссылки: LIBSVM regression data — https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/regression.html; LIBSVM binary data — https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary.html.",
        S["small"],
    ))

    doc.build(story)


if __name__ == "__main__":
    register_fonts()
    S = styles()
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    build_markdown(results)
    build_pdf(results)
    print(PDF_PATH)
