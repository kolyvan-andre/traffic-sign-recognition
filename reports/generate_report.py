"""Генерация Excel/PDF отчётов сравнения архитектур из experiments/*.json."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Spacer, Table, TableStyle, Paragraph

from src.utils import load_all_metrics

REPORT_TITLE = "Сравнение архитектур — классификация дорожных знаков RTSD-R1"

# Колонки итоговой таблицы
COLUMNS = ["model", "best_accuracy", "best_f1", "avg_inference_ms", "size_mb"]


def _collect_dataframe() -> pd.DataFrame:
    """Собирает DataFrame из всех экспериментов с нужными колонками."""
    metrics = load_all_metrics()
    rows = []
    for m in metrics:
        rows.append(
            {
                "model": m.get("model", "?"),
                "best_accuracy": m.get("best_accuracy", 0.0),
                "best_f1": m.get("best_f1", 0.0),
                "avg_inference_ms": m.get("avg_inference_ms", 0.0),
                "size_mb": m.get("size_mb", 0.0),
            }
        )
    df = pd.DataFrame(rows, columns=COLUMNS)
    if not df.empty:
        df = df.sort_values("best_accuracy", ascending=False).reset_index(drop=True)
    return df


def generate_excel_report(output_path: str | Path) -> Path:
    """Сохраняет таблицу сравнения архитектур в Excel."""
    df = _collect_dataframe()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(output_path, index=False, sheet_name="Сравнение")
    print(f"Excel-отчёт сохранён: {output_path}")
    return output_path


def generate_pdf_report(output_path: str | Path) -> Path:
    """Сохраняет краткий PDF с заголовком и таблицей сравнения."""
    df = _collect_dataframe()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(output_path), pagesize=A4)
    elements = [Paragraph(REPORT_TITLE, styles["Title"]), Spacer(1, 0.5 * cm)]

    if df.empty:
        elements.append(Paragraph("Нет данных экспериментов.", styles["Normal"]))
    else:
        # Форматируем числа для читаемости
        table_data = [COLUMNS]
        for _, row in df.iterrows():
            table_data.append(
                [
                    str(row["model"]),
                    f"{row['best_accuracy']:.4f}",
                    f"{row['best_f1']:.4f}",
                    f"{row['avg_inference_ms']:.2f}",
                    f"{row['size_mb']:.2f}",
                ]
            )

        table = Table(table_data, hAlign="LEFT")
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4C72B0")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EEF2F8")]),
                    ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ]
            )
        )
        elements.append(table)

    doc.build(elements)
    print(f"PDF-отчёт сохранён: {output_path}")
    return output_path


if __name__ == "__main__":
    reports_dir = Path(__file__).resolve().parent
    generate_excel_report(reports_dir / "comparison.xlsx")
    generate_pdf_report(reports_dir / "comparison.pdf")
