from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import csv


ROOT = Path(r"C:\Users\寻塔17\Desktop\小样本\code")
OUTPUT_DIR = ROOT / "results" / "paper_table_images"
REGULAR_FONT = r"C:\Windows\Fonts\msyh.ttc"
BOLD_FONT = r"C:\Windows\Fonts\msyhbd.ttc"


METHOD_LABELS = {
    "fedavg": "FedAvg",
    "flexfair": "FlexFair",
    "afl": "AFL",
    "qffl": "q-FFL",
    "fedmgda": "FedMGDA+",
    "fcfl": "FCFL",
    "fedheal": "FedHEAL",
    "fedce": "FedCE",
    "fedlwr": "Fed-LWR",
    "qv1": "qV1",
    "av1": "AV1 (ours)",
}


def load_rows(csv_path: Path, excluded: set[str]) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["method"] not in excluded]
    return rows


def metric_text(row: dict[str, str], mean_key: str, sd_key: str) -> str:
    return f"{float(row[mean_key]):.6f} ± {float(row[sd_key]):.6f}"


def centered(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], text: str, font: ImageFont.FreeTypeFont, fill: str) -> None:
    left, top, right, bottom = box
    bounds = draw.textbbox((0, 0), text, font=font)
    width = bounds[2] - bounds[0]
    height = bounds[3] - bounds[1]
    draw.text(((left + right - width) / 2, (top + bottom - height) / 2 - 3), text, font=font, fill=fill)


def render_table(title: str, rows: list[dict[str, str]], output_path: Path) -> None:
    width = 2600
    margin_x = 90
    title_height = 150
    header_height = 110
    row_height = 96
    note_height = 120
    height = title_height + header_height + row_height * len(rows) + note_height + 50

    image = Image.new("RGB", (width, height), "#FFFFFF")
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.truetype(BOLD_FONT, 58)
    header_font = ImageFont.truetype(BOLD_FONT, 36)
    body_font = ImageFont.truetype(REGULAR_FONT, 33)
    body_bold_font = ImageFont.truetype(BOLD_FONT, 33)
    note_font = ImageFont.truetype(REGULAR_FONT, 27)

    centered(draw, (0, 18, width, title_height - 10), title, title_font, "#172B4D")

    table_left = margin_x
    table_right = width - margin_x
    col_widths = [410, 690, 760, 560]
    x_points = [table_left]
    for col_width in col_widths:
        x_points.append(x_points[-1] + col_width)
    x_points[-1] = table_right

    y = title_height
    draw.rounded_rectangle((table_left, y, table_right, y + header_height), radius=16, fill="#17365D")
    headers = ["Method", "Overall Dice ↑", "Worst-site Dice ↑", "EA ↓"]
    for index, header in enumerate(headers):
        centered(draw, (x_points[index], y, x_points[index + 1], y + header_height), header, header_font, "#FFFFFF")

    metric_specs = [
        ("overall_dice_mean", "overall_dice_population_sd", max),
        ("worst_site_dice_mean", "worst_site_dice_population_sd", max),
        ("paper_ea_mean", "paper_ea_population_sd", min),
    ]
    best_values = []
    for mean_key, _, reducer in metric_specs:
        best_values.append(reducer(float(row[mean_key]) for row in rows))

    y += header_height
    for row_index, row in enumerate(rows):
        row_top = y + row_index * row_height
        row_bottom = row_top + row_height
        if row["method"] == "av1":
            fill = "#E8F4EC"
        else:
            fill = "#F5F7FA" if row_index % 2 == 0 else "#FFFFFF"
        draw.rectangle((table_left, row_top, table_right, row_bottom), fill=fill)
        draw.line((table_left, row_bottom, table_right, row_bottom), fill="#C9D3DF", width=2)

        method_font = body_bold_font if row["method"] == "av1" else body_font
        centered(
            draw,
            (x_points[0], row_top, x_points[1], row_bottom),
            METHOD_LABELS[row["method"]],
            method_font,
            "#17365D" if row["method"] == "av1" else "#202938",
        )

        for metric_index, (mean_key, sd_key, _) in enumerate(metric_specs):
            is_best = abs(float(row[mean_key]) - best_values[metric_index]) < 1e-15
            font = body_bold_font if is_best else body_font
            color = "#0B5D34" if is_best else "#202938"
            centered(
                draw,
                (x_points[metric_index + 1], row_top, x_points[metric_index + 2], row_bottom),
                metric_text(row, mean_key, sd_key),
                font,
                color,
            )

    note_top = y + len(rows) * row_height + 24
    note = "Values are mean ± population SD (5 seeds × Top-20 checkpoints). Higher Dice is better; lower EA is better."
    centered(draw, (table_left, note_top, table_right, note_top + 70), note, note_font, "#5D6B7A")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, format="PNG", dpi=(300, 300), optimize=True)


def main() -> None:
    fundus_rows = load_rows(
        ROOT / "results" / "fundus_flexfair_paper_v1_summary" / "paper_top20_summary.csv",
        {"afl", "ev1", "qv1", "qv2"},
    )
    fundus_rows.extend(
        load_rows(
            ROOT / "results" / "fundus_flexfair_paper_v1_summary" / "av1_paper_top20_summary.csv",
            set(),
        )
    )
    render_table(
        "Fundus Vessel Segmentation Results",
        fundus_rows,
        OUTPUT_DIR / "fundus-results-table.png",
    )

    polyp_rows = load_rows(
        ROOT / "results" / "polyp5_flexfair_paper_v1_summary" / "paper_top20_summary.csv",
        {"ev1", "qv2"},
    )
    render_table(
        "Polyp Segmentation Results (5% Stratified Training Set)",
        polyp_rows,
        OUTPUT_DIR / "polyp-5pct-results-table.png",
    )


if __name__ == "__main__":
    main()
