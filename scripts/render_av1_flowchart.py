from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(r"C:\Users\寻塔17\Desktop\小样本\code")
OUTPUT = ROOT / "results" / "paper_table_images" / "av1-method-flowchart.png"
FONT = r"C:\Windows\Fonts\msyh.ttc"
BOLD_FONT = r"C:\Windows\Fonts\msyhbd.ttc"


def font(size: int, bold: bool = False):
    return ImageFont.truetype(BOLD_FONT if bold else FONT, size)


def text_center(draw, box, text, text_font, fill, spacing=12):
    left, top, right, bottom = box
    lines = text.split("\n")
    heights = []
    widths = []
    for line in lines:
        bounds = draw.textbbox((0, 0), line, font=text_font)
        widths.append(bounds[2] - bounds[0])
        heights.append(bounds[3] - bounds[1])
    total_height = sum(heights) + spacing * (len(lines) - 1)
    y = (top + bottom - total_height) / 2 - 3
    for line, line_width, line_height in zip(lines, widths, heights):
        draw.text(((left + right - line_width) / 2, y), line, font=text_font, fill=fill)
        y += line_height + spacing


def rounded_box(draw, box, fill, outline, radius=28, width=4):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def arrow(draw, start, end, color="#385878", width=8, head=24):
    draw.line((start, end), fill=color, width=width)
    x1, y1 = start
    x2, y2 = end
    if abs(x2 - x1) >= abs(y2 - y1):
        direction = 1 if x2 > x1 else -1
        points = [(x2, y2), (x2 - direction * head, y2 - head * 0.65), (x2 - direction * head, y2 + head * 0.65)]
    else:
        direction = 1 if y2 > y1 else -1
        points = [(x2, y2), (x2 - head * 0.65, y2 - direction * head), (x2 + head * 0.65, y2 - direction * head)]
    draw.polygon(points, fill=color)


def main():
    width, height = 3600, 1740
    image = Image.new("RGB", (width, height), "#F8FAFC")
    draw = ImageDraw.Draw(image)

    text_center(draw, (0, 35, width, 130), "AV1 方法流程图", font(66, True), "#17365D")
    text_center(
        draw,
        (0, 125, width, 205),
        "qV2 的 EA 公平控制主线  +  能力感知的体数据适配",
        font(34),
        "#52657A",
    )

    top, box_h, gap = 325, 560, 50
    box_w = 520
    lefts = [70 + i * (box_w + gap) for i in range(6)]
    boxes = [(x, top, x + box_w, top + box_h) for x in lefts]

    colors = [
        ("#EAF2FB", "#5A83AF"),
        ("#EEF5FF", "#507CAD"),
        ("#F2F4F7", "#76869A"),
        ("#FFF3D6", "#D59622"),
        ("#E8F4EC", "#3B8A62"),
        ("#FCEDE8", "#C86B4B"),
    ]
    for box, (fill, outline) in zip(boxes, colors):
        rounded_box(draw, box, fill, outline)

    title_f = font(39, True)
    body_f = font(29)
    small_f = font(27)

    # 1. Input
    text_center(draw, (boxes[0][0], top + 30, boxes[0][2], top + 120), "① 多中心小样本数据", title_f, "#17365D")
    text_center(
        draw,
        (boxes[0][0] + 25, top + 125, boxes[0][2] - 25, top + box_h - 30),
        "各站点保留本地数据\n仅上传模型更新\n\n目标：\n公平性优先，性能受保护",
        body_f,
        "#26384D",
        17,
    )

    # 2. Capability detection
    text_center(draw, (boxes[1][0], top + 25, boxes[1][2], top + 115), "② 能力检测与适配", title_f, "#17365D")
    text_center(
        draw,
        (boxes[1][0] + 20, top + 115, boxes[1][2] - 20, top + box_h - 25),
        "普通 2D 数据\n完全继承 qV2 控制\n\n完整 3D 病例数据\n病例级 Dice 审计\n病例数 FedAvg 基线\n客户端权重上限自适应",
        small_f,
        "#26384D",
        13,
    )

    # 3. Local training
    text_center(draw, (boxes[2][0], top + 25, boxes[2][2], top + 115), "③ 客户端本地训练", title_f, "#17365D")
    text_center(
        draw,
        (boxes[2][0] + 20, top + 115, boxes[2][2] - 20, top + box_h - 25),
        "任务损失 + 公平损失\n\n任务梯度与公平梯度\n冲突时进行投影\n\n避免公平优化\n破坏分割性能",
        body_f,
        "#26384D",
        15,
    )

    # 4. Audit
    text_center(draw, (boxes[3][0], top + 25, boxes[3][2], top + 115), "④ 服务器公平审计", title_f, "#8A5B00")
    text_center(
        draw,
        (boxes[3][0] + 20, top + 115, boxes[3][2] - 20, top + box_h - 25),
        "站点 Dice 与宏观 EA\n置信度 / 可靠性\n弱站点改善速度\n\n识别：\n哪些站点弱？\n是否改善停滞？",
        body_f,
        "#533D13",
        15,
    )

    # 5. Core controller
    text_center(draw, (boxes[4][0], top + 20, boxes[4][2], top + 110), "⑤ 核心：双重公平控制", title_f, "#0C633C")
    text_center(
        draw,
        (boxes[4][0] + 18, top + 105, boxes[4][2] - 18, top + box_h - 20),
        "弱站点 q-风险控制\n改善停滞才继续增权\n\n有符号站点差距控制\n低于均值：提升\n高于均值：适度约束\n\n信任域 + 滞回调节",
        small_f,
        "#184D35",
        12,
    )

    # 6. Aggregation and safety
    text_center(draw, (boxes[5][0], top + 20, boxes[5][2], top + 110), "⑥ 聚合与安全门控", title_f, "#8B3F29")
    text_center(
        draw,
        (boxes[5][0] + 18, top + 105, boxes[5][2] - 18, top + box_h - 20),
        "FedAvg 基线 + 公平修正\n权重裁剪与平滑混合\n\n检查：\nOverall Dice 不明显下降\nWorst-site Dice 不明显下降\nEA 综合评分改善",
        small_f,
        "#5D3225",
        13,
    )

    for index in range(5):
        arrow(draw, (boxes[index][2] + 8, top + box_h // 2), (boxes[index + 1][0] - 8, top + box_h // 2))

    # Decision outcomes
    accept_box = (2540, 1050, 3060, 1295)
    rollback_box = (3090, 1050, 3540, 1295)
    rounded_box(draw, accept_box, "#E8F4EC", "#3B8A62", radius=25)
    rounded_box(draw, rollback_box, "#FCEDE8", "#C86B4B", radius=25)
    text_center(draw, accept_box, "接受更新\n提升信任度\n进入下一轮", font(32, True), "#0C633C", 14)
    text_center(draw, rollback_box, "拒绝更新\n回滚参考模型\n收缩信任度", font(31, True), "#8B3F29", 14)

    safety_bottom_center = ((boxes[5][0] + boxes[5][2]) // 2, boxes[5][3] + 10)
    draw.line((safety_bottom_center, (safety_bottom_center[0], 990)), fill="#385878", width=8)
    draw.line(((accept_box[0] + accept_box[2]) // 2, 990, (rollback_box[0] + rollback_box[2]) // 2, 990), fill="#385878", width=8)
    arrow(draw, ((accept_box[0] + accept_box[2]) // 2, 990), ((accept_box[0] + accept_box[2]) // 2, accept_box[1] - 8))
    arrow(draw, ((rollback_box[0] + rollback_box[2]) // 2, 990), ((rollback_box[0] + rollback_box[2]) // 2, rollback_box[1] - 8))
    text_center(draw, (2480, 920, 3060, 980), "满足安全条件", font(27, True), "#3B8A62")
    text_center(draw, (3060, 920, 3580, 980), "违反安全条件", font(27, True), "#C05B3B")

    # Feedback loop
    loop_y = 1410
    arrow(draw, ((accept_box[0] + accept_box[2]) // 2, accept_box[3] + 10), ((accept_box[0] + accept_box[2]) // 2, loop_y))
    draw.line((((accept_box[0] + accept_box[2]) // 2, loop_y), (boxes[2][0] + box_w // 2, loop_y)), fill="#385878", width=8)
    arrow(draw, (boxes[2][0] + box_w // 2, loop_y), (boxes[2][0] + box_w // 2, boxes[2][3] + 10))

    draw.line((((rollback_box[0] + rollback_box[2]) // 2, rollback_box[3] + 10), ((rollback_box[0] + rollback_box[2]) // 2, loop_y)), fill="#A45A43", width=8)
    draw.line((((rollback_box[0] + rollback_box[2]) // 2, loop_y), ((accept_box[0] + accept_box[2]) // 2, loop_y)), fill="#A45A43", width=8)

    text_center(
        draw,
        (1240, loop_y + 15, 2860, loop_y + 105),
        "循环迭代，直至完成预设通信轮次 → 输出兼顾公平性与分割性能的全局模型",
        font(31, True),
        "#17365D",
    )

    # Core callout
    callout = (100, 1515, 1160, 1665)
    rounded_box(draw, callout, "#FFF7E3", "#D59622", radius=22, width=3)
    text_center(
        draw,
        callout,
        "AV1 的关键：只在弱站点确实落后且改善停滞时增强干预，\n同时用性能下限、信任域和回滚机制防止“以性能换公平”。",
        font(27, True),
        "#6E4C0D",
        10,
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    image.save(OUTPUT, format="PNG", dpi=(300, 300), optimize=True)


if __name__ == "__main__":
    main()
