import csv
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path


FILE_PATHS = [
    (
        Path(r"D:\Desktop\Data\hopkinson\SDS2204X Plus_CSV_C2_1.csv"),  # 待处理文件1
        Path(r"D:\Desktop\Data\hopkinson\SDS2204X Plus_CSV_C2_1_uniform.csv"),  # 输出文件1
    ),
    (
        Path(r"D:\Desktop\Data\hopkinson\SDS2204X Plus_CSV_C3_2.csv"),  # 待处理文件2
        Path(r"D:\Desktop\Data\hopkinson\SDS2204X Plus_CSV_C3_2_uniform.csv"),  # 输出文件2
    ),
]

# 单位为秒；None 表示按首尾时间估算，确认真实间隔后可改为 Decimal("1e-8")。
SAMPLING_INTERVAL = None


def rebuild_time_axis(source, destination, interval=None):
    rows = []
    times = []
    with source.open("r", encoding="utf-8-sig", newline="") as stream:
        for line_number, row in enumerate(csv.reader(stream), 1):
            if not row:
                continue
            if len(row) < 2:
                raise ValueError(f"{source.name} 第 {line_number} 行缺少幅值")
            try:
                timestamp = Decimal(row[0].strip())
                amplitude = Decimal(row[1].strip())
            except InvalidOperation:
                raise ValueError(f"{source.name} 第 {line_number} 行不是有效数值") from None
            if not timestamp.is_finite() or not amplitude.is_finite():
                raise ValueError(f"{source.name} 第 {line_number} 行包含非有限数值")
            rows.append(row)
            times.append(timestamp)

    if len(rows) < 2:
        raise ValueError(f"{source.name} 至少需要两个数据点")
    if any(right < left for left, right in zip(times, times[1:])):
        raise ValueError(f"{source.name} 时间列不是单调非递减，不能按当前行序重建")

    with localcontext() as context:
        context.prec = 40
        dt = interval if interval is not None else (times[-1] - times[0]) / (len(rows) - 1)
        if not dt.is_finite() or dt <= 0:
            raise ValueError("采样间隔必须是大于零的有限数值，单位为秒")
        # 每行视为一个等间隔采样点，只重建时间，不修改或插值幅值。
        with destination.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            for index, row in enumerate(rows):
                writer.writerow([format(times[0] + index * dt, ".17E"), *row[1:]])

    mode = "用户指定" if interval is not None else "首尾时间估算，未经采集参数确认"
    print(f"{source.name}: 保留 {len(rows)} 行，采样间隔 {dt} s（{mode}）")
    print(f"输出: {destination}")
    return destination


def main():
    print("请使用原始完整数据，不要使用已去重文件。原文件不变，已有输出不会覆盖。")
    try:
        for source, destination in FILE_PATHS:
            rebuild_time_axis(source, destination, SAMPLING_INTERVAL)
    except (OSError, ValueError, csv.Error, InvalidOperation) as exc:
        raise SystemExit(f"处理失败: {exc}") from None


if __name__ == "__main__":
    main()
