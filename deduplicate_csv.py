import argparse
import csv
from decimal import Decimal, InvalidOperation
from pathlib import Path


DEFAULT_FILES = [
    Path(r"D:\Desktop\Data\hopkinson\SDS2204X Plus_CSV_C2_1.csv"),
    Path(r"D:\Desktop\Data\hopkinson\SDS2204X Plus_CSV_C3_2.csv"),
]


def remove_duplicate_times(source):
    destination = source.with_name(source.stem + "_deduplicated" + source.suffix)
    seen = set()
    total = 0
    removed = 0
    # 独占创建输出，避免覆盖原文件或已有处理结果。
    with source.open("r", encoding="utf-8-sig", newline="") as src:
        with destination.open("x", encoding="utf-8", newline="") as dst:
            writer = csv.writer(dst)
            for line_number, row in enumerate(csv.reader(src), 1):
                if not row:
                    continue
                try:
                    timestamp = Decimal(row[0].strip())
                except InvalidOperation:
                    raise ValueError(f"{source.name} 第 {line_number} 行时间值无效") from None
                if len(row) < 2 or not timestamp.is_finite():
                    raise ValueError(f"{source.name} 第 {line_number} 行不是有效的时间、幅值数据")
                total += 1
                if timestamp in seen:
                    removed += 1
                    continue
                seen.add(timestamp)
                writer.writerow(row)
    print(f"{source.name}: 原始 {total} 行，删除 {removed} 行，保留 {total - removed} 行")
    print(f"输出: {destination}")


def main():
    parser = argparse.ArgumentParser(description="按 CSV 第一列时间去重，保留首次出现的整行，输出到同目录的新文件。")
    parser.add_argument("files", nargs="*", type=Path, help="输入 CSV 路径；省略时处理指定的两份示波器文件")
    args = parser.parse_args()
    for source in args.files or DEFAULT_FILES:
        try:
            remove_duplicate_times(source)
        except (OSError, ValueError, csv.Error) as exc:
            parser.exit(1, f"处理失败: {exc}\n")


if __name__ == "__main__":
    main()
