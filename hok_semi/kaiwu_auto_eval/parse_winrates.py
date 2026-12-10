"""按训练步数排序，统计对应各vs模型的胜率，滤除重复内容。

用法:
    python parse_winrates.py <csv文件路径> <模型版本>

示例:
    python parse_winrates.py logs/winrates_20260511-214741.csv v1_2_1
    python parse_winrates.py "logs/winrates_20260510-*.csv" v1_2_1
"""

import csv
import glob
import os
import sys


def read_csv_files(path_pattern: str):
    """读取 CSV 文件，根据各文件自己的 header 定位 vs 模型列。"""
    files = glob.glob(path_pattern)
    if not files:
        print(f"错误: 未找到匹配的文件: {path_pattern}")
        sys.exit(1)

    # 先扫描所有文件的 header，收集全部 vs 模型名
    all_vs_models = []
    for fp in sorted(files):
        with open(fp, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header is None:
                continue
            for i in range(5, len(header), 2):
                name = header[i].strip()
                if name:
                    all_vs_models.append(name)

    # 去重并保持首次出现顺序
    seen = set()
    vs_models = []
    for m in all_vs_models:
        if m not in seen:
            seen.add(m)
            vs_models.append(m)

    if not vs_models:
        print("错误: header 中未找到任何 vs 模型列")
        sys.exit(1)

    print(f"检测到 vs 模型: {', '.join(vs_models)}")

    rows = []
    for fp in sorted(files):
        with open(fp, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header is None:
                continue
            # 基于当前文件的 header 建立列名到索引的映射
            col_name_to_idx = {}
            for i, name in enumerate(header):
                name = name.strip()
                if name:
                    col_name_to_idx[name] = i

            for row in reader:
                if not row or all(c.strip() == "" for c in row):
                    continue
                if row[0].strip() == header[0].strip():
                    continue

                def get_val(col_name):
                    idx = col_name_to_idx.get(col_name, -1)
                    if idx == -1 or idx >= len(row):
                        return ""
                    return row[idx].strip()

                winrates = {}
                for m in vs_models:
                    wr_pct = get_val(f"{m}_胜率")
                    wr_count = get_val(m)  # a/b 计数列, 如 "=48/64"
                    if wr_pct:
                        winrates[m] = wr_pct
                    if wr_count:
                        winrates[f"{m}_count"] = wr_count

                rows.append({
                    "模型版本": get_val(header[0]),
                    "训练步数": int(get_val(header[1]) or 0),
                    "总训练时长": get_val(header[3]),
                    "胜率": winrates,
                })
    return rows, vs_models


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)

    path_pattern = sys.argv[1]
    model_ver = sys.argv[2]

    rows, vs_models = read_csv_files(path_pattern)

    # 筛选指定模型版本
    filtered = [r for r in rows if r["模型版本"] == model_ver]
    print(f"共读取 {len(rows)} 条记录，筛选出 {model_ver} 版本 {len(filtered)} 条")

    # 按训练步数去重（保留最新出现的）
    seen_steps = set()
    unique = []
    for r in reversed(filtered):
        step = r["训练步数"]
        if step not in seen_steps:
            seen_steps.add(step)
            unique.append(r)

    dup_count = len(filtered) - len(unique)
    if dup_count > 0:
        print(f"去除 {dup_count} 条重复记录（按训练步数去重）")

    # 按训练步数排序
    unique.sort(key=lambda r: r["训练步数"])

    # 输出到 logs/summary/ 目录
    matched = glob.glob(path_pattern)
    out_dir = os.path.join(os.path.dirname(matched[0]), "summary")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{model_ver.replace('.', '_')}_summary.csv")

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        # 输出表头: 训练步数, 总训练时长, opp1, opp1_胜率, opp2, opp2_胜率, ...
        header_row = ["训练步数", "总训练时长"]
        for m in vs_models:
            header_row.append(m)              # a/b 计数列
            header_row.append(f"{m}_胜率")    # 百分比列
        writer.writerow(header_row)
        for r in unique:
            row = [r["训练步数"], r["总训练时长"]]
            for m in vs_models:
                row.append(r["胜率"].get(f"{m}_count", ""))
                row.append(r["胜率"].get(m, ""))
            writer.writerow(row)

    print(f"已写入 {len(unique)} 条到: {out_path}")


if __name__ == "__main__":
    main()
