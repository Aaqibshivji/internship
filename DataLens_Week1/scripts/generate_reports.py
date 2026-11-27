from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "data" / "sample"
OUTPUT_DIR = ROOT / "reports" / "sample_datasets"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def profile_dataset(file_path):
    df = pd.read_csv(file_path)

    lines = [
        f"# Dataset Profile: {file_path.stem}",
        "",
        "## 1. Dataset Overview",
        "",
        f"- File: `{file_path.name}`",
        f"- Rows: {df.shape[0]:,}",
        f"- Columns: {df.shape[1]:,}",
        f"- Duplicate rows: {df.duplicated().sum():,}",
        f"- Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB",
        "",
        "## 2. Column Information",
        "",
        "| Column | Data Type | Missing | Missing % | Unique |",
        "|---|---|---:|---:|---:|",
    ]

    for column in df.columns:
        missing = int(df[column].isna().sum())
        missing_pct = missing / len(df) * 100 if len(df) else 0
        unique = df[column].nunique(dropna=True)

        lines.append(
            f"| {column} | {df[column].dtype} | "
            f"{missing} | {missing_pct:.2f}% | {unique} |"
        )

    numeric = df.select_dtypes(include="number")

    lines.extend(["", "## 3. Numerical Summary", ""])

    if numeric.empty:
        lines.append("No numerical columns were found.")
    else:
        lines.append(numeric.describe().round(3).to_markdown())

    categorical = df.select_dtypes(exclude="number")

    lines.extend(["", "## 4. Categorical Summary", ""])

    if categorical.empty:
        lines.append("No categorical columns were found.")
    else:
        for column in categorical.columns:
            lines.append(f"### {column}")
            lines.append("")
            lines.append(
                categorical[column]
                .value_counts(dropna=False)
                .head(10)
                .to_markdown()
            )
            lines.append("")

    total_missing = int(df.isna().sum().sum())
    total_cells = df.shape[0] * df.shape[1]
    missing_pct = total_missing / total_cells * 100 if total_cells else 0

    lines.extend([
        "## 5. Data Quality Summary",
        "",
        f"- Total missing values: {total_missing:,}",
        f"- Overall missing percentage: {missing_pct:.2f}%",
        f"- Duplicate rows: {df.duplicated().sum():,}",
        "",
        "## 6. Notes",
        "",
        "This report provides an initial statistical profile. "
        "It does not replace domain-specific validation or a data contract.",
    ])

    output_file = OUTPUT_DIR / f"{file_path.stem}_report.md"
    output_file.write_text("\n".join(lines), encoding="utf-8")

    print(f"Report generated: {output_file.relative_to(ROOT)}")


def main():
    files = [
        SAMPLE_DIR / "train.csv",
        SAMPLE_DIR / "test.csv",
        SAMPLE_DIR / "reference.csv",
    ]

    for file_path in files:
        if not file_path.exists():
            print(f"Missing sample file: {file_path}")
            continue

        profile_dataset(file_path)


if __name__ == "__main__":
    main()
