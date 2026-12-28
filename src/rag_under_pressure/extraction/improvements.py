
import re
from collections import Counter


def normalize_line(line: str) -> str:
    """Normalize text for comparison."""
    return re.sub(r"\s+", " ", line).strip().casefold()


def remove_repeated_page_furniture(
    texts: list[str],
    threshold: float = 0.6,
    boundary_lines: int = 2,
) -> list[str]:
    """Remove recurring headers and footers from page boundaries."""
    if not texts:
        return []

    boundary_counts = Counter()

    for text in texts:
        lines = text.splitlines()
        boundary = lines[:boundary_lines] + lines[-boundary_lines:]

        boundary_counts.update({
            normalize_line(line)
            for line in boundary
            if line.strip()
        })

    required_count = max(2, int(len(texts) * threshold))

    repeated = {
        line for line, count in boundary_counts.items()
        if count >= required_count
    }

    cleaned = []

    for text in texts:
        lines = text.splitlines()

        if (
            len(lines) >= 2
            and normalize_line(lines[0]).isdigit()
            and normalize_line(lines[1]) == "biology"
        ):
            lines = lines[2:]

        elif (
            len(lines) >= 2
            and normalize_line(lines[0]) == "biology"
            and normalize_line(lines[1]).isdigit()
        ):
            lines = lines[2:]

        elif lines and normalize_line(lines[0]) == "biology":
            lines.pop(0)

        while lines and normalize_line(lines[0]) in repeated:
            lines.pop(0)

        while lines:
            line = normalize_line(lines[-1])

            if line == "reprint 2026-27" or line in repeated:
                lines.pop()
            else:
                break

        cleaned.append("\n".join(lines).strip())

    return cleaned


def extract_tables_from_page(page) -> list[list[list[str]]]:
    """Extract detected tables while preserving their row and column structure."""
    detected_tables = page.find_tables().tables
    extracted_tables = []

    for table in detected_tables:
        rows = table.extract()
        cleaned_rows = []

        for row in rows:
            cleaned_row = [
                re.sub(r"\s+", " ", cell or "").strip()
                for cell in row
            ]
            cleaned_rows.append(cleaned_row)

        if cleaned_rows:
            extracted_tables.append(cleaned_rows)

    return extracted_tables



def correct_misdecoded_arrows(text: str) -> str:
    """Correct misdecoded right-arrow symbols in scientific notation."""
    return re.sub(
        r"(?<=[A-Za-z0-9'])\s*à\s*(?=[A-Za-z0-9'])",
        "→",
        text,
    )
