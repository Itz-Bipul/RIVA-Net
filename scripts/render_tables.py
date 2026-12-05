"""Export editable table content to CSV and HTML without recalculating results."""

from pathlib import Path
import argparse
import json
import csv
import html

REPO = Path(__file__).resolve().parents[1]


def render(rows, title, stem, output):
    if not rows:
        return
    columns = list(rows[0])
    base = output / stem
    with base.with_suffix(".csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    body = (
        "<h1>"
        + html.escape(title)
        + "</h1><table><tr>"
        + "".join("<th>" + html.escape(c) + "</th>" for c in columns)
        + "</tr>"
    )
    for row in rows:
        body += (
            "<tr>"
            + "".join("<td>" + html.escape(str(row[c])) + "</td>" for c in columns)
            + "</tr>"
        )
    base.with_suffix(".html").write_text(
        '<!doctype html><meta charset="utf-8"><style>body{font:15px/1.5 Arial;margin:35px}table{border-collapse:collapse}td,th{padding:8px;border-bottom:1px solid #aaa;vertical-align:top}</style>'
        + body
        + "</table>",
        encoding="utf-8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=REPO / "outputs/editable_tables")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    data = json.loads(
        (REPO / "data/table_content/Final_Table_Content.json").read_text()
    )
    for label, item in data.items():
        if "rows" in item:
            render(item["rows"], item["title"], "Table_" + label, a.output)
    protocol = json.loads(
        (REPO / "data/table_content/Protocol_Table_Content.json").read_text()
    )
    for panel in protocol["panels"]:
        render(panel["rows"], panel["title"], "Table_S11_" + panel["label"], a.output)
    print("Editable table exports:", a.output)
