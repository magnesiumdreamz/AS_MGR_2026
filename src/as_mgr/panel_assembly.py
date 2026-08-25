#!/usr/bin/env python3
"""Assemble vector panel PDFs onto one fixed-size page using a YAML layout.

This command does not analyze data. It places already completed one-page panel
PDFs into rows while preserving vector content through PDF Form XObjects.
Missing files are fatal by default, preventing a stale or absent panel from
silently entering a figure.

Required YAML fields:
output: final PDF path.
page: {width_mm, height_mm, margin_mm, gap_mm}.
rows: list of rows. Each row has height_weight and panels. Each panel has
  label, pdf, and optional width_weight.

Outputs: assembled one-page PDF, placement TSV, and JSON manifest.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import fitz
import pandas as pd
from .common import config_parser, ensure_parent, load_yaml, print_plan, require_keys, write_manifest

PT_PER_MM = 72.0 / 25.4


def run(config: dict[str, Any]) -> list[Path]:
    require_keys(config, ["output", "page", "rows"], "configuration")
    require_keys(config["page"], ["width_mm", "height_mm"], "page")
    rows = config["rows"]
    if not rows: raise ValueError("rows must not be empty")
    for row in rows:
        require_keys(row, ["height_weight", "panels"], "row")
        if not row["panels"]: raise ValueError("each row must contain at least one panel")
        for panel in row["panels"]:
            require_keys(panel, ["label", "pdf"], "panel")
            if not Path(panel["pdf"]).is_file(): raise FileNotFoundError(panel["pdf"])

    page = config["page"]
    width = float(page["width_mm"]) * PT_PER_MM; height = float(page["height_mm"]) * PT_PER_MM
    margin = float(page.get("margin_mm", 4)) * PT_PER_MM; gap = float(page.get("gap_mm", 2)) * PT_PER_MM
    label_band = float(page.get("label_band_mm", 4)) * PT_PER_MM
    usable_height = height - 2 * margin - gap * (len(rows) - 1)
    height_total = sum(float(row["height_weight"]) for row in rows)
    document = fitz.open(); output_page = document.new_page(width=width, height=height)
    placements = []; y = margin
    input_paths = []
    for row_index, row in enumerate(rows):
        row_height = usable_height * float(row["height_weight"]) / height_total
        panels = row["panels"]; usable_width = width - 2 * margin - gap * (len(panels) - 1)
        width_total = sum(float(panel.get("width_weight", 1)) for panel in panels)
        x = margin
        for panel_index, panel in enumerate(panels):
            panel_width = usable_width * float(panel.get("width_weight", 1)) / width_total
            label = str(panel["label"]); source_path = Path(panel["pdf"]); input_paths.append(source_path)
            source = fitz.open(source_path)
            if source.page_count != 1: raise ValueError(f"panel must have one page: {source_path}")
            # Helvetica Bold is a PDF base font, so panel labels do not depend
            # on a font being installed on the computer that runs this script.
            output_page.insert_text((x, y + label_band * 0.78), label,
                                    fontsize=float(page.get("label_font_size", 10)), fontname="hebo")
            target = fitz.Rect(x, y + label_band, x + panel_width, y + row_height)
            output_page.show_pdf_page(target, source, 0, keep_proportion=True, overlay=True)
            placements.append({"row": row_index + 1, "column": panel_index + 1, "label": label,
                               "source": str(source_path.resolve()), "x_pt": x, "y_pt": y,
                               "width_pt": panel_width, "height_pt": row_height})
            source.close(); x += panel_width + gap
        y += row_height + gap
    output = ensure_parent(config["output"]); placement_path = output.with_suffix(".placements.tsv"); manifest = output.with_suffix(".manifest.json")
    document.save(output, garbage=4, deflate=True); document.close()
    pd.DataFrame(placements).to_csv(placement_path, sep="\t", index=False)
    write_manifest(manifest, command_name="as-assemble-panels", config=config,
                   inputs=input_paths, outputs=[output, placement_path])
    return [output, placement_path, manifest]


def main() -> None:
    parser = config_parser(__doc__); args = parser.parse_args(); config = load_yaml(args.config)
    if args.dry_run: require_keys(config, ["output", "page", "rows"], "configuration"); print_plan("as-assemble-panels", config); return
    for path in run(config): print(path)


if __name__ == "__main__": main()
