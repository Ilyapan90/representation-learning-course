"""write_latex_table: write one LaTeX tabular with booktabs rules to a .tex file."""

# =============================================================================
# SECTION 1: Imports
# What: os.
# Why:  the output folder is created if it does not exist.
# =============================================================================
import os


# =============================================================================
# SECTION 2: Header rows, body rows, rules
# What: writes \begin{tabular}{column_format} \toprule <header rows> \midrule
#       <body rows> \bottomrule \end{tabular} to path. header is a list of
#       header rows; rows is a list of body rows. A row is a list of cells,
#       or a plain string written as it is (for example "\midrule" between
#       blocks). Cells are turned into text one way everywhere:
#       None -> "--" (a missing result), float -> two decimals with a
#       typeset minus sign ("$-$") for negative values, anything else ->
#       str() as given (text is passed already formatted).
# Why:  every table of the report is built the same way, and a missing
#       result never stops the table scripts: it shows as a dash. The table
#       environment and caption stay in the report, where they belong.
# =============================================================================
def write_latex_table(path, header, rows, column_format) -> None:
    # --- Step 1: the lines of the tabular --------------------------------------
    lines = [f"\\begin{{tabular}}{{{column_format}}}", "\\toprule"]
    for part, part_rows in (("header", header), ("body", rows)):
        for row in part_rows:
            if isinstance(row, str):
                lines.append(row)
                continue
            cells = []
            for cell in row:
                if cell is None:
                    cells.append("--")
                elif isinstance(cell, float):
                    cells.append(f"{cell:.2f}".replace("-", "$-$"))
                else:
                    cells.append(str(cell))
            lines.append(" & ".join(cells) + " \\\\")
        if part == "header":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]

    # --- Step 2: write the file ---------------------------------------------------
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
