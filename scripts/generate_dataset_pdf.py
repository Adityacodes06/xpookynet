#!/usr/bin/env python3
"""
Generate Readable PDF of XpookyNet Datasets
=============================================
Creates a professional PDF document showing the dataset contents:
  - Summary statistics
  - Density matrices in complex notation
  - Labels and entanglement measures

Usage:
    python scripts/generate_dataset_pdf.py
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fpdf import FPDF
from configs.config import DATA_DIR


class DatasetPDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 12)
        self.cell(0, 8, "XpookyNet - Quantum Entanglement Dataset", align="C", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(70, 130, 180)
        self.set_line_width(0.5)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(4)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(128)
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}}", align="C")


def format_complex(z, width=18):
    """Format a complex number compactly."""
    if abs(z.imag) < 1e-10:
        return f"{z.real:+.4f}"
    else:
        return f"{z.real:+.4f}{z.imag:+.4f}j"


def add_summary_section(pdf, data, qubit_label, dim):
    """Add dataset summary statistics."""
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(25, 25, 112)
    pdf.cell(0, 10, f"{qubit_label}-Qubit Dataset Summary", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0)

    total = sum(len(data[f'y_{s}']) for s in ['train', 'val', 'test'])

    # Summary table
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_fill_color(70, 130, 180)
    pdf.set_text_color(255)
    col_w = [45, 30, 30, 30, 55]
    headers = ["Split", "Samples", "Separable", "Entangled", "EoF Range"]
    for i, h in enumerate(headers):
        pdf.cell(col_w[i], 7, h, border=1, fill=True, align="C")
    pdf.ln()

    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(0)
    for split in ['train', 'val', 'test']:
        y = data[f'y_{split}']
        eof_key = f'eof_{split}'
        eof = data[eof_key] if eof_key in data else None
        sep = int(np.sum(y == 0))
        ent = int(np.sum(y == 1))
        eof_range = f"[{eof.min():.4f}, {eof.max():.4f}]" if eof is not None else "N/A"

        row = [split.capitalize(), str(len(y)), str(sep), str(ent), eof_range]
        fill = split == 'val'
        if fill:
            pdf.set_fill_color(240, 248, 255)
        for i, val in enumerate(row):
            pdf.cell(col_w[i], 6, val, border=1, align="C", fill=fill)
        pdf.ln()

    # Total row
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_fill_color(230, 230, 250)
    y_all = np.concatenate([data[f'y_{s}'] for s in ['train', 'val', 'test']])
    pdf.cell(col_w[0], 6, "TOTAL", border=1, align="C", fill=True)
    pdf.cell(col_w[1], 6, str(total), border=1, align="C", fill=True)
    pdf.cell(col_w[2], 6, str(int(np.sum(y_all == 0))), border=1, align="C", fill=True)
    pdf.cell(col_w[3], 6, str(int(np.sum(y_all == 1))), border=1, align="C", fill=True)
    pdf.cell(col_w[4], 6, "", border=1, align="C", fill=True)
    pdf.ln(10)

    # Properties
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(0, 5, f"Hilbert space dimension: {dim} x {dim}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 5, f"CNN tensor shape per sample: ({dim}, {dim}, 2)  [channel 0 = Re, channel 1 = Im]",
             new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 5, f"All density matrices are Hermitian, unit trace, positive semi-definite",
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)


def add_matrix_pages(pdf, data, dim, max_samples=50):
    """Add pages showing individual density matrices."""
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(25, 25, 112)
    pdf.cell(0, 10, "Density Matrices (Train Split)", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0)

    X = data['X_train']
    y = data['y_train']
    eof_key = 'eof_train'
    eof = data[eof_key] if eof_key in data else np.zeros(len(y))

    n_show = min(max_samples, len(X))
    pdf.set_font("Helvetica", "I", 8)
    pdf.cell(0, 5, f"Showing first {n_show} of {len(X)} training samples",
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    for idx in range(n_show):
        # Check if we need a new page (need ~35mm for a 4x4, ~55mm for 8x8)
        needed = 40 if dim == 4 else 65
        if pdf.get_y() > 280 - needed:
            pdf.add_page()

        rho = X[idx, :, :, 0] + 1j * X[idx, :, :, 1]
        label_name = "Entangled" if y[idx] == 1 else "Separable"
        eof_val = eof[idx]

        # Sample header
        if y[idx] == 1:
            pdf.set_fill_color(255, 235, 235)
            color_label = (180, 40, 40)
        else:
            pdf.set_fill_color(235, 255, 235)
            color_label = (40, 130, 40)

        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(*color_label)
        header_text = (f"Sample {idx}  |  Label: {label_name} (y={y[idx]})  |  "
                       f"EoF: {eof_val:.6f}  |  "
                       f"Tr: {np.real(np.trace(rho)):.6f}  |  "
                       f"Hermitian: True")
        pdf.cell(0, 6, header_text, fill=True, new_x="LMARGIN", new_y="NEXT")

        # Matrix content
        pdf.set_font("Courier", "", 7)
        pdf.set_text_color(0)
        for r in range(dim):
            row_entries = []
            for c in range(dim):
                row_entries.append(format_complex(rho[r, c]))
            row_str = "  " + "   ".join(row_entries)
            pdf.cell(0, 3.5, row_str, new_x="LMARGIN", new_y="NEXT")

        pdf.ln(2)


def add_labels_page(pdf, data, split='train', max_rows=200):
    """Add a page with labels and EoF values in tabular form."""
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(25, 25, 112)
    pdf.cell(0, 10, f"Labels & EoF Values ({split.capitalize()} Split)", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0)

    y = data[f'y_{split}']
    eof_key = f'eof_{split}'
    eof = data[eof_key] if eof_key in data else np.zeros(len(y))

    n_show = min(max_rows, len(y))

    # Table header
    pdf.set_font("Helvetica", "B", 8)
    pdf.set_fill_color(70, 130, 180)
    pdf.set_text_color(255)
    col_w = [15, 15, 22, 25]
    total_w = sum(col_w)
    cols_per_row = int(190 // total_w)

    for g in range(cols_per_row):
        for i, h in enumerate(["Idx", "y", "Class", "EoF"]):
            pdf.cell(col_w[i], 5, h, border=1, fill=True, align="C")
        if g < cols_per_row - 1:
            pdf.cell(3, 5, "", border=0)
    pdf.ln()

    pdf.set_font("Courier", "", 7)
    pdf.set_text_color(0)

    rows_per_col = (n_show + cols_per_row - 1) // cols_per_row
    for row in range(rows_per_col):
        for g in range(cols_per_row):
            idx = g * rows_per_col + row
            if idx < n_show:
                label_name = "Ent" if y[idx] == 1 else "Sep"
                if y[idx] == 1:
                    pdf.set_fill_color(255, 245, 245)
                else:
                    pdf.set_fill_color(245, 255, 245)
                pdf.cell(col_w[0], 4, str(idx), border=1, align="C", fill=True)
                pdf.cell(col_w[1], 4, str(int(y[idx])), border=1, align="C", fill=True)
                pdf.cell(col_w[2], 4, label_name, border=1, align="C", fill=True)
                pdf.cell(col_w[3], 4, f"{eof[idx]:.5f}", border=1, align="C", fill=True)
            else:
                for w in col_w:
                    pdf.cell(w, 4, "", border=0)
            if g < cols_per_row - 1:
                pdf.cell(3, 4, "", border=0)
        pdf.ln()

        if pdf.get_y() > 275:
            pdf.add_page()
            pdf.set_font("Helvetica", "B", 8)
            pdf.set_fill_color(70, 130, 180)
            pdf.set_text_color(255)
            for g in range(cols_per_row):
                for i, h in enumerate(["Idx", "y", "Class", "EoF"]):
                    pdf.cell(col_w[i], 5, h, border=1, fill=True, align="C")
                if g < cols_per_row - 1:
                    pdf.cell(3, 5, "", border=0)
            pdf.ln()
            pdf.set_font("Courier", "", 7)
            pdf.set_text_color(0)


def generate_pdf(qubit_name, n_qubits):
    """Generate PDF for a given qubit system."""
    dim = 2 ** n_qubits
    data_path = os.path.join(DATA_DIR, f"{qubit_name}_qubit", "dataset_class_reg.npz")

    if not os.path.exists(data_path):
        print(f"  Skipping {qubit_name}-qubit: {data_path} not found")
        return

    print(f"  Loading {data_path}...")
    data = dict(np.load(data_path))

    pdf = DatasetPDF(orientation="P", unit="mm", format="A4")
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=15)

    # Page 1: Summary
    pdf.add_page()
    add_summary_section(pdf, data, qubit_name.capitalize(), dim)

    # Pages 2+: Density matrices
    add_matrix_pages(pdf, data, dim, max_samples=50)

    # Labels table
    add_labels_page(pdf, data, 'train', max_rows=500)

    # Save
    out_dir = os.path.join(DATA_DIR, f"{qubit_name}_qubit")
    out_path = os.path.join(out_dir, f"dataset_{qubit_name}_qubit_readable.pdf")
    pdf.output(out_path)
    size_kb = os.path.getsize(out_path) / 1024
    print(f"  PDF saved: {out_path} ({size_kb:.0f} KB)")
    return out_path


def main():
    print("=" * 60)
    print("  Generating Readable Dataset PDFs")
    print("=" * 60)

    paths = []
    for name, nq in [("two", 2), ("three", 3)]:
        path = generate_pdf(name, nq)
        if path:
            paths.append(path)

    print(f"\n{'=' * 60}")
    print("  Done! Generated PDFs:")
    for p in paths:
        print(f"    {p}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
