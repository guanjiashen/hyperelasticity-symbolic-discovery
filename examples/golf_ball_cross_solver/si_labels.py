"""Set the vector labels of the archived SI golf figures in Computer Modern."""

import argparse
from collections import Counter
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from PIL import Image, ImageChops
import pymupdf
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, NameObject


def replace_contents(page, data):
    stream = DecodedStreamObject()
    stream.set_data(data)
    page.replace_contents(stream)


def remove_text(reader, output, expected_labels):
    writer = PdfWriter(clone_from=reader)
    page = writer.pages[0]
    stream = page.get_contents()
    raw_data = stream.get_data()
    inside_text = False
    count = 0
    for _, operator in stream.operations:
        if operator == b"BT":
            assert not inside_text
            inside_text = True
            count += 1
        elif operator == b"ET":
            assert inside_text
            inside_text = False
        elif inside_text:
            assert operator in {b"Tf", b"Td", b"TJ"}, operator
    assert not inside_text and count == expected_labels
    graphics_data, removed = re.subn(rb"(?ms)^BT\n.*?^ET\n", b"", raw_data)
    assert removed == expected_labels
    replace_contents(page, graphics_data)
    del page["/Resources"][NameObject("/Font")]
    with output.open("wb") as out:
        writer.write(out)
    return graphics_data


def get_spans(source):
    with pymupdf.open(source) as doc:
        page = doc[0]
        blocks = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]
        spans = [(span, tuple(line["dir"])) for b in blocks for line in b["lines"]
                 for span in line["spans"]]
        return page.rect.width, page.rect.height, spans


def label_node(kind, height, span, direction):
    text = span["text"]
    assert all(c.isascii() or ord(c) == 0x2212 for c in text), text
    assert span["color"] == 0 and "DejaVu" in span["font"]
    x, origin_y = span["origin"]
    y = height - origin_y
    xmin, ymin, xmax, ymax = span["bbox"]
    anchor = "base west"
    rotation = ""
    if direction == (0, -1):
        anchor = "base"
        rotation = ",rotate=90"
        y = height - (ymin + ymax) / 2
    elif direction == (1, 0):
        if (kind == "sequence" and x < 80) or (
                kind == "histories" and text.removeprefix(chr(0x2212)).isdigit()):
            anchor, x = "base east", xmax
        elif kind == "sequence" or text == "Time (ms)" or (
                kind == "histories" and origin_y > 310):
            anchor, x = "base", (xmin + xmax) / 2
    else:
        raise ValueError(f"Unexpected text direction {direction}")
    size = span["size"]
    text = text.replace(chr(0x2212), r"\textminus{}")
    font = r"\bfseries " if "Bold" in span["font"] else ""
    return (rf"\node[anchor={anchor},inner sep=0pt,outer sep=0pt{rotation}] "
            rf"at ({x:.6f},{y:.6f}) {{\fontsize{{{size:.3f}bp}}{{{1.2*size:.3f}bp}}"
            rf"\selectfont {font}{text}}};")


def build(kind, original, folder):
    filename = f"native-ab-si-{kind}.pdf"
    width, height, spans = get_spans(original)
    body = "\n".join(label_node(kind, height, span, direction) for span, direction in spans)
    tex = folder / f"{kind}-letters.tex"
    tex.write_text(r"""\documentclass[border=0pt]{standalone}
\usepackage{tikz,type1cm,textcomp}
\input{glyphtounicode}
\pdfgentounicode=1
\begin{document}
\begin{tikzpicture}[x=1bp,y=1bp]
""" + rf"\path[use as bounding box] (0,0) rectangle ({width:.4f},{height:.4f});"
        + "\n" + body + "\n" + r"""\end{tikzpicture}
\end{document}
""", encoding="ascii")
    subprocess.run(["pdflatex", "-halt-on-error", "-interaction=batchmode", tex.name],
                   cwd=folder, check=True)
    unlabeled = folder / ("no-text-" + filename)
    graphics_data = remove_text(PdfReader(original), unlabeled, len(spans))
    writer = PdfWriter(clone_from=PdfReader(unlabeled))
    overlay = PdfReader(tex.with_suffix(".pdf"))
    page = writer.pages[0]
    graphics_ops = page.get_contents().operations
    page.merge_page(overlay.pages[0])
    merged_content = page.get_contents()
    merged_ops = merged_content.operations
    assert merged_ops[1:1 + len(graphics_ops)] == graphics_ops
    merged_content.operations = merged_ops[2 + len(graphics_ops):]
    wrapped_graphics = b"q\n" + graphics_data + b"\nQ\n"
    replace_contents(page, wrapped_graphics + merged_content.get_data())
    result = folder / filename
    with result.open("wb") as file:
        writer.write(file)
    result_width, result_height, result_spans = get_spans(result)
    assert (width, height) == (result_width, result_height)

    def label_counts(file):
        extracted = subprocess.check_output(["pdftotext", "-enc", "UTF-8", str(file), "-"])
        normalized = extracted.decode("utf8").replace(chr(0x2212), "-")
        return Counter(re.sub(r"-\s+(?=\d)", "-", normalized).split())

    labels_before = label_counts(original)
    labels_after = label_counts(result)
    assert labels_before == labels_after, (labels_before - labels_after, labels_after - labels_before)
    assert all(s["font"].startswith(("CMR", "CMBX", "SFRM", "CMSY")) for s, _ in result_spans)
    # Scope pixel verification to the unchanged PDF graphics. A clean PDF with
    # its CM labels taken out must render identically to the original graphics.
    merged_clean = folder / f"{kind}-merged-no-text.pdf"
    no_insertions = PdfWriter(clone_from=PdfReader(result))
    data = no_insertions.pages[0].get_contents().get_data()
    assert data.startswith(wrapped_graphics)
    replace_contents(no_insertions.pages[0], data[:len(wrapped_graphics)])
    with merged_clean.open("wb") as out:
        no_insertions.write(out)
    for file, name in ((unlabeled, "unlabeled"), (merged_clean, "merged-clean"),
                       (original, "before"), (result, "after")):
        subprocess.run(["pdftoppm", "-r", "140", "-png", "-singlefile", str(file),
                        str(folder / f"{kind}-{name}")], check=True)
    with Image.open(folder / f"{kind}-unlabeled.png") as ideal, Image.open(
            folder / f"{kind}-merged-clean.png") as actual:
        assert not ImageChops.difference(ideal, actual).getbbox()
    print(f"{filename}: {len(spans)} labels, {len(graphics_ops)} original graphics operators verified")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", type=Path, help="Folder containing both redrawn SI panels")
    args = parser.parse_args()
    files = {"sequence": "sequence_native_ab.pdf", "histories": "native_impact_histories_si.pdf"}
    with tempfile.TemporaryDirectory() as scratch:
        converted = [build(kind, args.figures / name, Path(scratch)) for kind, name in files.items()]
        for result in converted:
            shutil.copyfile(result, args.figures / result.name)
