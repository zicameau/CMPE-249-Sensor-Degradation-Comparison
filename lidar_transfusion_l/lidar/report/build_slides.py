#!/usr/bin/env python
"""Insert the LiDAR-only slides into the team deck, in the deck's own style (python-pptx).

    python lidar/report/build_slides.py --deck "lidar/249 AI PROJECT SLIDES.pptx" --sweep-dir C:/Users/Acer/results/lidar_sweep

* Slides are inserted after the "Lidar" section header (slide 7); existing slides are not modified.
* Re-running replaces the previously inserted LiDAR slides (they are recognised by their title "LiDAR-only"),
  so you can re-run it when the full-val sweep finishes: the numbers are read from the sweep directory.
* Style copied from the BEVFusion slides: title/subtitle/underline cloned from one of them, Space Grotesk / IBM Plex Sans,
  LiDAR blue 5AA9F0, camera orange F2A65A, bar track 1B242D.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
from collections import defaultdict
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

TEXT, DIM, BLUE, ORANGE, TRACK, BORDER = "E9EEF2", "A3B0BC", "5AA9F0", "F2A65A", "1B242D", "424649"
HEAD_FONT, BODY_FONT = "Space Grotesk", "IBM Plex Sans"
HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
IN = HERE / "inputs"
MARK = "LiDAR-only"


# ----------------------------------------------------------------------------- data
def sweep_results(sweep_dir: Path):
    """-> {(corruption, severity): [mAP per seed]} and clean mAP, from metrics_summary.json files"""
    out = defaultdict(list)
    clean = None
    for d in sorted(sweep_dir.iterdir()):
        f = d / "metrics_summary.json"
        if not f.exists():
            continue
        m = json.load(open(f))["mean_ap"]
        if d.name == "clean":
            clean = m
        else:
            name, sev, _ = d.name.rsplit("_", 2)
            out[(name, int(sev[1:]))].append(m)
    return out, clean


def mini():
    import csv
    d = defaultdict(list)
    for r in csv.DictReader(open(RES / "mini_results.csv")):
        if r["metric"] == "map" and r["value"] != "":
            d[(r["corruption"], int(r["severity"]))].append(float(r["value"]))
    return {k: sum(v) / len(v) for k, v in d.items()}


def fusion():
    import csv
    return {(r["group"], r["condition"]): float(r["mAP"]) for r in csv.DictReader(open(IN / "fusion_summary.csv"))}


def camera():
    import csv
    return {(r["corruption"], int(r["severity"])): float(r["map2d_50"])
            for r in csv.DictReader(open(IN / "camera_accuracy_latency_summary.csv"))}


# ----------------------------------------------------------------------------- shape helpers
def rgb(h):
    return RGBColor.from_string(h)


def font(run, size, color=TEXT, bold=False, face=BODY_FONT):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = rgb(color)
    run.font.name = face
    rPr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        e = rPr.find(qn(tag))
        if e is None:
            e = etree.SubElement(rPr, qn(tag))
        e.set("typeface", face)


def text(slide, x, y, w, h, paras, size=12, color=TEXT, bold=False, face=BODY_FONT, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, line_spacing=1.15, bullet=False):
    """paras: str | list[str | (str, dict)]; dict may override size/color/bold/face"""
    tb = slide.shapes.add_textbox(Emu(x), Emu(y), Emu(w), Emu(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    if isinstance(paras, str):
        paras = [paras]
    for i, p in enumerate(paras):
        t, o = (p, {}) if isinstance(p, str) else p
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = o.get("align", align)
        para.line_spacing = line_spacing
        if o.get("space_before"):
            para.space_before = Pt(o["space_before"])
        if bullet and not o.get("nobullet"):
            pPr = para._p.get_or_add_pPr()
            pPr.set("marL", "171450")
            pPr.set("indent", "-171450")
            bc = etree.SubElement(pPr, qn("a:buClr"))
            etree.SubElement(bc, qn("a:srgbClr"), val=BLUE)
            bf = etree.SubElement(pPr, qn("a:buFont"), typeface="Arial")
            etree.SubElement(pPr, qn("a:buChar"), char="\u2022")
        r = para.add_run()
        r.text = t
        font(r, o.get("size", size), o.get("color", color), o.get("bold", bold), o.get("face", face))
    return tb


def rect(slide, x, y, w, h, color, rounded=True):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE, Emu(x), Emu(y), Emu(w), Emu(h))
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(color)
    s.line.fill.background()
    s.shadow.inherit = False
    if rounded:
        s.adjustments[0] = 0.11
    return s


def _border(parent, tag, color):
    ln = etree.SubElement(parent, qn(tag), w="12700", cap="flat", cmpd="sng")
    sf = etree.SubElement(ln, qn("a:solidFill"))
    etree.SubElement(sf, qn("a:srgbClr"), val=color)
    etree.SubElement(ln, qn("a:prstDash"), val="solid")


def table(slide, x, y, col_w, rows, row_h=283175, header=True, size=11, aligns=None, styles=None):
    """rows: list of list[str]; styles: {(r, c): dict(color=, bold=)}; first row is the header"""
    styles = styles or {}
    n_r, n_c = len(rows), len(col_w)
    gf = slide.shapes.add_table(n_r, n_c, Emu(x), Emu(y), Emu(sum(col_w)), Emu(row_h * n_r))
    tbl = gf.table
    tblPr = tbl._tbl.tblPr
    for a in ("firstRow", "bandRow"):
        if a in tblPr.attrib:
            del tblPr.attrib[a]
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is not None:
        sid.text = "{AB76AED8-C4F3-40E2-B9AA-016E8E89C4D7}"
    for c, w in enumerate(col_w):
        tbl.columns[c].width = Emu(w)
    for r in range(n_r):
        tbl.rows[r].height = Emu(row_h)
        for c in range(n_c):
            cell = tbl.cell(r, c)
            is_head = header and r == 0
            st = styles.get((r, c), {})
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = (aligns[c] if aligns else PP_ALIGN.LEFT)
            p.line_spacing = 1.1
            run = p.add_run()
            run.text = rows[r][c]
            font(run, size, st.get("color", TEXT), st.get("bold", is_head), HEAD_FONT if is_head else BODY_FONT)
            cell.margin_left = cell.margin_right = Emu(53350)
            cell.margin_top = cell.margin_bottom = Emu(40000)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tcPr = cell._tc.get_or_add_tcPr()
            for ch in list(tcPr):
                tcPr.remove(ch)
            for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
                _border(tcPr, tag, BORDER)
            if is_head:
                sf = etree.SubElement(tcPr, qn("a:solidFill"))
                etree.SubElement(sf, qn("a:srgbClr"), val=TRACK)
            else:
                etree.SubElement(tcPr, qn("a:noFill"))
    return gf


# ----------------------------------------------------------------------------- slide scaffolding
def new_slide(prs, template, title, subtitle):
    s = prs.slides.add_slide(template.slide_layout)
    for ph in list(s.placeholders):
        ph._element.getparent().remove(ph._element)
    for sh in template.shapes:
        if sh.shape_type in (14, 9):          # title + subtitle placeholders, accent underline
            s.shapes._spTree.append(copy.deepcopy(sh._element))
    for sh in s.placeholders:
        kind = sh.placeholder_format.type
        p = sh.text_frame.paragraphs[0]
        for r in list(p.runs)[1:]:
            r._r.getparent().remove(r._r)
        p.runs[0].text = title if kind == 1 else subtitle
    return s


def move_after(prs, slide, index):
    lst = prs.slides._sldIdLst
    ids = list(lst)
    el = ids[-1]
    lst.remove(el)
    lst.insert(index, el)


def pct(x, base):
    v = round((x / base - 1) * 100)
    return "0%" if v == 0 else f"\u2212{abs(v)}%" if v < 0 else f"+{v}%"


# ----------------------------------------------------------------------------- the slides
def slide_setup(prs, tpl, sw, clean):
    s = new_slide(prs, tpl, MARK, "Setup & Reproduction")
    # left: reproduction gate
    text(s, 212450, 1180000, 3400000, 300000, "Baseline reproduced, full val set", size=14, bold=True, face=HEAD_FONT)
    table(s, 212450, 1530000, [1500000, 800000, 800000],
          [["", "mAP", "NDS"], ["Published", "64.68", "69.28"], ["Ours", "64.69", "69.25"]],
          aligns=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
          styles={(1, 0): dict(color=DIM), (1, 1): dict(color=DIM), (1, 2): dict(color=DIM),
                  (2, 0): dict(color=BLUE, bold=True), (2, 1): dict(color=BLUE, bold=True), (2, 2): dict(color=BLUE, bold=True)})
    text(s, 212450, 2500000, 3150000, 2400000, [
        "BEVFusion LiDAR-only (TransFusion-L), 0.075 m voxels, 10 sweeps",
        "6,019 val samples, laptop RTX 4050",
        "Nothing else ran until the published number matched (gap +0.01 / \u22120.03)",
        "Sweeps merged deterministically for every run, clean included: clean mAP 64.66, same as the stock loader",
    ], size=12, bullet=True, line_spacing=1.2)
    # right: setup table
    rows = [["What was degraded", "Levels", "Runs"],
            ["Nothing (clean baseline)", "\u2014", "1"],
            ["LiDAR \u00b7 points dropped", "10, 25, 40, 60, 80%  (3 seeds)", "15"],
            ["LiDAR \u00b7 beams kept (of 32)", "24, 16, 12, 8, 4", "5"],
            ["LiDAR \u00b7 max range", "50, 40, 30, 20, 10 m", "5"],
            ["LiDAR \u00b7 sweeps dropped", "20, 40, 60, 80, 100%  (3 seeds)", "15"],
            ["Total", "full val set", "41"]]
    table(s, 3700000, 1180000, [2000000, 2500000, 600000], rows, row_h=360000,
          aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.RIGHT],
          styles={(1, 0): dict(color=DIM), (1, 1): dict(color=DIM), (1, 2): dict(color=DIM),
                  (6, 0): dict(color=BLUE), (6, 1): dict(color=BLUE), (6, 2): dict(color=BLUE)})
    text(s, 3700000, 3900000, 5100000, 900000, [
        "Corruptions are applied to each raw sweep before the sweeps are merged.",
        "Metrics: nuScenes mAP / NDS; retention = degraded mAP / clean mAP; scene-bootstrap confidence intervals.",
    ], size=11, color=DIM, line_spacing=1.2)
    return s


def slide_results(prs, tpl, sw, clean):
    s = new_slide(prs, tpl, MARK, "Degradation Test Results (full val set)")
    names = [("range_limit", "Range limit"), ("beam_reduction", "Beam reduction"), ("point_drop", "Point drop"),
             ("missing_sweeps", "Missing sweeps")]
    mean = lambda v: sum(v) / len(v)

    text(s, 203300, 1130000, 5400000, 280000, "One corruption, worst level (severity 5)", size=14, bold=True, face=HEAD_FONT)
    labels = {"range_limit": "Range 10 m", "beam_reduction": "4 of 32 beams",
              "point_drop": "80% points lost", "missing_sweeps": "0 past sweeps"}
    y = 1500000
    for key, _ in names:
        if (key, 5) not in sw:
            continue
        loss = 1 - mean(sw[(key, 5)]) / clean
        text(s, 203300, y + 20000, 1500000, 208200, labels[key], size=12)
        rect(s, 1760000, y, 2700000, 228600, TRACK)
        rect(s, 1760000, y, int(2700000 * loss), 228600, BLUE)
        text(s, 4560000, y + 20000, 700000, 208200, f"\u2212{round(loss * 100)}%", size=12, align=PP_ALIGN.RIGHT)
        y += 380000
    text(s, 203300, y + 20000, 4900000, 600000,
         "Losing geometry (range, beams) is far worse than losing a random share of points.",
         size=11, color=DIM, line_spacing=1.2)

    # right: retention by severity
    text(s, 5500000, 1130000, 3500000, 280000, "mAP kept vs clean, by severity", size=14, bold=True, face=HEAD_FONT)
    rows = [["", "S1", "S2", "S3", "S4", "S5"]]
    styles = {}
    levels = {"range_limit": "50 / 40 / 30 / 20 / 10 m", "beam_reduction": "", "point_drop": "", "missing_sweeps": ""}
    for key, label in names:
        row = [label]
        for sev in range(1, 6):
            row.append(f"{round(mean(sw[(key, sev)]) / clean * 100)}%" if (key, sev) in sw else "\u2026")
        rows.append(row)
    for r in range(1, len(rows)):
        for c in range(1, 6):
            if rows[r][c] != "\u2026" and int(rows[r][c][:-1]) < 60:
                styles[(r, c)] = dict(color=ORANGE, bold=True)
            elif rows[r][c] == "\u2026":
                styles[(r, c)] = dict(color=DIM)
    table(s, 5500000, 1500000, [1150000, 470000, 470000, 470000, 470000, 470000], rows, row_h=380000, size=11,
          aligns=[PP_ALIGN.LEFT] + [PP_ALIGN.RIGHT] * 5, styles=styles)
    text(s, 5500000, 3500000, 3450000, 900000, [
        f"Clean mAP {clean * 100:.2f}, NDS 69.21 (6,019 samples).",
        "Point drop and missing sweeps: mean of 3 seeds.",
        "Orange: lost more than 40%.",
    ], size=10, color=DIM, line_spacing=1.25)
    text(s, 203300, 3950000, 5000000, 800000, [
        ("Half the mAP is gone at about 20 m range or 8\u201312 beams.", dict(bold=True)),
        ("Random point loss never gets there: 74% is kept with 80% of the points dropped.", dict(space_before=3)),
    ], size=12, line_spacing=1.15)
    return s


def slide_compare(prs, tpl, sw, clean):
    s = new_slide(prs, tpl, MARK, "vs Camera and Fusion: same corruption, same 81 samples")
    L, F, C = mini(), fusion(), camera()
    lc, fc, cc = L[("clean", 0)], F[("baseline", "clean")], C[("clean", 0)]
    rows = [["Corruption", "Camera (YOLO11s)", "Fusion (C+L)", "LiDAR-only"],
            ["Darkening 0.1\u00d7", pct(C[("brightness", 3)], cc), pct(F[("cam_brightness", "bright0.1")], fc), "0%"],
            ["Blur 10 px", pct(C[("blur", 3)], cc), pct(F[("cam_blur", "blur10px")], fc), "0%"],
            ["Range 30 m", "n/a", pct(F[("lidar_range", "range30m")], fc), pct(L[("range_limit", 3)], lc)],
            ["Range 20 m", "n/a", pct(F[("lidar_range", "range20m")], fc), pct(L[("range_limit", 4)], lc)],
            ["75\u201380% points dropped", "n/a", pct(F[("lidar_point_drop", "drop0.75")], fc), pct(L[("point_drop", 5)], lc)],
            ["No past sweeps", "n/a", pct(F[("lidar_sweeps", "sweeps0")], fc), pct(L[("missing_sweeps", 5)], lc)]]
    styles = {}
    for r in range(1, len(rows)):
        for c in (1, 2, 3):
            if rows[r][c] == "n/a":
                styles[(r, c)] = dict(color=DIM)
    for r in (1, 2):
        styles[(r, 3)] = dict(color=BLUE, bold=True)
        styles[(r, 1)] = dict(color=ORANGE, bold=True)
    table(s, 212450, 1180000, [2400000, 2100000, 2000000, 2000000], rows, row_h=360000,
          aligns=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT], styles=styles)
    text(s, 212450, 3850000, 8600000, 1100000, [
        ("Change in mAP vs each model's own clean run (2-D AP50 for the camera, 3-D mAP for the others).",
         dict(color=DIM, size=10)),
        ("LiDAR is immune to light and blur; the camera loses the most.", dict(space_before=6)),
        ("Range loss hurts fusion and LiDAR-only equally: cameras do not recover range. They help when LiDAR is sparse.",
         dict(space_before=3)),
    ], size=12, line_spacing=1.15)
    return s


def slide_distance(prs, tpl, sw, clean):
    import csv
    s = new_slide(prs, tpl, MARK, "Where each sensor still sees: recall by distance")
    cam = json.load(open(IN / "camera_distance_recall.json"))
    lr = defaultdict(list)
    for r in csv.DictReader(open(RES / "lane_recall_mini.csv")):
        lr[(r["corruption"], int(r["severity"]), r["bin"])].append(float(r["recall"]))
    lidar = lambda c, sev, b: sum(lr[(c, sev, b)]) / len(lr[(c, sev, b)])
    bins = [("near_0_20m", "0\u201320 m"), ("medium_20_40m", "20\u201340 m"), ("far_40m_plus", "40+ m")]
    series = [("Camera", [cam["clean_0"][b]["recall"] for b, _ in bins], ORANGE),
              ("Camera, blur 10 px", [cam["blur_3"][b]["recall"] for b, _ in bins], "9A6A3E"),
              ("LiDAR", [lidar("clean", 0, b) for b, _ in bins], BLUE)]
    x0, base, top, gw, bw = 380000, 4120000, 1500000, 1750000, 470000
    h = base - top
    for g, (_, lab) in enumerate(bins):
        gx = x0 + g * (gw + 120000)
        for k, (_, vals, col) in enumerate(series):
            v = vals[g]
            bh = max(int(h * v / 1.0), 12000)
            bx = gx + k * (bw + 40000) + 100000
            rect(s, bx, base - bh, bw, bh, col, rounded=False)
            text(s, bx - 60000, base - bh - 190000, bw + 120000, 170000, f"{v:.2f}", size=9, align=PP_ALIGN.CENTER)
        text(s, gx, base + 50000, 4 * (bw + 40000), 200000, lab, size=11, color=DIM, align=PP_ALIGN.CENTER)
    ln = s.shapes.add_connector(1, Emu(x0 - 60000), Emu(base), Emu(x0 + 3 * (gw + 120000)), Emu(base))
    ln.line.color.rgb = rgb(BORDER)
    lx = 380000
    for name, _, col in series:
        rect(s, lx, 1250000, 130000, 130000, col, rounded=False)
        text(s, lx + 180000, 1230000, 1300000, 170000, name, size=10)
        lx += 1900000
    text(s, 6050000, 1500000, 2800000, 3200000, [
        ("Same 1,310 objects visible to the front camera", dict(bold=True, face=HEAD_FONT, size=12)),
        ("LiDAR finds more of the near and mid-range objects.", dict(space_before=6, nobullet=False)),
        ("40+ m: LiDAR recall is 0.10 against 0.33 for the camera, and 190 of the 1,310 objects are beyond the 54 m LiDAR grid.",
         dict(space_before=4)),
        ("Blur of 10 px cuts the camera's recall beyond 40 m from 0.33 to 0.09.", dict(space_before=4)),
        ("Camera: 2-D IoU 0.5. LiDAR: 3-D centre within 2 m. Score threshold 0.25 for both.", dict(space_before=8, color=DIM, size=9)),
    ], size=11, bullet=False, line_spacing=1.15)
    return s


def slide_ros(prs, tpl, sw, clean):
    s = new_slide(prs, tpl, MARK, "ROS 2 Node & Speed")
    text(s, 212450, 1180000, 4000000, 300000, "LiDAR-only detector node", size=14, bold=True, face=HEAD_FONT)
    text(s, 212450, 1560000, 3800000, 3000000, [
        "Replays real mini-val sweeps with TF through the node",
        "Boxes match the offline run to 1\u20134 mm and 0.002 in score",
        "Same match with a corruption set live (range limit)",
        "LiDAR corruption node output is identical to the offline code",
        "Runs at about 0.3\u20130.5 s per frame on the laptop GPU: not real time (the sensor runs at 20 Hz)",
    ], size=12, bullet=True, line_spacing=1.25)
    rows = [["Model", "Hardware", "Per frame"],
            ["Camera YOLO11s", "CPU only", "45 ms"],
            ["Fusion BEVFusion", "RTX 4070 SUPER", "416 ms"],
            ["LiDAR-only BEVFusion", "RTX 4050 laptop", "0.3\u20130.5 s"]]
    table(s, 4300000, 1180000, [2050000, 1550000, 1050000], rows, row_h=360000,
          aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.RIGHT],
          styles={(3, 0): dict(color=BLUE, bold=True), (3, 1): dict(color=BLUE, bold=True), (3, 2): dict(color=BLUE, bold=True)})
    text(s, 4300000, 2850000, 4650000, 1500000, [
        "Different hardware, so only indicative.",
        "About 200 ms of a LiDAR frame is the deterministic voxelizer; turning it off is about 2\u00d7 faster at no visible score change (not used for any result here).",
        "Fusion's real-time test showed latency costs about a third of the accuracy; not measured for the LiDAR-only node.",
    ], size=10, color=DIM, line_spacing=1.25)
    return s


def runs_text(slide, x, y, w, h, pieces, size=12, face=BODY_FONT):
    """one paragraph made of (text, color, bold) pieces"""
    tb = slide.shapes.add_textbox(Emu(x), Emu(y), Emu(w), Emu(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.line_spacing = 1.1
    for t, color, bold in pieces:
        r = p.add_run()
        r.text = t
        font(r, size, color, bold, face)
    return tb


def slide_insights(prs, title_tpl):
    """Content version of the empty 'Key Insights' divider: 2x2 cards in the style of the 'Three approaches' slide."""
    L, F, C = mini(), fusion(), camera()
    lc, fc, cc = L[("clean", 0)], F[("baseline", "clean")], C[("clean", 0)]
    import csv
    far = defaultdict(list)
    for r in csv.DictReader(open(RES / "lane_recall_mini.csv")):
        if r["corruption"] == "clean" and r["bin"] == "far_40m_plus":
            far["l"].append(float(r["recall"]))
    cam_far = json.load(open(IN / "camera_distance_recall.json"))["clean_0"]["far_40m_plus"]["recall"]
    lidar_far = sum(far["l"]) / len(far["l"])

    s = prs.slides.add_slide(title_tpl.slide_layout)
    for ph in list(s.placeholders):
        ph._element.getparent().remove(ph._element)
    for sh in title_tpl.shapes:
        if sh.shape_type == 14:
            s.shapes._spTree.append(copy.deepcopy(sh._element))
    for sh in s.placeholders:
        p = sh.text_frame.paragraphs[0]
        for r in list(p.runs)[1:]:
            r._r.getparent().remove(r._r)
        p.runs[0].text = "Key Insights"

    CY, TEAL = "9AE9FF", "6DCFBE"
    def stat(label, color, val):
        return [(label + " ", DIM, False), (val, color, True)]
    cards = [
        ("Each sensor fails on its own corruption",
         "Darkening to 0.1\u00d7 brightness: the camera drops most, LiDAR is untouched.",
         stat("Camera", ORANGE, pct(C[("brightness", 3)], cc)) + [("    ", DIM, False)] + stat("Fusion", TEAL, pct(F[("cam_brightness", "bright0.1")], fc))
         + [("    ", DIM, False)] + stat("LiDAR", BLUE, "0%")),
        ("Cameras do not recover lost range",
         "A 30 m range limit hurts LiDAR-only and fusion by the same amount.",
         stat("Fusion", TEAL, pct(F[("lidar_range", "range30m")], fc)) + [("    ", DIM, False)] + stat("LiDAR", BLUE, pct(L[("range_limit", 3)], lc))),
        ("Cameras cushion sparse LiDAR",
         "With about 75\u201380% of the points dropped, fusion loses far less than LiDAR-only.",
         stat("Fusion", TEAL, pct(F[("lidar_point_drop", "drop0.75")], fc)) + [("    ", DIM, False)] + stat("LiDAR", BLUE, pct(L[("point_drop", 5)], lc))),
        ("Only the camera reaches far",
         "Recall beyond 40 m, same 1,310 objects. 14% of them lie beyond the LiDAR grid (54 m).",
         stat("Camera", ORANGE, f"{cam_far:.2f}") + [("    ", DIM, False)] + stat("LiDAR", BLUE, f"{lidar_far:.2f}")),
    ]
    cw, ch, gx, gy, x0, y0 = 4180000, 1300000, 200000, 120000, 290000, 1300000
    for i, (head, body, stats) in enumerate(cards):
        cx = x0 + (i % 2) * (cw + gx)
        cy = y0 + (i // 2) * (ch + gy)
        card = rect(s, cx, cy, cw, ch, "0A1417")
        card.adjustments[0] = 0.12
        bar = rect(s, cx, cy + 90000, 30000, ch - 180000, CY, rounded=False)
        text(s, cx + 200000, cy + 150000, cw - 360000, 280000, head, size=14, color=CY, bold=True, face=HEAD_FONT)
        text(s, cx + 200000, cy + 480000, cw - 360000, 500000, body, size=11, line_spacing=1.2)
        runs_text(s, cx + 200000, cy + ch - 360000, cw - 360000, 260000, stats, size=13)
    text(s, 290000, 4120000, 8560000, 300000,
         "LiDAR carries most of this fusion model's accuracy; the cameras cushion sparse LiDAR.",
         size=13, bold=True, face=HEAD_FONT, color=TEXT, align=PP_ALIGN.CENTER)
    text(s, 290000, 4500000, 8560000, 220000,
         "nuScenes mini-val, 81 samples. Change in mAP vs each model's own clean run (camera: 2-D AP50). Recall at score 0.25.",
         size=9, color=DIM, align=PP_ALIGN.CENTER)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deck", required=True)
    ap.add_argument("--sweep-dir", required=True)
    ap.add_argument("--out", default=None, help="default: overwrite --deck (a .bak copy is kept next to it)")
    a = ap.parse_args()

    deck = Path(a.deck)
    out = Path(a.out) if a.out else deck
    if out == deck:
        shutil.copy(deck, deck.with_suffix(".bak.pptx"))
    prs = Presentation(str(deck))

    # drop slides from a previous run
    for sl in list(prs.slides):
        if any(sh.has_text_frame and sh.text_frame.text.strip() == MARK for sh in sl.shapes if sh.is_placeholder):
            rid = [r for r in prs.part.rels if prs.part.rels[r].target_part is sl.part][0]
            prs.part.drop_rel(rid)
            prs.slides._sldIdLst.remove([i for i in prs.slides._sldIdLst if i.rId == rid][0])
    slides = list(prs.slides)
    tpl = next(sl for sl in slides if any(sh.has_text_frame and sh.text_frame.text.strip() == "BEVFusion"
                                          for sh in sl.shapes if sh.is_placeholder))
    header = next(i for i, sl in enumerate(slides)
                  if any(sh.has_text_frame and sh.text_frame.text.strip().lower().startswith("lidar") for sh in sl.shapes))
    sw, clean = sweep_results(Path(a.sweep_dir))
    pos = header + 1
    for fn in (slide_setup, slide_results, slide_compare, slide_distance, slide_ros):
        fn(prs, tpl, sw, clean)
        move_after(prs, None, pos)
        pos += 1
    # Key Insights: replace the empty divider with the content slide, same position
    def title_of(sl):
        return next((sh.text_frame.text.strip() for sh in sl.shapes if sh.is_placeholder and sh.has_text_frame), "")
    slides = list(prs.slides)
    ki = next(i for i, sl in enumerate(slides) if title_of(sl) == "Key Insights")
    old = slides[ki]
    rid = [r for r in prs.part.rels if prs.part.rels[r].target_part is old.part][0]
    prs.part.drop_rel(rid)
    prs.slides._sldIdLst.remove([i for i in prs.slides._sldIdLst if i.rId == rid][0])
    title_tpl = next(sl for sl in prs.slides if title_of(sl).startswith("Three approaches"))
    slide_insights(prs, title_tpl)
    move_after(prs, None, ki)
    # dropped slides leave gaps/collisions in the part names: renumber in slide order
    from pptx.opc.packuri import PackURI
    for n, sl in enumerate(prs.slides, 1):
        sl.part.partname = PackURI(f"/ppt/slides/slide{n}.xml")
    prs.save(str(out))
    print(f"saved {out} with {len(prs.slides)} slides; LiDAR slides at {header + 2}-{pos}")


if __name__ == "__main__":
    main()
