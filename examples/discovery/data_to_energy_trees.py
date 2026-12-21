"""Compact, algebraically verified expression trees for the six-case overview.

The circular operators use purple fills and white symbols; rounded invariant
and coefficient terminals use opaque lavender and gray fills. Reference-energy
constants are omitted from the trees; ``validate_case_trees`` checks their
stress-producing parts against the frozen symbolic expressions.
"""
from __future__ import annotations

from functools import lru_cache
import json

import numpy as np
import sympy as sp
from data_to_energy_pruning import SILICONE_RUN
from matplotlib.patches import Ellipse, FancyBboxPatch, PathPatch
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D

from paths import FIGURE2
I1, I2, a, b, c, d = sp.symbols("I1 I2 a b c d")
SYMBOLS = {str(s): s for s in (I1, I2, a, b, c, d)}
OPERATOR_FILL = "#765197"
OPERATOR_TEXT = "#ffffff"
VARIABLE_FILL = "#eee7f5"
VARIABLE_EDGE = "#a18ab7"
VARIABLE_TEXT = "#533b70"
COEFFICIENT_FILL = "#f0f1f4"
COEFFICIENT_EDGE = "#a9aeba"
COEFFICIENT_TEXT = "#4d5665"
EDGE = "#8d8596"

# Tree drawings preserve the expression. The silicone tree combines nested squares.
# Each operator is binary except for the one-child integer-power nodes.
TREES = {
    "mooney_rivlin": ("+", ("*", "a", "I1"), ("*", "b", "I2")),
    "arruda_boyce": (
        "+", ("*", ("+", "I1", "d"), ("+", ("*", ("^2", "I1"), "b"), "c")),
        ("*", "I2", "a")),
    "treloar": (
        "*", ("+", ("*", "a", ("^4", "I1")), "b"),
        ("+", "I1", ("/", "I2", "I1"))),
    "meunier": (
        "*", ("^2", "I1"), ("-", ("/", "a", ("^4", "I2")), "b")),
    "yohsuke": (
        "^2", ("+", ("+", ("*", "a", "I1"), "b"),
                 ("/", ("*", "a", "I2"), "I1"))),
    "brain": (
        "*", ("-", "I1", "a"), ("-", ("*", "b", ("*", "I1", "I2")), "c")),
}

COEFFICIENTS = {
    "mooney_rivlin": {"a": "0.17999133", "b": "0.020017272"},
    "arruda_boyce": {"a": "0.00057471957", "b": "6.3673564e-5", "c": "0.54257566", "d": "-7.564203"},
    "treloar": {"a": "4.4198347e-9", "b": "0.1646727"},
    "meunier": {"a": "-1.0762817", "b": "-0.017142607"},
    "yohsuke": {"a": "0.041056108", "b": "4.312995"},
    "brain": {"a": "1.636408", "b": "1.1462871", "c": "19.059301"},
}


def tree_expression(tree):
    """Evaluate exactly the tree that is drawn, before coefficient insertion."""
    if isinstance(tree, str):
        return SYMBOLS[tree]
    op, *kids = tree
    args = [tree_expression(kid) for kid in kids]
    if op.startswith("^"):
        return args[0] ** int(op[1:])
    if op == "+":
        return args[0] + args[1]
    if op == "-":
        return args[0] - args[1]
    if op == "*":
        return args[0] * args[1]
    if op == "/":
        return args[0] / args[1]
    raise ValueError(op)


@lru_cache(maxsize=1)
def validate_case_trees():
    """Return proven-equivalent numeric expressions and their datum shifts."""
    bench = json.loads((FIGURE2 / "fig2_benchmarks.json").read_text())
    measured = json.loads((FIGURE2 / "fig3_experiments.json").read_text())
    result = {}
    for key, tree in TREES.items():
        coefficients = {SYMBOLS[k]: sp.Rational(v) for k, v in COEFFICIENTS[key].items()}
        expression = sp.expand(tree_expression(tree).subs(coefficients))
        if key == "meunier":
            selected = SILICONE_RUN / "selection.json"
            raw = json.loads(selected.read_text(encoding="utf-8"))["raw_tree"]
            frozen = sp.sympify(raw, locals={**SYMBOLS, "square": lambda x: x**2}, rational=True)
        elif key in bench:
            frozen = sp.sympify(bench[key]["raw_expression"], locals=SYMBOLS, rational=True)
        else:
            frozen = sp.sympify(measured[key]["raw_expression"], locals=SYMBOLS, rational=True)
        delta = sp.cancel(sp.expand(expression - frozen))
        assert not delta.has(I1, I2), (key, delta)
        assert sp.diff(expression - frozen, I1) == 0 or sp.simplify(sp.diff(expression - frozen, I1)) == 0
        assert sp.diff(expression - frozen, I2) == 0 or sp.simplify(sp.diff(expression - frozen, I2)) == 0
        result[key] = dict(symbolic_expression=str(tree_expression(tree)),
                           numeric_expression=str(expression), reference_shift=str(delta),
                           coefficients=COEFFICIENTS[key])
    return result


def _layout(tree, bottom=.09, top=.91):
    """Put leaves in expression order and keep every operator above its children."""
    nodes, children, leaves = {}, {}, []

    def walk(node, depth=0):
        index = len(nodes)
        key = "root" if index == 0 else str(index)
        nodes[key] = dict(depth=depth, token=node if isinstance(node, str) else node[0])
        if isinstance(node, str):
            leaves.append(key)
        else:
            children[key] = [walk(k, depth+1) for k in node[1:]]
        return key

    walk(tree)
    maxdepth = max(v["depth"] for v in nodes.values())
    for key, x in zip(leaves, np.linspace(.065, .935, len(leaves))):
        nodes[key]["x"] = float(x)
        nodes[key]["y"] = bottom

    def place(key):
        if key not in children:
            return nodes[key]["x"]
        xs = [place(child) for child in children[key]]
        nodes[key]["x"] = (min(xs)+max(xs))/2
        nodes[key]["y"] = top - nodes[key]["depth"]*(top-bottom)/maxdepth
        return nodes[key]["x"]

    place("root")
    return nodes, children


def draw_case_tree(ax, key, *, fontsize=5.5, node_points=7.2,
                   show_coefficients=False, coefficient_fontsize=4.5):
    """Draw a narrow vector tree; return its verified semantics.

    ``ax`` may be about 0.9 inch wide by 1.1 inch tall. The default deliberately
    contains only operators and terminal symbols. Optional coefficient rows
    can be enabled if extra vertical space is available.
    """
    metadata = validate_case_trees()[key]
    bottom = .25 if show_coefficients else .075
    nodes, children = _layout(TREES[key], bottom=bottom)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    pos = ax.get_position()
    figw, figh = ax.figure.get_size_inches()
    xdiam = node_points/(figw*pos.width*72)
    ydiam = node_points/(figh*pos.height*72)
    # Allow vertical space for the invariant subscripts at print size.
    leaf_half_height = ydiam*.56
    for parent, kids in children.items():
        x, y = nodes[parent]["x"], nodes[parent]["y"]
        parent_bottom = y - ydiam/2
        joint = y - .075
        for kid in kids:
            xx, yy = nodes[kid]["x"], nodes[kid]["y"]
            child_top = yy + (ydiam/2 if kid in children else leaf_half_height + .002)
            # Keep connectors outside the filled nodes and their labels.
            ax.plot([x, x, xx, xx], [parent_bottom, joint, joint, child_top],
                    color=EDGE, lw=.45, solid_capstyle="round", solid_joinstyle="round", zorder=1)
    for name, node in nodes.items():
        x, y, token = node["x"], node["y"], node["token"]
        if name in children:
            label = {"*": r"$\times$", "/": r"$\div$", "+": "$+$", "-": "$-$"}.get(token)
            if label is None:
                label = rf"$x^{{{token[1:]}}}$"
            patch = Ellipse((x, y), xdiam, ydiam, fc=OPERATOR_FILL,
                            ec=OPERATOR_FILL, lw=.5, zorder=2)
            color = OPERATOR_TEXT
        else:
            label = {"I1": "$I_1$", "I2": "$I_2$"}.get(token, f"${token}$")
            variable = token in ("I1", "I2")
            patch = FancyBboxPatch((x-xdiam*.55, y-leaf_half_height), xdiam*1.1, 2*leaf_half_height,
                                  boxstyle="round,pad=0.002,rounding_size=.012",
                                  fc=VARIABLE_FILL if variable else COEFFICIENT_FILL,
                                  ec=VARIABLE_EDGE if variable else COEFFICIENT_EDGE,
                                  lw=.45, zorder=2)
            color = VARIABLE_TEXT if variable else COEFFICIENT_TEXT
        ax.add_patch(patch)
        if name in children:
            # Center the visible glyph, avoiding backend-dependent mathtext baselines.
            # Powers need extra inset for their upper-right superscripts.
            glyph = TextPath((0, 0), label, size=fontsize*(.94 if token.startswith("^") else 1))
            bounds = glyph.get_extents()
            transform = (Affine2D()
                         .translate(-bounds.x0-bounds.width/2, -bounds.y0-bounds.height/2)
                         .scale(1/(figw*pos.width*72), 1/(figh*pos.height*72))
                         .translate(x, y) + ax.transData)
            ax.add_patch(PathPatch(glyph, transform=transform, fc=color, ec="none", zorder=3))
        else:
            ax.text(x, y, label, fontsize=fontsize, ha="center", va="center", color=color, zorder=3)
    if show_coefficients:
        values = list(COEFFICIENTS[key].items())
        for i, (symbol, number) in enumerate(values):
            val = float(number)
            if 0 < abs(val) < .01:
                mantissa, exponent = f"{val:.3e}".split("e")
                number = rf"{mantissa}\!\times\!10^{{{int(exponent)}}}"
            else:
                number = f"{val:.4f}"
            ax.text(.02, .18-i*.046, rf"${symbol}={number}$", fontsize=coefficient_fontsize,
                    color=COEFFICIENT_TEXT, ha="left", va="top")
    return metadata


if __name__ == "__main__":
    for name, record in validate_case_trees().items():
        print(name, record["symbolic_expression"], "verified")
