"""Graphical overview of the recorded stages in manuscript Figures 3--6."""
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import MaxNLocator

import figstyle as fs
from data_to_energy_trees import (
    draw_case_tree, OPERATOR_FILL, OPERATOR_TEXT, VARIABLE_FILL, VARIABLE_EDGE,
    VARIABLE_TEXT, COEFFICIENT_FILL, COEFFICIENT_EDGE, COEFFICIENT_TEXT, EDGE,
)
from data_to_energy_pruning import load_pruning_data, draw_pruning

I1, I2 = sp.symbols("I1 I2")
ORANGE, PURPLE, TEAL = "#a46719", "#765197", "#287e75"


def nominal_stress(case, mode, coordinate):
    """Differentiate the full-precision recorded final energy."""
    x = np.asarray(coordinate)
    energy = case["final_expr"]
    w1 = sp.lambdify((I1, I2), sp.diff(energy, I1), "numpy")
    w2 = sp.lambdify((I1, I2), sp.diff(energy, I2), "numpy")
    if mode == "SS":
        invariant = 3 + x*x
        return 2*x*(w1(invariant, invariant)+w2(invariant, invariant))
    l2 = x**-.5 if mode in ("UT", "UC") else (np.ones_like(x) if mode == "PS" else x)
    l3 = 1/(x*l2)
    first = x*x+l2*l2+l3*l3
    second = (x*l2)**2+(l2*l3)**2+(l3*x)**2
    return 2*(x-x**-3*l2**-2)*(w1(first,second)+l2*l2*w2(first,second))


def render(cases, destination):
    fs.use_latex_fonts()
    plt.rcParams.update({"font.size": 6, "axes.labelsize": 5.8,
                         "xtick.labelsize": 5.3, "ytick.labelsize": 5.3})
    fig = plt.figure(figsize=(7.18, 8.12), facecolor="white")
    bg = fig.add_axes([0, 0, 1, 1], zorder=0)
    bg.set(xlim=(0,1), ylim=(0,1)); bg.axis("off")
    left, right, gap = .080, .990, .023
    width = (right-left-5*gap)/6
    xs = [left+j*(width+gap) for j in range(6)]
    centers = [x+width/2 for x in xs]
    center = (left+right)/2

    def text(x,y,s,**kw):
        options = dict(color=fs.INK, ha="center", va="center", fontsize=6)
        options.update(kw)
        return bg.text(x,y,s,**options)

    def arrow(p,q,scale=4.3,lw=.55):
        bg.add_patch(FancyArrowPatch(p,q,arrowstyle="-|>",mutation_scale=scale,
                                    color="black",lw=lw,zorder=1))

    def stage(letter,title,y):
        text(.023,y+.014,letter,fontsize=9,weight="bold",color="black")
        text(.023,y-.010,title,fontsize=6.2,color="black")

    def circle(x,y,label="",color=PURPLE,r=.008,filled=False,
               facecolor=None,textcolor=None):
        # Convert the horizontal radius to the matching physical vertical radius.
        bg.add_patch(Ellipse((x,y),2*r,2*r*7.18/8.12,
                             ec=color,fc=facecolor if facecolor is not None else ("#faecd9" if filled else "white"),
                             lw=.65,zorder=4))
        if label:
            text(x,y,label,fontsize=6.8,color=textcolor if textcolor is not None else color,zorder=5)

    def leaf(x,y,label,*,variable=True):
        bg.add_patch(FancyBboxPatch((x-.010,y-.007),.020,.014,
                                    boxstyle="round,pad=.001,rounding_size=.002",
                                    fc=VARIABLE_FILL if variable else COEFFICIENT_FILL,
                                    ec=VARIABLE_EDGE if variable else COEFFICIENT_EDGE,lw=.55,zorder=4))
        text(x,y,label,fontsize=6.7,color=VARIABLE_TEXT if variable else COEFFICIENT_TEXT,zorder=5)

    def fan(top,bottom,input_y):
        # A shared graphical module denotes one procedure applied per case.
        for j,cx in enumerate(centers):
            port = center-.050+.100*j/5
            arrow((cx,input_y),(port,top))
            arrow((port,bottom),(cx,bottom-.025))

    # Only the node-and-edge motif from Figure 1, with invariant labels.
    def network():
        cy=.771
        layers=[[(center-.048,cy+.012),(center-.048,cy-.012)],
                [(center,cy+.020),(center,cy),(center,cy-.020)],
                [(center+.048,cy)]]
        for source,target in zip(layers[:-1],layers[1:]):
            for a in source:
                for b in target:
                    bg.plot([a[0],b[0]],[a[1],b[1]],color=ORANGE,lw=.55,zorder=2)
        for layer in layers:
            for x,y in layer:
                circle(x,y,color=ORANGE,filled=layer is layers[-1])
        text(center-.064,cy+.012,r"$I_1$",ha="right",color=ORANGE,fontsize=6.4)
        text(center-.064,cy-.012,r"$I_2$",ha="right",color=ORANGE,fontsize=6.4)
        fan(.803,.738,.822)

    # The same c*I1 + I2/I1 schematic tree used in Figure 1.
    def symbolic_icon():
        positions={"root":(center,.574),"mul":(center-.031,.554),
                   "div":(center+.031,.554),"c":(center-.047,.534),
                   "i1a":(center-.015,.534),"i2":(center+.015,.534),
                   "i1b":(center+.047,.534)}
        for a,b in (("root","mul"),("root","div"),("mul","c"),
                    ("mul","i1a"),("div","i2"),("div","i1b")):
            p,q=positions[a],positions[b]
            bg.plot([p[0],q[0]],[p[1],q[1]],color=EDGE,lw=.6,zorder=2)
        for key,label in (("root","+"),("mul",r"$\times$"),("div",r"$\div$")):
            circle(*positions[key],label,color=OPERATOR_FILL,
                   facecolor=OPERATOR_FILL,textcolor=OPERATOR_TEXT)
        for key,label in (("c",r"$c$"),("i1a",r"$I_1$"),("i2",r"$I_2$"),("i1b",r"$I_1$")):
            leaf(*positions[key],label,variable=key!="c")
        fan(.587,.521,.600)

    handles=[Line2D([],[],color=c,marker=m,mfc="white",ms=2.6,lw=0,label=mode)
             for mode,(c,m) in fs.PATHS.items()]
    bg.legend(handles=handles,loc="upper right",bbox_to_anchor=(.995,1.003),
              frameon=False,ncol=5,columnspacing=1.0,handletextpad=.3,fontsize=5.8)
    for x,case in zip(centers,cases):
        text(x,.966,case["title"],fontsize=6.7,weight="bold",va="top",linespacing=1.1)

    def stress_panel(case,x,y,kind):
        ax=fig.add_axes([x+.009,y,width-.012,.084],zorder=3)
        for mode,arr in case["data"].items():
            color,marker=fs.PATHS[mode]
            translate=case["key"]=="brain" and mode in ("UT","UC")
            xx=arr[:,0]-1 if translate else arr[:,0]
            step=3 if case["source"]=="Synthetic data" else 1
            ax.plot(xx[::step],arr[::step,1]/case["peak"],marker,ms=2.0,mfc="white",
                    mec=color,mew=.5,ls="none",zorder=3)
            if kind=="nn":
                xx,yy=case["nn"][mode].T
            elif kind=="final":
                xx=np.linspace(arr[:,0].min(),arr[:,0].max(),180)
                yy=nominal_stress(case,mode,xx)
            else:
                continue
            ax.plot(xx-1 if translate else xx,yy/case["peak"],color=color,lw=.85,zorder=4)
        if case["key"]=="brain":
            ax.set(xlim=(-.215,.215),ylim=(-1.1,1.1),xticks=[-.2,0,.2],yticks=[-1,0,1])
        else:
            ax.set(xlim=(.95,max(a[:,0].max() for a in case["data"].values())*1.02),
                   ylim=(-.035,1.08),yticks=[0,.5,1])
            ax.xaxis.set_major_locator(MaxNLocator(3))
        fs.style_axes(ax)
        ax.tick_params(pad=1,length=1.8,width=.4)
        ax.set_xlabel(r"$\lambda_1-1,\gamma$" if case["key"]=="brain" else r"$\lambda_1$",labelpad=.5)
        if case is cases[0]:
            ax.set_ylabel(r"$P/P_{\max}$",labelpad=1)
        return ax

    stage("A","Data",.887)
    stage("B","NN",.665)
    stage("C","SR",.434)
    stage("D","Prune",.277)
    stage("E","Final",.143)
    for x,case in zip(xs,cases):
        stress_panel(case,x,.848,"data")
    network()
    for x,case in zip(xs,cases):
        stress_panel(case,x,.628,"nn")
    symbolic_icon()
    tree_records={}
    for x,cx,case in zip(xs,centers,cases):
        ax=fig.add_axes([x-.002,.368,width+.004,.129],zorder=3)
        tree_records[case["key"]]=draw_case_tree(ax,case["key"])
        text(cx,.355,"Raw SR",fontsize=5.6)
    pruning=load_pruning_data(cases)
    for x,cx,case in zip(xs,centers,cases):
        # Left inset accommodates term labels without touching the previous column.
        ax=fig.add_axes([x+.030,.236,width-.034,.082],zorder=3)
        draw_pruning(ax,case,pruning)
        arrow((cx,.196),(cx,.181))
        stress_panel(case,x,.098,"final")

    order={"mooney_rivlin":[I1,I2],"arruda_boyce":[I1,I1**3],
           "treloar":[I1**5,I1,I2/I1],"meunier":[I1**2,I1**2/I2**4],
           "yohsuke":[I1**2,I1,I2,I2/I1],"brain":[I1**2*I2,I1*I2,I1]}
    def basis_tex(t):
        if t==I2/I1: return "I_2/I_1"
        if t==I1**2/I2**4: return "I_1^2/I_2^4"
        return sp.latex(t).replace("I_{1}","I_1").replace("I_{2}","I_2")
    for x,cx,case in zip(xs,centers,cases):
        # Mathematical results only; the reference shift is defined in the caption.
        coefficients=case["final_expr"].as_coefficients_dict()
        n=len(order[case["key"]])
        text(x,.064,r"$\Psi=$",ha="left",fontsize=6.2,color="black")
        for k,t in enumerate(order[case["key"]]):
            c=float(coefficients[t]); sign="-" if c<0 else ("+" if k else "")
            if abs(c)<.01:
                mantissa,exponent=f"{abs(c):.3e}".split("e")
                number=rf"{mantissa}\times10^{{{int(exponent)}}}"
            else: number=f"{abs(c):.4f}"
            text(x,.051-k*.0125,rf"${sign}{number}\,\Delta({basis_tex(t)})$",
                 fontsize=5.8,ha="left")
    fs.prepare_latex_text(fig)
    fig.canvas.draw()
    fig.savefig(destination.with_suffix(".pdf"))
    fig.savefig(destination.with_suffix(".png"),dpi=300)
    plt.close(fig)
    return {"trees":tree_records,"pruning":pruning}
