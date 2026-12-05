# IEEE architecture figure: Proposed Method (M1, M2 evaluated; integration/M3/M4/IoT proposed)
W, H = 1000, 560
F = "Arial, Helvetica, sans-serif"
BLUE, INK, GREY, LGREY = "#1F4E79", "#1A1A1A", "#6E6E6E", "#9A9A9A"
out = []
def rect(x, y, w, h, stroke=BLUE, fill="#FFFFFF", dash=None, sw=1.6, rx=6):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')
def text(x, y, s, size=16, weight="normal", color=INK, anchor="middle", italic=False):
    st = ' font-style="italic"' if italic else ""
    out.append(f'<text x="{x}" y="{y}" font-family="{F}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}"{st}>{s}</text>')
def box(x, y, w, h, lines, stroke=BLUE, dash=None, color=INK, fill="#FFFFFF"):
    rect(x, y, w, h, stroke=stroke, dash=dash, fill=fill)
    n = len(lines); lh = 20
    y0 = y + h / 2 - (n - 1) * lh / 2 + 6
    for i, (s, kw) in enumerate(lines):
        text(x + w / 2, y0 + i * lh, s, color=kw.get("color", color), size=kw.get("size", 16), weight=kw.get("weight", "normal"), italic=kw.get("italic", False))
def arrow(path, color=INK, dash=None, mid="a"):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="1.6"{d} marker-end="url(#{mid})"/>')
B = {"weight": "bold", "size": 17}
N = {}
S = {"size": 15}
# regions
rect(15, 15, 600, 335, stroke=BLUE, fill="#EEF3F8", sw=2.0, rx=10)
text(30, 42, "EXPERIMENTALLY EVALUATED IN THIS PAPER", size=15, weight="bold", color=BLUE, anchor="start")
rect(640, 15, 345, 530, stroke=GREY, fill="none", dash="7 5", sw=1.8, rx=10)
text(655, 42, "PROPOSED / FUTURE WORK", size=15, weight="bold", color=GREY, anchor="start")
text(655, 62, "(not evaluated)", size=15, color=GREY, anchor="start", italic=True)
rect(15, 370, 600, 175, stroke=GREY, fill="none", dash="7 5", sw=1.8, rx=10)
text(30, 397, "FUTURE VALIDATION (not evaluated)", size=15, weight="bold", color=GREY, anchor="start")
# data sources
box(35, 65, 215, 120, [("MIT SuperCloud", B), ("GPU node telemetry", N), ("TX-Gaia, 2021", N), ("240 jobs, 30-s steps", S)])
box(35, 210, 215, 120, [("Frontier HPC", B), ("Cooling loops + IT power", N), ("2023, 10-min steps", N), ("49,869 records", S)])
# modules
box(300, 65, 295, 120, [("M1  Workload Forecasting", B), ("LSTM / GRU / TCN", N), ("vs. Persistence, Ridge", N), ("GPU power, h = 1, 5, 10 min", S)])
box(300, 210, 295, 120, [("M2  Thermal Prediction", B), ("LSTM / GRU / TCN", N), ("vs. Persistence, Ridge", N), ("Return temp., h = 10, 30, 60 min", S)])
arrow("M250 125 H296"); arrow("M250 270 H296")
# framework
box(660, 95, 305, 165, [("Proposed Predictive", B), ("Cooling Framework", B), ("M1 load forecast as", N), ("input to M2", N), ("anticipated coolant temperature", S)], stroke=GREY, dash="7 5")
arrow("M595 125 H656", color=GREY, dash="6 4", mid="g")
arrow("M595 270 H625 V230 H656", color=GREY, dash="6 4", mid="g")
# future components
box(660, 300, 145, 100, [("M3", B), ("Anomaly", N), ("Detection", N)], stroke=LGREY, dash="3 4", color=GREY)
box(820, 300, 145, 100, [("M4", B), ("Safe Adaptive", N), ("Control", N)], stroke=LGREY, dash="3 4", color=GREY)
arrow("M732 260 V296", color=GREY, dash="6 4", mid="g")
arrow("M892 260 V296", color=GREY, dash="6 4", mid="g")
arrow("M805 350 H816", color=GREY, dash="6 4", mid="g")
text(812, 428, "future components", size=15, color=GREY, italic=True)
# IoT testbed
box(35, 420, 240, 105, [("Future IoT Testbed", B), ("closed-loop liquid", N), ("cooling bench", N)], stroke=GREY, dash="7 5")
box(330, 420, 265, 105, [("Fine-tuning and", B), ("external validation", B), ("of M1, M2 and the framework", S)], stroke=GREY, dash="7 5")
arrow("M275 472 H326", color=GREY, dash="6 4", mid="g")
arrow("M462 420 V354", color=GREY, dash="6 4", mid="g")

defs = f'''<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{INK}"/></marker><marker id="g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{GREY}"/></marker></defs>'''
svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="{W}" height="{H}" fill="#FFFFFF"/>{defs}' + "".join(out) + "</svg>"
open("fig_proposed_method.svg", "w").write(svg)
