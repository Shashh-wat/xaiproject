"""Builds report/Cross-Method_XAI_Plant_Disease_ICISAS.docx on the ICISAS IEEE
conference template (A4). Numbers come from the files under outputs/.

Run from the project root:
    python3 report/build_icisas.py            # draft: TODO markers allowed
    python3 report/build_icisas.py --final    # stops if a TODO marker is left
"""
import json, os, re, shutil, sys, zipfile
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from docx_lib import (COL_W, FULL_W, author_block, image_para, para, sect_para, table)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
FINAL = "--final" in sys.argv
TEMPLATE = os.path.expanduser("~/Downloads/ICISAS-IEEE conference-template-a4.docx")
OUT = "report/Cross-Method_XAI_Plant_Disease_ICISAS.docx"

# ------------------------------------------------------------------ data
models = ("mobilenet_v2", "resnet50")
rep = {m: json.load(open(f"outputs/eval/{m}_classification_report.json")) for m in models}
hist = {m: json.load(open(f"outputs/checkpoints/{m}_history.json")) for m in models}
rob = {m: pd.read_csv(f"outputs/robustness/{m}_perturbation_summary.csv") for m in models}
iou = pd.read_csv("outputs/comparison/iou_raw.csv")
iou_cls = pd.read_csv("outputs/comparison/iou_by_class.csv")
cv = json.load(open("outputs/correlate/analysis/mobilenet_v2_cross_validation.json"))
summ = json.load(open("outputs/correlate/analysis/mobilenet_v2_summary.json"))
enc_hist = json.load(open("outputs/correlate/checkpoints/encoder_mobilenet_v2_history.json"))
counts = json.load(open("report/class_counts.json"))
raw = summ["raw_all_images"]["pairs"]
cfg = cv["configs"]

def chk(name, value, expected, tol):
    if abs(value - expected) > tol:
        sys.exit(f"CHECK FAILED {name}: file says {value}, text says {expected}")

NICE = {
    "Pepper__bell___Bacterial_spot": "Bell pepper, bacterial spot", "Pepper__bell___healthy": "Bell pepper, healthy",
    "Potato___Early_blight": "Potato, early blight", "Potato___Late_blight": "Potato, late blight", "Potato___healthy": "Potato, healthy",
    "Tomato_Bacterial_spot": "Tomato, bacterial spot", "Tomato_Early_blight": "Tomato, early blight", "Tomato_Late_blight": "Tomato, late blight",
    "Tomato_Leaf_Mold": "Tomato, leaf mold", "Tomato_Septoria_leaf_spot": "Tomato, Septoria leaf spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "Tomato, two-spotted spider mite", "Tomato__Target_Spot": "Tomato, target spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "Tomato, yellow leaf curl virus", "Tomato__Tomato_mosaic_virus": "Tomato, mosaic virus",
    "Tomato_healthy": "Tomato, healthy",
}
acc = {m: rep[m]["accuracy"] for m in models}
f1 = {m: rep[m]["macro_f1"] for m in models}
n_test = int(rep["mobilenet_v2"]["macro avg"]["support"])
ci = {m: 1.96 * (acc[m] * (1 - acc[m]) / n_test) ** 0.5 for m in models}
chk("acc mobilenet", acc["mobilenet_v2"], 0.918, 5e-4); chk("acc resnet", acc["resnet50"], 0.889, 5e-4)
chk("n_images", sum(counts.values()), 20638, 0); chk("n_test", n_test, 3094, 0)
sup = [rep["mobilenet_v2"][k]["support"] for k in NICE]
rho = {m: spearmanr(sup, [rep[m][k]["recall"] for k in NICE]) for m in models}
chk("rho M", rho["mobilenet_v2"].correlation, -0.19, 0.005); chk("rho R", rho["resnet50"].correlation, -0.20, 0.005)
chk("iou mean", iou.iou.mean(), 0.435, 5e-4)
chk("raw gc-lime same", raw["gradcam->lime"]["mean_sim_same_image"], 0.231, 5e-4)
chk("raw top1", cv["raw_maps"]["top1_same_image"]["mean"], 0.192, 5e-4)
def rb(m, kind, sev, col): return float(rob[m][(rob[m].perturbation == kind) & (rob[m].severity == sev)][col].iloc[0])
cls_avg = sum(v["top1_same_class"] for v in raw.values()) / 6; chk("raw class avg", cls_avg, 0.114, 5e-4)
def mn(x): return f"{x:.2f}".replace("-", "−")
def pm(d, k): return f'{d[k]["mean"]:.3f} ± {d[k]["std"]:.3f}'

# new results (written by src/review/*). Missing file -> None.
def jload(p): return json.load(open(p)) if os.path.exists(p) else None
FT = jload("outputs/eval/mobilenet_v2_ft_classification_report.json")
FT_HIST = jload("outputs/checkpoints/mobilenet_v2_ft_history.json")
PD_ACC = jload("outputs/review/plantdoc_accuracy.json")
FT_R = jload("outputs/eval/resnet50_ft_classification_report.json")
FT_R_HIST = jload("outputs/checkpoints/resnet50_ft_history.json")
PD_R = jload("outputs/review/plantdoc_accuracy_resnet50.json")

# ------------------------------------------------------------------ package pieces
B = []                        # body xml
rels, media = [], []          # extra image relationships
def add(x): B.append(x)
def H1(t): add(para("Heading1", t))
def H2(t): add(para("Heading2", t))
def P(t): add(para("BodyText", t))
def TODO(t):
    if FINAL:
        sys.exit("TODO left in final build: " + t)
    P(f"<b>[[TODO: {t}]]</b>")

def FIG(path, caption, wide=False, width=None):
    rid = f"rIdImg{len(media) + 1}"
    name = f"image{len(media) + 1}.png"
    media.append((name, path)); rels.append((rid, name))
    w = width or (FULL_W if wide else COL_W)
    add(image_para(rid, path, w, len(media), caption[:60]))
    add(para("figurecaption", caption))

def wide(*items):
    """Full-width block: closes the 2-column section, then reopens it."""
    add(sect_para(2))
    for it in items: add(it)
    add(sect_para(1))

def TBL(title, widths, head, rows, note=None, **kw):
    out = [para("tablehead", title, ppr="<w:keepNext/>"), table(widths, head, rows, **kw)]
    if note:
        out.append(para("tablecopy", note, ppr='<w:spacing w:before="2pt" w:after="6pt"/>', size=14))
    return out

# ------------------------------------------------------------------ tables
t1 = [[NICE[k], f"{counts[k]:,}", f"{int(rep['mobilenet_v2'][k]['support'])}", f"{rep['mobilenet_v2'][k]['recall']:.2f}", f"{rep['resnet50'][k]['recall']:.2f}"] for k in NICE]
t1.append(["All 15 classes", f"{sum(counts.values()):,}", f"{n_test:,}", f"{rep['mobilenet_v2']['macro avg']['recall']:.2f}", f"{rep['resnet50']['macro avg']['recall']:.2f}"])
T1 = TBL("Images per class, test-set size, and per-class recall", [96, 30, 30, 44, 43],
         [["Class", "Images", "Test n", "MobileNetV2", "ResNet50"]], t1, hsize=14,
         note="Recall on the test split. Last row: macro-average recall. Class names are shortened from the folder names.",
         aligns=["start", "end", "end", "end", "end"], bold_rows=(15,))

def mrow(label, tp, total, hist_acc, a, c, rp, rr, rf):
    return [label, f"{tp:,} / {total:,}", f"{hist_acc:.3f}", f"{a:.3f} ± {c:.3f}", f"{rp:.3f}", f"{rr:.3f}", f"{rf:.3f}"]
rows2 = []
for m, label, tp, tot in (("mobilenet_v2", "MobileNetV2, frozen", 19215, 2243087), ("resnet50", "ResNet50, frozen", 30735, 23538767)):
    r = rep[m]["macro avg"]
    rows2.append(mrow(label, tp, tot, max(hist[m]["val_acc"]), acc[m], ci[m], r["precision"], r["recall"], f1[m]))
if FT:
    a = FT["accuracy"]; c = 1.96 * (a * (1 - a) / n_test) ** 0.5; r = FT["macro avg"]
    ntr, nall = 1818831, 2243087   # counted with build_model('mobilenet_v2', 15, unfreeze_last_n=6)
    rows2.append(mrow("MobileNetV2, last 6 blocks fine-tuned", ntr, nall, max(FT_HIST["val_acc"]), a, c, r["precision"], r["recall"], FT["macro_f1"]))
if FT_R:
    a = FT_R["accuracy"]; c = 1.96 * (a * (1 - a) / n_test) ** 0.5; r = FT_R["macro avg"]
    rows2.append(mrow("ResNet50, layer3 and layer4 fine-tuned", 22093839, 23538767, max(FT_R_HIST["val_acc"]), a, c, r["precision"], r["recall"], FT_R["macro_f1"]))   # counted with build_model('resnet50', 15, unfreeze_last_n=2)
T2 = TBL("Classification results on the test split (3,094 images)", [130, 84, 44, 70, 52, 62, 62],
         [["Model", "Trainable / all parameters", "Best val. acc.", "Test acc. (95% CI)", "Macro precision", "Macro recall", "Macro F1"]], rows2,
         note="Frozen: 3 epochs, linear layer only. Fine-tuned: 5 epochs, MobileNetV2 last 6 blocks, ResNet50 layer3 and layer4. The interval is the binomial 95% interval for accuracy on 3,094 test images.",
         aligns=["start"] + ["end"] * 6)

rows3 = []
for kind, sevs, label in (("blur", (0.2, 0.4, 0.6, 0.8, 1.0), "Blur"), ("noise", (0.05, 0.1, 0.2, 0.3), "Noise"),
                          ("occlusion", (0.1, 0.2, 0.3, 0.4), "Occlusion"), ("brightness", (-0.6, -0.3, 0.3, 0.6), "Brightness")):
    for s in sevs:
        rows3.append([label, mn(s) if s < 0 else f"{s:g}", f"{rb('mobilenet_v2', kind, s, 'flip_rate'):.2f}", f"{rb('resnet50', kind, s, 'flip_rate'):.2f}",
                      f"{rb('mobilenet_v2', kind, s, 'mean_iou'):.2f}", f"{rb('resnet50', kind, s, 'mean_iou'):.2f}"])
half = 9
rows3w = [rows3[i] + (rows3[i + half] if i + half < len(rows3) else ["", "", "", "", "", ""]) for i in range(half)]
T3 = TBL("Effect of image changes (20 test images per network)", [40, 32, 45, 45, 45, 45] * 2,
         [["Change", "Strength", ("Prediction changed", 2), ("IoU with unchanged", 2)] * 2,
          ["", "", "MobileNetV2", "ResNet50", "MobileNetV2", "ResNet50"] * 2], rows3w,
         note="Strength 0 is the unchanged image (0 changed, IoU 1). IoU is between the Grad-CAM map of the unchanged and changed image.",
         aligns=["start", "end", "end", "end", "end", "end"] * 2, hsize=13)

P_ = {"gradcam->shap": "Grad-CAM → SHAP", "shap->gradcam": "SHAP → Grad-CAM", "gradcam->lime": "Grad-CAM → LIME",
      "lime->gradcam": "LIME → Grad-CAM", "shap->lime": "SHAP → LIME", "lime->shap": "LIME → SHAP"}
rows4 = [[P_[k], f"{raw[k]['mean_sim_same_image']:.3f}", f"{raw[k]['mean_sim_other_image']:.3f}", f"{raw[k]['top1_same_image']:.3f}",
          f"{raw[k]['top3_same_image']:.3f}", f"{raw[k]['top1_same_class']:.3f}"] for k in P_]
r0 = raw["gradcam->lime"]
rows4.append(["Chance", "", "", f"{r0['chance_top1_same_image']:.3f}", f"{r0['chance_top3_same_image']:.3f}", f"{r0['chance_top1_same_class']:.3f}"])
T4 = TBL("Plain correlation of the maps, all 60 images, no training", [82, 32, 32, 32, 32, 33],
         [["Query → target", "Same image", "Other images", "Top-1 same image", "Top-3 same image", "Top-1 same class"]], rows4,
         note="First two columns: Pearson correlation, mean over the 60 images and over all pairs of different images. Top-k: the nearest target maps among 60.",
         aligns=["start"] + ["end"] * 5)

cfg_names = {"label=class,epochs=30": "Class label, 30 epochs", "label=class,epochs=100": "Class label, 100 epochs", "label=class,epochs=300": "Class label, 300 epochs",
             "label=image,epochs=30": "Image label, 30 epochs", "label=image,epochs=100": "Image label, 100 epochs", "label=image,epochs=300": "Image label, 300 epochs"}
rows5 = [[cfg_names[k], pm(cfg[k], "top1_same_image"), pm(cfg[k], "top3_same_image"), pm(cfg[k], "top1_same_class")] for k in cfg_names]
rows5.append(["Untrained encoder", pm(cv["untrained_encoder"], "top1_same_image"), pm(cv["untrained_encoder"], "top3_same_image"), pm(cv["untrained_encoder"], "top1_same_class")])
rows5.append(["Plain correlation", pm(cv["raw_maps"], "top1_same_image"), pm(cv["raw_maps"], "top3_same_image"), pm(cv["raw_maps"], "top1_same_class")])
rows5.append(["Chance", "0.083", "0.250", "0.147"])
T5 = TBL("Held-out matching of explanation maps, 5-fold cross-validation", [86, 52, 52, 53],
         [["Embedding", "Top-1 same image", "Top-3 same image", "Top-1 same class"]], rows5,
         note="Mean ± standard deviation over the 5 folds. Each fold holds out 12 images. Averaged over the six query → target pairs.",
         aligns=["start", "end", "end", "end"], bold_rows=(7,))

# ------------------------------------------------------------------ text
ABSTRACT = "Abstract—TODO_ABSTRACT"
KEYWORDS = "Keywords—explainable AI, Grad-CAM, Score-CAM, Eigen-CAM, SHAP, LIME, plant disease classification, Siamese network, supervised contrastive learning"

exec(open("report/icisas_text.py", encoding="utf8").read())

# ------------------------------------------------------------------ assemble
head_xml = (para("papertitle", "Cross-Method Consistency and Reliability Assessment of Visual Explanations for Plant Disease Detection",
                 ppr='<w:spacing w:before="5pt" w:after="5pt"/>', size=40)
            + sect_para(1, first=True, top=27.0))
AUTH = [("Shashwat Singh",), ("Poornima S",), ("Sujatha M",), ("Thanikachalam",)]
aff = ["School of Computer Science and Engineering", "Vellore Institute of Technology", "Chennai, India"]
def pair(a, b):
    return author_block(a, aff) + author_block(b, aff, col_break=True) + sect_para(2, top=22.5)
authors_xml = pair("Shashwat Singh", "Poornima S") + pair("Sujatha M", "Thanikachalam")
# table numbers follow the order on the page; [[T:key]] in the text becomes "Table <roman>"
CAPKEY = [("Images per class", "per_class"), ("Classification results", "cls"), ("Effect of image changes", "changes"),
          ("Mean IoU with the unchanged", "stab"), ("Plain correlation of the maps", "corr"), ("Held-out matching", "enc"),
          ("Grad-CAM and Eigen-CAM maps", "all"), ("All pairs of five", "agree3")]
def roman(n):
    out = ""
    for v, r in ((10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):
        while n >= v: out += r; n -= v
    return out
TNUM, k = {}, 0
for x in B:
    if 'w:val="tablehead"' in x:
        cap = re.search(r"<w:t[^>]*>([^<]*)</w:t>", x).group(1)
        key = next(kk for c, kk in CAPKEY if cap.startswith(c))
        k += 1; TNUM[key] = roman(k)
B = [re.sub(r"\[\[T:(\w+)\]\]", lambda m: "Table " + TNUM[m.group(1)], x) for x in B]
print("table order:", TNUM)
# IEEE: number references in order of first citation. Citations are single numbers in brackets, such as [3].
_cite = re.compile(r"\[(\d{1,2})\]")
_is_ref = lambda x: 'w:val="references"' in x
_order = []
for x in B:
    if _is_ref(x): continue
    for m in _cite.finditer(x):
        n = int(m.group(1))
        if n not in _order: _order.append(n)
_ref_items = [x for x in B if _is_ref(x)]
assert sorted(_order) == list(range(1, len(_ref_items) + 1)), ("citations and reference list do not match", sorted(_order), len(_ref_items))
_new = {old: k + 1 for k, old in enumerate(_order)}
B = [x if _is_ref(x) else _cite.sub(lambda m: f"[{_new[int(m.group(1))]}]", x) for x in B]
_slots = [i for i, x in enumerate(B) if _is_ref(x)]
for slot, old in zip(_slots, _order):
    B[slot] = _ref_items[old - 1]
print("reference numbers (old -> new):", {o: n for o, n in _new.items() if o != n})
body = "".join(B)

tpl = zipfile.ZipFile(TEMPLATE)
d = tpl.read("word/document.xml").decode("utf8")
root_open = d[d.find("<w:document"):d.find("<w:body>")]
final_sect = ('<w:sectPr><w:type w:val="continuous"/><w:pgSz w:w="595.30pt" w:h="841.90pt" w:code="9"/>'
              '<w:pgMar w:top="54pt" w:right="45.35pt" w:bottom="72pt" w:left="45.35pt" w:header="36pt" w:footer="36pt" w:gutter="0pt"/>'
              '<w:cols w:num="2" w:space="18pt"/><w:docGrid w:linePitch="360"/></w:sectPr>')
doc_xml = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n' + root_open + "<w:body>" + head_xml + authors_xml + body + final_sect + "</w:body></w:document>")
if FINAL and "TODO" in doc_xml:
    sys.exit("TODO left in final build")

relx = tpl.read("word/_rels/document.xml.rels").decode("utf8")
add_rels = "".join(f'<Relationship Id="{rid}" Type="http://purl.oclc.org/ooxml/officeDocument/relationships/image" Target="media/{n}"/>' for rid, n in rels)
relx = relx.replace("</Relationships>", add_rels + "</Relationships>")
ct = tpl.read("[Content_Types].xml").decode("utf8")
if 'Extension="png"' not in ct:
    ct = ct.replace('<Default Extension="xml"', '<Default Extension="png" ContentType="image/png"/><Default Extension="xml"')

with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for item in tpl.infolist():
        if item.filename.endswith("/"):
            continue
        data = tpl.read(item.filename)
        if item.filename == "word/document.xml": data = doc_xml.encode("utf8")
        elif item.filename == "word/_rels/document.xml.rels": data = relx.encode("utf8")
        elif item.filename == "[Content_Types].xml": data = ct.encode("utf8")
        z.writestr(item.filename, data)
    for n, p in media:
        z.write(p, f"word/media/{n}")
print("wrote", OUT, "| images:", len(media), "| TODO markers:", doc_xml.count("TODO"))
