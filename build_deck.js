// Builds presentation.pptx. Numbers on the older slides are copied from docs/RUN_LOG.md
// and docs/12_linking_xai_methods.md (which name their source files). Numbers on the
// slides added after the reviews are read from the files under outputs/ when this runs.
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5

// Colours and fonts taken from the ICISAS 2026 PPT template (header green, gold headings, Arial text).
const FOREST = "27562A", DARK = "27562A", MOSS = "8DBE3C", TERRA = "B08400", GOLD = "C19609";
const INK = "222222", MUTED = "595959", TINT = "EEF4E4", WHITE = "FFFFFF";
const HEAD = "Arial", BODY = "Arial";
const BG = { open: __dirname + "/deck_assets/icisas_opening.jpg", title: __dirname + "/deck_assets/icisas_title.jpg", content: __dirname + "/deck_assets/icisas_content.jpg" };
// The template's content slide has a 1.35 in green header and a logo footer from 6.55 in, so the
// content area is y 1.45 to 6.45. Content written for a taller area is mapped into it here.
const K = 3.95 / 5.3, TOP = 2.5, FS = 0.86;
const mapY = y => (y < 1.5 ? y : TOP + (y - 1.7) * K);
const FIG = __dirname + "/docs/figures/";

// ---- data read from outputs/ (written by src/review/*.py and src/evaluate.py)
const readJSON = p => (fs.existsSync(__dirname + "/" + p) ? JSON.parse(fs.readFileSync(__dirname + "/" + p)) : null);
function readCSV(p) {
  const f = __dirname + "/" + p;
  if (!fs.existsSync(f)) return null;
  const [h, ...rows] = fs.readFileSync(f, "utf8").trim().split("\n").map(l => l.split(","));
  return rows.map(r => Object.fromEntries(h.map((k, i) => [k, isNaN(+r[i]) ? r[i] : +r[i]])));
}
const MILD = [["blur", 0.2], ["noise", 0.05], ["occlusion", 0.1], ["brightness", 0.3], ["brightness", -0.3]];
const STRONG = [["blur", 1.0], ["noise", 0.3], ["occlusion", 0.4], ["brightness", 0.6], ["brightness", -0.6]];
function stabilityMean(tag, method, set, col) {
  const d = readCSV(`outputs/review/stability_mobilenet_v2${tag}_${method}.csv`);
  if (!d) return null;
  const v = set.map(([k, sv]) => d.find(r => r.perturbation === k && Math.abs(r.severity - sv) < 1e-9)[col]);
  return v.reduce((a, b) => a + b, 0) / v.length;
}
function stabMean(model, tag, method, set, col) {
  const d = readCSV(`outputs/review/stability_${model}${tag}_${method}.csv`);
  if (!d) return null;
  const v = set.map(([k, sv]) => d.find(r => r.perturbation === k && Math.abs(r.severity - sv) < 1e-9)[col]);
  return v.reduce((a, b) => a + b, 0) / v.length;
}
const A300 = readJSON("outputs/review/agreement_pv300.json");
const ACC = m => readJSON(`outputs/eval/${m}_classification_report.json`).accuracy;
const missing = [];
const need = (name, v) => { if (v === null || v === undefined) missing.push(name); return v; };

function titled(title, subtitle) {
  const s = pres.addSlide();
  s.background = { path: BG.content };
  s.addText(title, { x: 0.6, y: 1.42, w: 12.1, h: 0.6, fontFace: HEAD, fontSize: 28, bold: true, color: GOLD, margin: 0, valign: "middle" });
  if (subtitle) s.addText(subtitle, { x: 0.6, y: 2.0, w: 12.1, h: 0.36, fontFace: BODY, fontSize: 14, color: MUTED, margin: 0 });
  for (const m of ["addText", "addChart", "addImage", "addShape", "addTable"]) {
    const orig = s[m].bind(s);
    s[m] = (...a) => {
      const o = a[a.length - 1];
      if (o && typeof o === "object" && !Array.isArray(o) && typeof o.y === "number" && !o._m && o.y >= 1.5) {
        o._m = true; o.y = mapY(o.y);
        if (typeof o.h === "number") o.h *= K;
        if (m === "addImage" && typeof o.w === "number") o.w *= K; // keep the picture's shape
        if (typeof o.fontSize === "number") o.fontSize = Math.max(11, Math.round(o.fontSize * FS * 2) / 2);
        if (typeof o.rowH === "number") o.rowH *= K;
      }
      return orig(...a);
    };
  }
  return s;
}
function bullets(s, items, opt) {
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 10 } })),
    Object.assign({ fontFace: BODY, fontSize: 18, color: INK, valign: "top", margin: 0 }, opt));
}
function callout(s, x, y, w, big, small, color) {
  s.addShape("roundRect", { x, y, w, h: 1.35, rectRadius: 0.08, fill: { color: color || FOREST }, line: { type: "none" } });
  s.addText(big, { x, y: y + 0.1, w, h: 0.75, align: "center", fontFace: HEAD, fontSize: 30, bold: true, color: WHITE, margin: 0 });
  s.addText(small, { x: x + 0.1, y: y + 0.82, w: w - 0.2, h: 0.45, align: "center", fontFace: BODY, fontSize: 13, color: "F1F5EE", margin: 0 });
}
function note(s, text) { s.addNotes(text); }

// 0 ---------------------------------------------------------------- opening splash (template slide 1)
{
  const s = pres.addSlide(); s.background = { path: BG.open };
  note(s, "Conference opening slide from the ICISAS 2026 template.");
}

// 1 ---------------------------------------------------------------- title (template slide 2)
{
  const s = pres.addSlide(); s.background = { path: BG.title };
  s.addText("Cross-Method Consistency and Reliability Assessment of Visual Explanations for Plant Disease Detection", { x: 0.61, y: 2.55, w: 11.6, h: 1.9, fontFace: HEAD, fontSize: 32, bold: true, color: WHITE, margin: 0, valign: "top" });
  s.addText("By: Shashwat Singh, Poornima S, Sujatha M, Thanikachalam", { x: 0.61, y: 4.7, w: 11.6, h: 0.5, fontFace: BODY, fontSize: 20, bold: true, color: "E8E8E8", margin: 0 });
  s.addText("School of Computer Science and Engineering, Vellore Institute of Technology, Chennai, India", { x: 0.61, y: 5.25, w: 11.6, h: 0.45, fontFace: BODY, fontSize: 16, color: "E8E8E8", margin: 0 });
  note(s, "One line: we classify crop leaf diseases, explain the predictions with several methods, and tested whether the explanations agree and can be linked.");
}

// 2 ----------------------------------------------------- problem, objectives
{
  const s = titled("Problem and objectives");
  s.addShape("rect", { x: 0.6, y: 1.5, w: 5.6, h: 5.2, fill: { color: TINT }, line: { type: "none" } });
  s.addText("The problem", { x: 0.9, y: 1.7, w: 5, h: 0.4, fontFace: BODY, fontSize: 14, bold: true, color: TERRA, margin: 0 });
  s.addText("A CNN that labels a leaf as diseased gives no reason for its answer. Explanation methods give a reason, but each one answers in a different form: a heat map, a value per pixel, a weight per superpixel. It is not clear how far they agree.",
    { x: 0.9, y: 2.15, w: 5.0, h: 3.6, fontFace: BODY, fontSize: 19, color: INK, valign: "top", margin: 0 });
  s.addText("Objectives", { x: 6.7, y: 1.55, w: 6, h: 0.4, fontFace: BODY, fontSize: 14, bold: true, color: TERRA, margin: 0 });
  bullets(s, [
    "Classify crop leaf diseases with two CNNs: MobileNetV2 and ResNet50",
    "Explain each prediction with Grad-CAM, SHAP and LIME",
    "Check that the explanations hold up: a sanity check and image changes",
    "Link the three kinds of explanation to each other",
    "Test what changes with fine-tuning, with Score-CAM and Eigen-CAM, and on field photographs",
  ], { x: 6.7, y: 2.05, w: 6.0, h: 4.6, fontSize: 20 });
  note(s, "The last objective came from the instructor: the explanations from SHAP, LIME and Grad-CAM need to be correlated. We suggested a Siamese / SupCon approach.");
}

// 3 ------------------------------------------------------------------ data
{
  const s = titled("Dataset: PlantVillage, Kaggle copy", "Pepper, Potato and Tomato leaves, lab photos on plain backgrounds");
  const counts = JSON.parse(fs.readFileSync(__dirname + "/report/class_counts.json"));
  const names = Object.keys(counts).sort((a, b) => counts[b] - counts[a]);
  const label = n => n.replace(/__+/g, "_").replace("Tomato_Spider_mites_Two_spotted_spider_mite", "Tomato_Spider_mites").replace("Tomato_Tomato_", "Tomato_").replace("Pepper_bell_", "Pepper_");
  s.addChart(pres.charts.BAR, [{ name: "Images", labels: names.map(label), values: names.map(n => counts[n]) }], {
    x: 0.5, y: 1.7, w: 7.9, h: 5.3, barDir: "bar", chartColors: [FOREST],
    catAxisOrientation: "maxMin", catAxisLabelFontSize: 10, catAxisLabelColor: MUTED, valAxisLabelFontSize: 10, valAxisLabelColor: MUTED,
    valGridLine: { color: "E2E8DC", size: 1 }, catGridLine: { style: "none" }, showLegend: false,
    showValue: true, dataLabelFontSize: 9, dataLabelPosition: "outEnd", dataLabelColor: INK,
  });
  callout(s, 8.9, 1.8, 3.9, "20,638", "images in 15 classes");
  callout(s, 8.9, 3.35, 3.9, "21 times", "largest class (3,208) vs smallest (152)", TERRA);
  s.addText("Split 70 / 15 / 15: 14,447 train, 3,097 validation, 3,094 test", { x: 8.9, y: 4.95, w: 3.9, h: 0.9, fontFace: BODY, fontSize: 15, color: INK, margin: 0 });
  note(s, "We first assumed the 38-class, 54,000-image version. This Kaggle copy has 15 classes and 20,638 images. Docs 02 and RUN_LOG record the correction.");
}

// 4 ---------------------------------------------------------------- approach
{
  const s = titled("Approach", "One CNN prediction, three explanations, one common form");
  const box = (x, y, w, h, t, sub, fill, ink) => {
    s.addShape("roundRect", { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { type: "none" } });
    s.addText(t, { x, y: y + 0.12, w, h: 0.45, align: "center", fontFace: BODY, fontSize: 16, bold: true, color: ink, margin: 0 });
    if (sub) s.addText(sub, { x: x + 0.1, y: y + 0.55, w: w - 0.2, h: h - 0.6, align: "center", fontFace: BODY, fontSize: 12, color: ink, margin: 0 });
  };
  box(0.6, 2.9, 2.0, 1.4, "Leaf image", "224 × 224", FOREST, WHITE);
  box(3.1, 2.9, 2.5, 1.4, "CNN", "MobileNetV2 or ResNet50\nfrozen (also fine-tuned)", FOREST, WHITE);
  box(6.1, 2.0, 2.6, 1.0, "Grad-CAM", "smooth heat map", MOSS, INK);
  box(6.1, 3.3, 2.6, 1.0, "SHAP", "value per pixel", MOSS, INK);
  box(6.1, 4.6, 2.6, 1.0, "LIME", "weight per superpixel", MOSS, INK);
  box(9.2, 2.9, 3.5, 1.4, "64 × 64 map", "evidence for the predicted class, one per method", TERRA, WHITE);
  for (const [x, y] of [[2.6, 3.45], [5.6, 3.45], [8.7, 3.45]]) s.addText("→", { x, y, w: 0.5, h: 0.7, align: "center", fontFace: BODY, fontSize: 24, bold: true, color: MUTED, margin: 0 });
  s.addText("Then two ways to compare the maps: Pearson correlation, and a trained Siamese encoder (SupCon loss). Score-CAM and Eigen-CAM are compared with Grad-CAM.", { x: 0.6, y: 5.9, w: 12.1, h: 0.9, fontFace: BODY, fontSize: 18, color: INK, margin: 0, valign: "top" });
  note(s, "All three maps are for the class the CNN predicted, and all three keep only evidence for that class, so they mean the same thing.");
}

// 5 ------------------------------------------------------------ classifiers
{
  const s = titled("Classifiers: up to 98.8% test accuracy", "ImageNet weights. Backbone frozen (3 epochs), or last blocks fine-tuned (5 epochs)");
  const hdr = t => ({ text: t, options: { bold: true, color: WHITE, fill: { color: FOREST }, align: "center" } });
  const c = (t, o) => ({ text: t, options: Object.assign({ align: "center" }, o) });
  const rep = m => readJSON(`outputs/eval/${m}_classification_report.json`);
  const hist = m => readJSON(`outputs/checkpoints/${m}_history.json`);
  const row = (label, m) => [c(label, { bold: true, align: "left" }), c(Math.max(...hist(m).val_acc).toFixed(3)), c(rep(m).accuracy.toFixed(3)), c(rep(m).macro_f1.toFixed(3))];
  s.addTable([
    [hdr("Model"), hdr("Best validation accuracy"), hdr("Test accuracy"), hdr("Test macro-F1")],
    row("MobileNetV2, frozen", "mobilenet_v2"),
    row("ResNet50, frozen", "resnet50"),
    row("MobileNetV2, last 6 blocks fine-tuned", "mobilenet_v2_ft"),
    row("ResNet50, layer3 and layer4 fine-tuned", "resnet50_ft"),
  ], { x: 0.6, y: 1.75, w: 12.1, colW: [5.0, 2.7, 2.2, 2.2], fontFace: BODY, fontSize: 17, color: INK, rowH: 0.5, border: { type: "solid", color: "DFE5DC", pt: 1 } });
  bullets(s, [
    "Fine-tuning lifts MobileNetV2 from 0.918 to 0.983 and ResNet50 from 0.889 to 0.988, with no sign of overfitting",
    "Frozen backbones came first: the aim was to measure explanations, and everything ran on one laptop",
    "The frozen ResNet50 was still improving (validation 0.808, 0.869, 0.893), so its gap to MobileNetV2 came from a short run",
    "Recall is high for most classes; class size and recall are not clearly linked (Spearman -0.19 and -0.20)",
  ], { x: 0.6, y: 4.5, w: 12.1, h: 2.7, fontSize: 16 });
  note(s, "Sources: outputs/eval classification reports and outputs/checkpoints histories. Fine-tuned run: last 6 of 19 MobileNetV2 feature blocks, learning rate 1e-4 for the blocks and 1e-3 for the linear layer, 5 epochs. Validation accuracy was flat from epoch 2, so we did not train longer.");
}

// 5b ------------------------------------------------ field photographs
{
  const pd = readJSON("outputs/review/plantdoc_accuracy.json");
  const s = titled("Field photographs: results on 1,407 real images", `PlantDoc: ${pd.n_images.toLocaleString("en-US")} web photographs of 13 matching classes, none used for training`);
  const pdr = readJSON("outputs/review/plantdoc_accuracy_resnet50.json");
  const cats = ["PlantVillage test", "PlantDoc photographs"];
  s.addChart(pres.charts.BAR, [
    { name: "MobileNetV2, frozen", labels: cats, values: [ACC("mobilenet_v2"), pd.accuracy_frozen] },
    { name: "MobileNetV2, fine-tuned", labels: cats, values: [ACC("mobilenet_v2_ft"), pd.accuracy_ft] },
    { name: "ResNet50, frozen", labels: cats, values: [ACC("resnet50"), need("resnet50 plantdoc", pdr) ? pdr.accuracy_frozen : 0] },
    { name: "ResNet50, fine-tuned", labels: cats, values: [ACC("resnet50_ft"), pdr ? pdr.accuracy_ft : 0] },
  ], {
    x: 0.5, y: 1.8, w: 7.6, h: 4.8, barDir: "col", barGrouping: "clustered", chartColors: [FOREST, MOSS, TERRA, "9AA79B"],
    showTitle: true, title: "Test accuracy", titleFontSize: 14, titleColor: INK,
    catAxisLabelFontSize: 12, catAxisLabelColor: MUTED, valAxisLabelFontSize: 10, valAxisLabelColor: MUTED, valAxisMaxVal: 1.1,
    valGridLine: { color: "E2E8DC", size: 1 }, catGridLine: { style: "none" }, showLegend: true, legendPos: "b", legendFontSize: 11,
    showValue: true, dataLabelFontSize: 10, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
  });
  const big = Math.max(...Object.values(pd.per_class_n)) / pd.n_images;
  bullets(s, [
    "All four networks were tested on real photographs none of them saw in training: accuracy 0.18 to 0.25",
    `The largest class is ${(big * 100).toFixed(1)}% of the images. The networks do not answer one class: the most common answer is 52% for the frozen MobileNetV2`,
    "The drop is about as large as in earlier work (99.35% to 31.4%)",
    "Fine-tuning helped ResNet50 a little (0.234 to 0.251); MobileNetV2 went from 0.205 to 0.178",
    "Class matching was checked on sample images only; the 2 spider mite images are collages",
  ], { x: 8.3, y: 1.9, w: 4.6, h: 4.9, fontSize: 15 });
  note(s, "Source: outputs/review/plantdoc_accuracy.json, made by src/review/eval_plantdoc.py. We took PlantDoc's bell pepper leaf spot to be our bell pepper bacterial spot; not verified.");
}

// 5c ----------------------------------- agreement on every image
{
  const names = [["pvall_base", "PlantVillage, frozen"], ["pvall_ft", "PlantVillage, fine-tuned"], ["pdall_base", "PlantDoc, frozen"], ["pdall_ft", "PlantDoc, fine-tuned"]];
  const ag = Object.fromEntries(names.map(([n]) => [n, need("agreement " + n, readJSON(`outputs/review/agreement_${n}.json`))]));
  const s = titled("Grad-CAM and Eigen-CAM checked on every image", "Pearson correlation of the two maps: 3,094 PlantVillage test images and 1,407 PlantDoc photographs");
  const g = n => (ag[n] ? ag[n].pairs["gradcam-eigencam"] : { pearson_same_image: 0, pearson_other_images: 0 });
  s.addChart(pres.charts.BAR, [
    { name: "Same image", labels: names.map(x => x[1]), values: names.map(([n]) => g(n).pearson_same_image) },
    { name: "Different images", labels: names.map(x => x[1]), values: names.map(([n]) => g(n).pearson_other_images) },
  ], {
    x: 0.5, y: 1.8, w: 7.8, h: 4.8, barDir: "col", barGrouping: "clustered", chartColors: [FOREST, "B8C4B3"],
    catAxisLabelFontSize: 11, catAxisLabelColor: MUTED, valAxisLabelFontSize: 10, valAxisLabelColor: MUTED, valAxisMaxVal: 1,
    valGridLine: { color: "E2E8DC", size: 1 }, catGridLine: { style: "none" }, showLegend: true, legendPos: "b", legendFontSize: 12,
    showValue: true, dataLabelFontSize: 11, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
  });
  const gap = n => g(n).pearson_same_image - g(n).pearson_other_images;
  bullets(s, [
    `On PlantVillage the two maps agree more after fine-tuning: ${g("pvall_base").pearson_same_image.toFixed(2)} to ${g("pvall_ft").pearson_same_image.toFixed(2)} (3,094 images)`,
    `On PlantDoc fine-tuning also brings them closer: ${g("pdall_base").pearson_same_image.toFixed(2)} to ${g("pdall_ft").pearson_same_image.toFixed(2)} (1,407 photographs)`,
    `The image-specific part (same minus different) is about the same on PlantDoc and PlantVillage for the fine-tuned network (${gap("pdall_ft").toFixed(2)} and ${gap("pvall_ft").toFixed(2)})`,
    "The networks are right for 18% to 20% of PlantDoc images, so the photographs cannot be separated from wrong predictions here",
  ], { x: 8.6, y: 1.9, w: 4.3, h: 4.9, fontSize: 15 });
  note(s, "Source: outputs/review/agreement_{pvall,pdall}_{base,ft}.json, made by src/review/cam_agreement.py. Grad-CAM and Eigen-CAM only: SHAP and LIME are too slow for every image (about 18 s per image on this laptop). Eigen-CAM does not depend on the class.");
}

// 6 ----------------------------------------------------- explanations, IoU
{
  const s = titled("Grad-CAM on both models", "Same leaf, same prediction (Potato late blight), overlap of the two heat maps: IoU 0.67");
  s.addImage({ path: FIG + "gradcam_two_models_example.png", x: 0.6, y: 1.8, w: 8.1, h: 2.7 });
  callout(s, 9.2, 1.8, 3.5, "0.435", "mean IoU, 75 test images (median 0.452)");
  bullets(s, [
    "Both models correct (67 images): mean IoU 0.456",
    "At least one model wrong (8 images): mean IoU 0.259. Only 8 images, so a hint, not a result",
    "SHAP and LIME maps were built for MobileNetV2 only",
  ], { x: 0.6, y: 4.9, w: 12.1, h: 1.9, fontSize: 18 });
  note(s, "IoU is the overlap of the top 25% of each heat map. Source: outputs/comparison/iou_raw.csv.");
}

// 7 ----------------------------------------------------------- robustness
{
  const s = titled("How stable are the explanations?", "Four image changes at the mildest strength, 20 test images per model");
  s.addChart(pres.charts.BAR, [
    { name: "MobileNetV2", labels: ["Blur 0.2", "Noise 0.05", "Occlusion 0.1", "Brightness +0.3"], values: [0.10, 0.25, 0.10, 0.15] },
    { name: "ResNet50", labels: ["Blur 0.2", "Noise 0.05", "Occlusion 0.1", "Brightness +0.3"], values: [0.05, 0.30, 0.30, 0.15] },
  ], {
    x: 0.5, y: 1.8, w: 7.4, h: 4.6, barDir: "col", barGrouping: "clustered", chartColors: [FOREST, TERRA],
    showTitle: true, title: "Share of predictions that change", titleFontSize: 14, titleColor: INK,
    catAxisLabelFontSize: 11, catAxisLabelColor: MUTED, valAxisLabelFontSize: 10, valAxisLabelColor: MUTED, valAxisMaxVal: 0.4,
    valGridLine: { color: "E2E8DC", size: 1 }, catGridLine: { style: "none" }, showLegend: true, legendPos: "b", legendFontSize: 12,
    showValue: true, dataLabelFontSize: 10, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
  });
  bullets(s, [
    "Grad-CAM keeps an IoU of about 0.5 with the unchanged image at these mildest strengths, and 0.07 to 0.25 at the strongest",
    "Sanity check (1 image, MobileNetV2): the map already differs from the trained one after randomizing the last 20% of layers, as it should",
    "With 20 images, rates move in steps of 0.05",
  ], { x: 8.2, y: 1.9, w: 4.6, h: 4.8, fontSize: 16 });
  note(s, "Sources: outputs/robustness/*_perturbation_summary.csv, sanity_checks output. The explanation changes before the prediction does.");
}

// 7b -------------------------------------------- Score-CAM, Eigen-CAM stability
{
  const s = titled("Fine-tuning steadies the explanations", "Mean IoU with the unchanged image, 20 test images, averaged over five changes");
  const METH = [["gradcam", "Grad-CAM"], ["eigencam", "Eigen-CAM"], ["scorecam", "Score-CAM"]];
  const val = (tag, set, col) => METH.map(([m]) => need(`stability ${tag || "frozen"} ${m}`, stabilityMean(tag, m, set, col)) || 0);
  const chart = (x, tag, title) => s.addChart(pres.charts.BAR, [
    { name: "Mildest strengths", labels: METH.map(m => m[1]), values: val(tag, MILD, "mean_iou") },
    { name: "Strongest strengths", labels: METH.map(m => m[1]), values: val(tag, STRONG, "mean_iou") },
  ], {
    x, y: 1.9, w: 6.0, h: 3.7, barDir: "col", barGrouping: "clustered", chartColors: [FOREST, TERRA],
    showTitle: true, title, titleFontSize: 14, titleColor: INK,
    catAxisLabelFontSize: 12, catAxisLabelColor: MUTED, valAxisLabelFontSize: 10, valAxisLabelColor: MUTED, valAxisMaxVal: 1,
    valGridLine: { color: "E2E8DC", size: 1 }, catGridLine: { style: "none" }, showLegend: true, legendPos: "b", legendFontSize: 12,
    showValue: true, dataLabelFontSize: 11, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
  });
  chart(0.5, "", "MobileNetV2, frozen");
  chart(6.8, "_ft", "MobileNetV2, fine-tuned");
  bullets(s, [
    `Fine-tuning raises Grad-CAM's IoU with the unchanged image at the mildest strengths: MobileNetV2 ${stabMean("mobilenet_v2", "", "gradcam", MILD, "mean_iou").toFixed(2)} to ${stabMean("mobilenet_v2", "_ft", "gradcam", MILD, "mean_iou").toFixed(2)}, ResNet50 ${stabMean("resnet50", "", "gradcam", MILD, "mean_iou").toFixed(2)} to ${stabMean("resnet50", "_ft", "gradcam", MILD, "mean_iou").toFixed(2)}`,
    "On the frozen network, Score-CAM and Eigen-CAM maps move less than Grad-CAM",
    "Score-CAM costs about 15 times more per image (4.5 s against 0.3 s). 20 images, one run: differences may be chance",
  ], { x: 0.6, y: 5.75, w: 12.1, h: 1.5, fontSize: 15 });
  note(s, "Sources: outputs/review/stability_mobilenet_v2*_<method>.csv, made by src/review/cam_stability.py. Same 20 images and changes as the Grad-CAM run; noise is seeded here, so Grad-CAM noise values differ slightly from the earlier run.");
}

// 8 --------------------------------------------------------- linking: idea
{
  const s = titled("Linking the three explanations", "The question, and how we tested it");
  s.addShape("rect", { x: 0.6, y: 1.8, w: 12.1, h: 1.1, fill: { color: TINT }, line: { type: "none" } });
  s.addText("Take the three explanations of one prediction and tie them to each other, so that what one method shows can be carried over to the others.", { x: 0.9, y: 1.8, w: 11.5, h: 1.1, fontFace: HEAD, fontSize: 20, italic: true, color: INK, valign: "middle", margin: 0 });
  s.addText("Way 1: plain correlation", { x: 0.6, y: 3.2, w: 5.8, h: 0.4, fontFace: BODY, fontSize: 18, bold: true, color: FOREST, margin: 0 });
  s.addText("Pearson correlation of two 64 × 64 maps. No training. This is the baseline.", { x: 0.6, y: 3.7, w: 5.8, h: 1.2, fontFace: BODY, fontSize: 17, color: INK, valign: "top", margin: 0 });
  s.addText("Way 2: a learned shared space", { x: 6.9, y: 3.2, w: 5.8, h: 0.4, fontFace: BODY, fontSize: 18, bold: true, color: TERRA, margin: 0 });
  s.addText("A small Siamese encoder (31,840 parameters). The same weights process maps from all three methods. SupCon loss pulls maps of the same predicted class together.", { x: 6.9, y: 3.7, w: 5.8, h: 1.5, fontFace: BODY, fontSize: 17, color: INK, valign: "top", margin: 0 });
  s.addText("How it was tested: on images the encoder never saw, 5-fold cross-validation over 60 images, against an untrained encoder, plain correlation and chance. Measure: for a map from one method, is the closest map from another method the same image?", { x: 0.6, y: 5.3, w: 12.1, h: 1.3, fontFace: BODY, fontSize: 17, color: MUTED, valign: "top", margin: 0 });
  note(s, "Be upfront that this is our reading of the request. The spec is docs/13, the results docs/12.");
}

// 9 ---------------------------------------------------- result 1: correlation (300 images)
{
  const P3 = k => A300.pairs[k];
  const L = ["Grad-CAM and LIME", "Grad-CAM and SHAP", "SHAP and LIME"], K3 = ["gradcam-lime", "gradcam-shap", "shap-lime"];
  const s = titled("Result 1: Grad-CAM and LIME point at the same places", `Pearson correlation of the maps, ${A300.n_images} images, no training`);
  s.addChart(pres.charts.BAR, [
    { name: "Same image", labels: L, values: K3.map(k => P3(k).pearson_same_image) },
    { name: "Different images", labels: L, values: K3.map(k => P3(k).pearson_other_images) },
  ], {
    x: 0.5, y: 1.8, w: 7.6, h: 4.8, barDir: "col", barGrouping: "clustered", chartColors: [FOREST, "B8C4B3"],
    catAxisLabelFontSize: 12, catAxisLabelColor: MUTED, valAxisLabelFontSize: 10, valAxisLabelColor: MUTED, valAxisMaxVal: 0.3,
    valGridLine: { color: "E2E8DC", size: 1 }, catGridLine: { style: "none" }, showLegend: true, legendPos: "b", legendFontSize: 12,
    showValue: true, dataLabelFontSize: 11, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
  });
  const f2 = x => x.toFixed(2);
  bullets(s, [
    `Grad-CAM and LIME: ${f2(P3("gradcam-lime").pearson_same_image)} for the same image against ${f2(P3("gradcam-lime").pearson_other_images)} for different images`,
    `Grad-CAM and SHAP: ${f2(P3("gradcam-shap").pearson_same_image)} against ${f2(P3("gradcam-shap").pearson_other_images)}`,
    `SHAP and LIME: ${f2(P3("shap-lime").pearson_same_image)} against ${f2(P3("shap-lime").pearson_other_images)}. SHAP is noisy pixel by pixel`,
    `For Grad-CAM and LIME the closest map is the right image ${(P3("gradcam-lime").top1_same_image * 100).toFixed(0)}% of the time (chance ${(A300.chance_top1 * 100).toFixed(1)}%). The same pattern held on the first 60 images`,
  ], { x: 8.4, y: 1.9, w: 4.4, h: 4.8, fontSize: 16 });
  note(s, "Source: outputs/review/agreement_pv300.json, made by src/review/cam_agreement.py: 300 random test images, frozen MobileNetV2, SHAP and LIME run on all 300 (about 18 s per image on this laptop). The first 60 images give 0.23 against 0.09 for Grad-CAM and LIME (outputs/correlate/analysis).");
}

// 9b -------------------------------------------- do CAM methods agree more?
{
  const ag = readJSON("outputs/review/agreement_pv_base.json");
  const NAME = { gradcam: "Grad-CAM", scorecam: "Score-CAM", eigencam: "Eigen-CAM", shap: "SHAP", lime: "LIME" };
  const pairs = Object.entries(ag.pairs).filter(([k]) => !k.split("-").includes("ig")).map(([k, v]) => ({ label: k.split("-").map(x => NAME[x]).join(" and "), same: v.pearson_same_image, other: v.pearson_other_images, top1: v.top1_same_image }))
    .sort((a, b) => b.same - a.same);
  const s = titled("CAM methods agree; SHAP and LIME stand apart", `Pearson correlation of the maps, ${ag.n_images} images, MobileNetV2, no training`);
  s.addChart(pres.charts.BAR, [
    { name: "Same image", labels: pairs.map(p => p.label), values: pairs.map(p => p.same) },
    { name: "Different images", labels: pairs.map(p => p.label), values: pairs.map(p => p.other) },
  ], {
    x: 0.5, y: 1.75, w: 8.0, h: 5.3, barDir: "bar", barGrouping: "clustered", chartColors: [FOREST, "B8C4B3"], catAxisOrientation: "maxMin",
    catAxisLabelFontSize: 11, catAxisLabelColor: MUTED, valAxisLabelFontSize: 10, valAxisLabelColor: MUTED, valAxisMaxVal: 0.9,
    valGridLine: { color: "E2E8DC", size: 1 }, catGridLine: { style: "none" }, showLegend: true, legendPos: "b", legendFontSize: 12,
    showValue: true, dataLabelFontSize: 9, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
  });
  bullets(s, [
    "Grad-CAM, Score-CAM and Eigen-CAM agree with each other most (same image 0.49 to 0.71)",
    "Their maps also correlate across different images (0.44 to 0.56): they share a common central blob",
    "SHAP and LIME form a separate group: 0.14 to 0.23 with the CAM methods",
    "Score-CAM and Eigen-CAM do not change this",
  ], { x: 8.8, y: 1.9, w: 4.1, h: 5.0, fontSize: 15 });
  note(s, "Source: outputs/review/agreement_pv_base.json, made by src/review/cam_agreement.py. Grad-CAM, SHAP and LIME maps are the cached ones from the linking run; Score-CAM and Eigen-CAM were added for the same 60 images. Eigen-CAM does not depend on the class.");
}

// 9d ------------------------------------------------ Integrated Gradients
{
  const ag = readJSON("outputs/review/agreement_pv_base.json");
  const NAME = { gradcam: "Grad-CAM", scorecam: "Score-CAM", eigencam: "Eigen-CAM", shap: "SHAP", lime: "LIME" };
  const has = ag && ag.pairs["shap-ig"];
  const order = ["shap", "eigencam", "scorecam", "gradcam", "lime"];
  const pr = k => (has ? ag.pairs[k + "-ig"] : { pearson_same_image: 0, pearson_other_images: 0, top1_same_image: 0 });
  const s = titled("Integrated Gradients matches SHAP", `Pearson correlation of Integrated Gradients maps with each method, ${ag ? ag.n_images : 60} images, MobileNetV2`);
  s.addChart(pres.charts.BAR, [
    { name: "Same image", labels: order.map(k => NAME[k]), values: order.map(k => pr(k).pearson_same_image) },
    { name: "Different images", labels: order.map(k => NAME[k]), values: order.map(k => pr(k).pearson_other_images) },
  ], {
    x: 0.5, y: 1.8, w: 7.6, h: 4.8, barDir: "col", barGrouping: "clustered", chartColors: [FOREST, "B8C4B3"],
    catAxisLabelFontSize: 12, catAxisLabelColor: MUTED, valAxisLabelFontSize: 10, valAxisLabelColor: MUTED, valAxisMaxVal: 0.6,
    valGridLine: { color: "E2E8DC", size: 1 }, catGridLine: { style: "none" }, showLegend: true, legendPos: "b", legendFontSize: 12,
    showValue: true, dataLabelFontSize: 11, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
  });
  bullets(s, [
    has ? `With SHAP: ${pr("shap").pearson_same_image.toFixed(2)} for the same image against ${pr("shap").pearson_other_images.toFixed(2)} for others. The nearest SHAP map is the right image for ${Math.round(pr("shap").top1_same_image * 60)} of 60 images` : "n/a",
    "Expected: the shap library describes its GradientExplainer as an extension of Integrated Gradients",
    "It also shows our SHAP maps carry real signal, not noise",
    "Weak links to the CAM methods and none to LIME",
    "Checked: on four images the attributions add up to the change in the class score within 4% to 6%",
  ], { x: 8.4, y: 1.9, w: 4.5, h: 5.0, fontSize: 15 });
  note(s, "Source: outputs/review/agreement_pv_base.json and outputs/review/ig_completeness.json, made by src/review/cam_agreement.py and src/explain/ig.py. Mean-gray baseline, 300 steps. A black baseline failed the completeness check and was not used.");
}

// 9c ------------------------- agreement: fine-tuning and field photographs
{
  const sets = [["pv_base", "PlantVillage, frozen"], ["pv_ft", "PlantVillage, fine-tuned"], ["pd_base", "PlantDoc, frozen"]];
  const A = Object.fromEntries(sets.map(([n]) => [n, need("agreement " + n, readJSON(`outputs/review/agreement_${n}.json`))]));
  const ok = sets.every(([n]) => A[n] && A[n].pairs["shap-lime"]);
  const s = titled("Fine-tuning brings the CAM methods closer", "Pearson correlation of the maps of the same image, 60 images per setting, MobileNetV2");
  const PAIRS = [["gradcam-scorecam", "Grad-CAM and Score-CAM"], ["gradcam-eigencam", "Grad-CAM and Eigen-CAM"], ["gradcam-lime", "Grad-CAM and LIME"], ["gradcam-shap", "Grad-CAM and SHAP"], ["shap-lime", "SHAP and LIME"]];
  const v = (n, k, f) => (ok ? A[n].pairs[k][f] : 0);
  s.addChart(pres.charts.BAR, sets.map(([n, lab]) => ({ name: lab, labels: PAIRS.map(p => p[1]), values: PAIRS.map(p => v(n, p[0], "pearson_same_image")) })), {
    x: 0.5, y: 1.75, w: 8.2, h: 5.2, barDir: "col", barGrouping: "clustered", chartColors: [FOREST, MOSS, TERRA],
    catAxisLabelFontSize: 10, catAxisLabelColor: MUTED, valAxisLabelFontSize: 10, valAxisLabelColor: MUTED, valAxisMaxVal: 1,
    valGridLine: { color: "E2E8DC", size: 1 }, catGridLine: { style: "none" }, showLegend: true, legendPos: "b", legendFontSize: 11,
    showValue: true, dataLabelFontSize: 9, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
  });
  bullets(s, [
    ok ? `Grad-CAM and Score-CAM: ${A.pv_base.pairs["gradcam-scorecam"].pearson_same_image.toFixed(3)} to ${A.pv_ft.pairs["gradcam-scorecam"].pearson_same_image.toFixed(3)} after fine-tuning. The nearest map is the right image ${(A.pv_ft.pairs["gradcam-scorecam"].top1_same_image * 100).toFixed(0)}% of the time, up from ${(A.pv_base.pairs["gradcam-scorecam"].top1_same_image * 100).toFixed(0)}%` : "n/a",
    "Links to SHAP and LIME stay weak (0.16 to 0.25 for the same image)",
    "On field photographs the maps of different images stop correlating (about 0). PlantVillage leaves sit in the centre of the frame: a likely reason",
    "The network is right for 22% of these 60 photographs, so most maps explain wrong predictions",
  ], { x: 8.9, y: 1.85, w: 4.0, h: 5.1, fontSize: 14 });
  note(s, "Sources: outputs/review/agreement_{pv_base,pv_ft,pd_base}.json, made by src/review/cam_agreement.py. Same-image Pearson only; the paper's table also gives different-image values and top-1 matching. 60 images and one run per setting.");
}

// 10 ------------------------------------------------ result 2: encoder
{
  const s = titled("Result 2: plain correlation is the stronger link", "Top-1 same image on held-out images, mean over 5 folds (chance 0.083)");
  const cats = ["Class label, 30 ep", "Class label, 100 ep", "Class label, 300 ep", "Image label, 30 ep", "Image label, 100 ep", "Image label, 300 ep", "Untrained encoder", "Plain correlation", "Chance"];
  s.addChart(pres.charts.BAR, [{ name: "Top-1 same image", labels: cats, values: [0.092, 0.117, 0.075, 0.094, 0.100, 0.097, 0.092, 0.192, 0.083] }], {
    x: 0.5, y: 1.8, w: 8.4, h: 4.9, barDir: "col", chartColors: [TERRA, TERRA, TERRA, TERRA, TERRA, TERRA, "9AA79B", FOREST, "D5DBD2"],
    catAxisLabelFontSize: 10, catAxisLabelColor: MUTED, valAxisLabelFontSize: 10, valAxisLabelColor: MUTED, valAxisMaxVal: 0.25,
    valGridLine: { color: "E2E8DC", size: 1 }, catGridLine: { style: "none" }, showLegend: false,
    showValue: true, dataLabelFontSize: 11, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000",
  });
  bullets(s, [
    "A Siamese / SupCon encoder, tested properly: unseen images, 5-fold cross-validation, six settings, all reported",
    "Plain correlation (0.192) is above every trained setting (0.075 to 0.117) at this data size",
    "A clear baseline at this data size",
  ], { x: 9.2, y: 1.9, w: 3.7, h: 4.8, fontSize: 16 });
  note(s, "Source: outputs/correlate/analysis/mobilenet_v2_cross_validation.json. Class label is the SupCon setup; image label is the usual Siamese setup. Standard deviations are in docs/12.");
}

// 11 -------------------------------------------------------------- why
{
  const s = titled("What the encoder learned instead", "Embeddings group by method, not by class");
  s.addImage({ path: FIG + "correlation_tsne_mobilenet_v2.png", x: 0.5, y: 1.8, w: 7.7, h: 3.2 });
  bullets(s, [
    "It learned to tell the methods apart, which is easier than finding what they share",
    "Likely reasons: 48 training images per fold; noisy SHAP maps; blocky LIME and smooth Grad-CAM look very different",
    "Cost: SHAP and LIME take about 18 min per 60 images on this laptop",
  ], { x: 8.5, y: 1.9, w: 4.4, h: 3.2, fontSize: 15 });
  s.addShape("roundRect", { x: 0.6, y: 5.35, w: 12.1, h: 1.35, rectRadius: 0.08, fill: { color: TINT }, line: { type: "none" } });
  s.addText([
    { text: "A bug found by looking at the maps. ", options: { bold: true, color: TERRA } },
    { text: "The first encoder run also looked like pure chance. Looking at the maps showed my SHAP code returned horizontal stripes with the installed shap version. After the fix the whole grid was run again. These are the results shown.", options: { color: INK } },
  ], { x: 0.9, y: 5.35, w: 11.5, h: 1.35, fontFace: BODY, fontSize: 16, valign: "middle", margin: 0 });
  note(s, "Source: docs/figures/correlation_tsne_mobilenet_v2.png and docs/RUN_LOG.md (problems found).");
}

// 11b ---------------------------------------------- which method, expert masks
{
  const g = stabilityMean("", "gradcam", MILD, "mean_iou"), sc = stabilityMean("", "scorecam", MILD, "mean_iou");
  const s = titled("Practical guidance: which method to use", "Agreement between methods is not correctness");
  const card = (x, head, items) => {
    s.addShape("rect", { x, y: 1.8, w: 5.9, h: 5.0, fill: { color: TINT }, line: { type: "none" } });
    s.addText(head, { x: x + 0.3, y: 1.95, w: 5.3, h: 0.45, fontFace: BODY, fontSize: 16, bold: true, color: TERRA, margin: 0 });
    bullets(s, items, { x: x + 0.3, y: 2.5, w: 5.3, h: 4.2, fontSize: 15 });
  };
  card(0.6, "Which method for practice?", [
    "Grad-CAM is the cheap default: about 0.3 s per image, no random samples",
    `On the frozen network Score-CAM gave steadier maps (IoU ${sc.toFixed(2)} against ${g.toFixed(2)} at the mildest strengths) at about 15 times the cost`,
    "SHAP is the slowest and changes from run to run, so use it with care",
    "No method was scored against the diseased region, so none can be called most reliable",
  ]);
  card(6.8, "Expert-annotated regions", [
    "A map can be scored against a lesion mask: share of the map inside the lesion, or IoU with the mask",
    "PlantSeg: pixel-level masks for 11,458 field images in 115 disease categories, checked by expert pathologists",
    "Paul et al.: Pointing Game against expert-annotated regions, 87.3% on 50 papaya leaf images",
    "PlantVillage has no masks and we had no expert time. A match shows where a map lands, not what the network used",
  ]);
  note(s, "Citations in the paper: PlantSeg (Wei et al., arXiv:2409.04038) and Paul et al. (AIUB J. Sci. Eng., vol. 24, no. 2, 2026). Stability numbers: outputs/review/stability_mobilenet_v2_*.csv.");
}

// 12 -------------------------------------------------------------- demo
{
  const s = titled("Demo: the web app", "FastAPI backend serving a one-page frontend");
  bullets(s, [
    "Explain: upload a leaf, get the top-3 classes and Grad-CAM at once",
    "About 17 seconds later: SHAP and LIME maps, and how well the three match, next to typical values for the same image and for different images",
    "Compare models: Grad-CAM from both CNNs and their overlap",
    "Results: accuracy, robustness charts, and the linking tables from this talk",
  ], { x: 0.6, y: 1.9, w: 7.2, h: 4.8, fontSize: 19 });
  s.addShape("roundRect", { x: 8.3, y: 1.9, w: 4.4, h: 3.2, rectRadius: 0.08, fill: { color: DARK }, line: { type: "none" } });
  s.addText("FORCE_CPU=1 uvicorn\n  src.api.main:app --port 8000\n\nopen localhost:8000", { x: 8.5, y: 2.0, w: 4.0, h: 3.0, fontFace: "Courier New", fontSize: 14, color: MOSS, valign: "middle", margin: 0 });
  note(s, "Run one warm-up image before the audience arrives so the models are loaded. Demo with MobileNetV2: the reference values and nearest-map lists exist for it only.");
}

// 13 --------------------------------------------------------- conclusion
{
  const s = titled("Conclusions");
  const b = (t, extra) => ({ text: t, options: Object.assign({ bullet: true, breakLine: true, paraSpaceAfter: 8 }, extra) });
  s.addText([
    b("Two CNNs classify 15 leaf diseases: 0.918 and 0.889 test accuracy frozen, 0.983 and 0.988 fine-tuned"),
    b(`Grad-CAM and LIME point at the same places (${A300.pairs["gradcam-lime"].pearson_same_image.toFixed(2)} vs ${A300.pairs["gradcam-lime"].pearson_other_images.toFixed(2)}, 300 images). Fine-tuning brings the CAM methods closer (Grad-CAM and Score-CAM 0.695 to 0.878) and steadies the maps`),
    b("Integrated Gradients matches SHAP closely (0.51; nearest map right for 59 of 60 images), which also shows the SHAP maps carry real signal"),
    b("A fully tested Siamese / SupCon encoder: plain correlation is the stronger link at this data size"),
    b("On 1,407 field photographs accuracy is 0.18 to 0.25", { paraSpaceAfter: 14 }),
    { text: "Scope: SHAP and LIME on 300 images (60 for the other settings), robustness on 20 images, the sanity check on 1 image", options: { bullet: true, color: MUTED } },
  ], { x: 0.6, y: 1.8, w: 12.1, h: 4.6, fontFace: BODY, fontSize: 19, color: INK, valign: "top", margin: 0 });
  s.addText("Code, docs and numbers: github.com/Shashh-wat/xaiproject", { x: 0.6, y: 6.6, w: 12.1, h: 0.4, fontFace: BODY, fontSize: 14, color: FOREST, margin: 0 });
  note(s, "Summary: fine-tuning raises accuracy and steadies the maps; Grad-CAM and LIME point at the same places; Integrated Gradients matches SHAP; field photographs are a harder test.");
}

// 14 ------------------------------------------------- backup: likely questions
{
  const s = titled("Backup: questions we expect");
  const qa = [
    ["Why were the backbones frozen?", "The aim was to measure explanations, and everything ran on one laptop. Fine-tuning was tested: 0.918 to 0.983 (MobileNetV2) and 0.889 to 0.988 (ResNet50)."],
    ["Do more epochs help?", "No sign of it: validation accuracy was flat from epoch 2 and training accuracy was not above validation accuracy."],
    ["Which method is most reliable?", "Not shown. No method was scored against the diseased region. Grad-CAM is the cheap default. Score-CAM was more stable on the frozen network only, and costs about 15 times more."],
    ["What about field photographs?", "Accuracy is 0.18 to 0.25 on PlantDoc. On 60 photographs the maps of different images stop correlating and the pairs with SHAP stay near zero. Most predictions there are wrong, so the maps explain wrong answers."],
  ];
  qa.forEach(([q, a], i) => {
    const y = 1.55 + i * 1.3;
    s.addText(q, { x: 0.6, y, w: 4.2, h: 1.1, fontFace: BODY, fontSize: 17, bold: true, color: FOREST, valign: "top", margin: 0 });
    s.addText(a, { x: 5.0, y, w: 7.7, h: 1.1, fontFace: BODY, fontSize: 16, color: INK, valign: "top", margin: 0 });
  });
  note(s, "Sources: outputs/eval, outputs/checkpoints, outputs/review.");
}

// 15 --------------------------------------------------------- closing (template slide 5)
{
  const s = pres.addSlide(); s.background = { path: BG.open };
  note(s, "Conference closing slide from the ICISAS 2026 template. Questions.");
}

pres.writeFile({ fileName: __dirname + "/presentation.pptx" }).then(() => console.log("written", missing.length ? "| MISSING DATA: " + missing.join(", ") : "| all data present"));
