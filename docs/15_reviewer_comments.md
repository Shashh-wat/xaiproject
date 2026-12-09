# 15. Reviewer comments (ICISAS, submission 814)

Paper: `cross-method plant disease-XAI-Shashwat-IEEE-ICISAS.pdf` (6 pages, printed from Word on 12 Nov 2026).
Result: accepted. Review 2 score: 1 (Weak Accept).

Only part of Review 1 was received: two questions. Its strengths, weaknesses and score are missing.

Each comment below has: the text, what it means, what the paper says now, and what can be done.

---

## Review 1

### R1-Q1. Why were the backbones frozen? Would fine-tuning improve accuracy and explanation quality?

**What it means.** The reviewer sees 0.918 and 0.889 accuracy from a linear head on frozen weights, and asks if the weak explanation results come from that choice.

**What the paper says now.** Section IV-A states the backbone is frozen and only the last layer trains (19,215 of 2,243,087 parameters for MobileNetV2). Section VII lists "three-epoch baselines with a frozen backbone" as a threat. It gives no reason for the choice.

**Reasons from the project (docs/04, RUN_LOG).**
- The aim was to measure explanations, not to reach top accuracy.
- One laptop (Apple M2, 8 GB). MobileNetV2 took 78 to 99 seconds per epoch with a frozen backbone.
- `docs/04_baseline_models.md` calls the frozen run "a fast first pass".

**Not known.** Whether fine-tuning raises accuracy or changes explanation quality. It was never run. The paper must say so.

**What can be done.**
- Text: add the reason for freezing, and say the effect of fine-tuning is untested.
- Experiment: the code already supports it (`--unfreeze_last_n`, learning rate 1e-5 on the unfrozen layers, `src/models/factory.py`). Train MobileNetV2 with the last blocks unfrozen, then repeat: test accuracy, Grad-CAM overlap under the four image changes, and Grad-CAM/SHAP/LIME correlation. Report both runs side by side.

### R1-Q2. Given the weak agreement among Grad-CAM, SHAP and LIME, which method do the authors consider most reliable for deployment, and why?

**What it means.** The paper shows the methods disagree but never says which one to use.

**What the paper says now.** Discussion VII says Grad-CAM and LIME point at similar places, Grad-CAM and SHAP slightly, SHAP and LIME almost not at all. It names no method as most reliable.

**Evidence available.**
- Grad-CAM and LIME agree most (0.231 same image, 0.091 different images).
- SHAP changes from run to run (Grad-CAM–SHAP correlation 0.17 in one run, 0.19 in another) and agrees least with the others.
- Grad-CAM is the cheapest: one pass, against about 17 seconds for all three on one image on CPU.
- Grad-CAM maps move under mild image changes (IoU about 0.5), and the sanity check ran on one image only.

**Limit.** Agreement between methods is not correctness. No method was checked against the true diseased region, so none can be called reliable from this data.

**What can be done.**
- Text: answer directly. Say the data does not show a most reliable method. If a pick is needed for practice, Grad-CAM, because it is cheap and the other two partly agree with it, with the limits above.
- Experiment (optional, needs a decision): a test of each method against the model itself, without expert masks.

---

## Review 2

### R2-W1. Evaluation is limited to PlantVillage with controlled backgrounds

**What the paper says now.** Sections III and VII state this. Related Work cites [2]: 99.35% on held-out images, 31.4% on online images. No field images were tested.

**What can be done.**
- Text: keep as a limit, move it up in the Discussion.
- Experiment: PlantDoc (about 2,600 field images, 13 species, 17 classes; `docs/02_dataset.md` names it as a stretch dataset). It was not downloaded. Only some PlantDoc classes match our 15 classes (pepper, potato, tomato), so only those images are usable.

### R2-W2. Explanation quality is assessed through overlap and correlation, not expert-annotated disease regions

**What the paper says now.** All measures are IoU between maps, correlation between maps, and stability under image changes. None compares to a region marked by an expert.

**What can be done.**
- Text: state it as a limit.
- Experiment: needs lesion masks. No expert masks exist for this dataset in the project. Options to decide: find a public dataset with lesion masks for the same crops, or mark a small set of masks ourselves (not expert-made, so say so).

### R2-W3. Weak inter-method agreement raises questions about trustworthiness

**What the paper says now.** Reports the weak agreement and the encoder's negative result. Does not say what weak agreement means for trust.

**What can be done.** Text: say what the data supports (maps differ, so one map is not a fixed reason for a prediction) and what it does not (that any method is wrong). Ties to R1-Q2.

### R2-Recommendation. Real field images, expert-annotated lesion masks, more explanation methods and architectures

Covered by W1, W2 and Q3. For more architectures: ResNet50 is already trained, but SHAP and LIME maps for it were never built (the Discussion says so). A third architecture is not in the project.

### R2-Update authors per IEEE template

**What the paper has now.** One line: "Shashwat Singh1, Poornima S1, Sujatha M1, Thanikachalam1" and one shared affiliation line.

**What the IEEE conference template needs.** Each author in a block: name, department, organization, city and country, email. Needs from the authors: department, email and any ORCID, per author, and the author order.

### R2-Q1. How do the consistency results change on real field-acquired images?

Not known. Not tested. Answerable only by running the pipeline on field images (see W1).

### R2-Q2. Can expert-annotated disease regions validate explanation faithfulness more directly?

Yes in principle: compare each map to the mask (for example IoU with the mask, or share of map weight inside the mask). Not done here because no masks are available (see W2).

### R2-Q3. Would Integrated Gradients, Score-CAM or Eigen-CAM show stronger cross-method consistency?

Not known. Not tested.
- Score-CAM and Eigen-CAM are in the `pytorch-grad-cam` library already installed (version 1.5.4).
- Integrated Gradients needs another library (Captum, not installed) or a short own implementation.

---

## Other things found in the current PDF (not from reviewers)

1. Missing subject in many sentences, apparently from removing "we". Examples: "In this work, trained two convolutional networks", "Later, ask whether", "used a version of it in Section IV-E", "did not test field photographs", "Therefore, report this as a negative result", "This work is trained with two CNN baselines". Needs a full pass.
2. The PDF was printed from Word. The Word file is not in the project folder, and `report/report.pdf` (built from `report/build_report.py`) is an older, different layout. Need the Word file, or we rebuild in the IEEE template.
3. Page limit and format of the camera-ready are not stated in what we have.

---

## What was done for each comment

Numbers are from `outputs/` (see `docs/RUN_LOG.md` style sources in the paper). Paper: `report/Cross-Method_XAI_Plant_Disease_ICISAS.docx`.

| Comment | What was done | Where |
|---|---|---|
| R1-Q1, R2-W1, R2-Q1 field images | PlantDoc, 1,407 images in 13 matching classes. Accuracy 0.205 (MobileNetV2 frozen), 0.178 (fine-tuned), 0.234 and 0.251 (ResNet50). Grad-CAM and Eigen-CAM on all of them. SHAP, LIME, Score-CAM and Eigen-CAM on 60 images for the frozen MobileNetV2: the correlation between maps of different images falls to about zero | Sections III, V, VI-G, Tables VII and VIII |
| R1 weakness: small samples | Grad-CAM and Eigen-CAM on all 3,094 test images and all 1,407 field images. SHAP and LIME on 300 images for the frozen MobileNetV2 (Grad-CAM and LIME 0.185 against 0.078 for different images, the same pattern as on 60 images); 60 images for the other settings (18 s per image on the laptop) | Section VI-G, Table VII, Section VII |
| R1-Q2 frozen backbone | Reason for freezing given. MobileNetV2 (last 6 blocks) and ResNet50 (layer3 and layer4) fine-tuned for 5 epochs: 0.983 and 0.988 test accuracy, no overfitting. Grad-CAM stability and agreement repeated | Sections IV-A, V, VI-D, VI-G |
| R1-Q2 which method is reliable | Answered in the Discussion: not shown; Grad-CAM as the cheap default, with the reasons and limits | Section VII |
| R2-Q3 other methods | Score-CAM and Eigen-CAM run. They do not link to SHAP or LIME better than Grad-CAM. Integrated Gradients run on 60 images (own implementation; first run used a black baseline and failed the completeness check, so it was redone with a mean-gray baseline: attributions add up to the class-score change within 4% to 6% on four images). It matches SHAP closely (0.513; nearest map right for 59 of 60) and nothing else | Sections IV-B, VI-D, VI-E, VII |
| R2-W2, R2-Q2 expert-annotated regions | Not possible here. Text explains how it would work and cites PlantSeg and Paul et al. | Sections II and VII |
| R2-W3 weak agreement | The Discussion says what the data supports and what it does not | Section VII |
| R2 authors in IEEE format | Done on the ICISAS template: name, school, university, city and country for each of the four authors | Title block |

## Open points

- Integrated Gradients was run on the 60 PlantVillage images of the frozen MobileNetV2 only, not on the fine-tuned network or PlantDoc.
- SHAP and LIME were run on 300 images for the frozen MobileNetV2 and on 60 images for the other settings. A third architecture and ResNet50 SHAP and LIME were not run.
- PlantDoc class matching is ours and unchecked (bell pepper leaf spot taken as bell pepper bacterial spot).
- The first-page footer still has the template text (`XXX-X-XXXX-XXXX-X/XX/$XX.00 ©20XX IEEE`). The organisers fill it.

## Final audit of the paper (9 Dec 2026)

Checked: numbers, citations, cross-references, wording. Result: 8 pages on A4, no placeholders.

- **Numbers.** 59 of 60 numbers re-computed from `outputs/` and found in the text. The 60th is the value 56 ("56 of the 60 classified correctly"), which also matches. Parameter counts (19,215; 30,735; 31,840; 1,818,831; 22,093,839) re-counted from the code.
- **Numbers without a saved result file.** The weight-randomization values (0.014, 0.366, 0.340, -0.293, 0.040), the demonstration-image similarities (0.83 to 0.94 and 0.13 to 0.45), and the run times (17 s per uploaded image) come from `docs/RUN_LOG.md`, not from a result file. Score-CAM 4.5 s against Grad-CAM 0.3 s was timed once on one image.
- **Citations.** All 20 references are cited, none is missing, and they are numbered in order of first citation. All arXiv titles and authors were checked against arxiv.org. Mohanty et al.: 54,306 images, 14 species, 26 diseases, 99.35% and 31.4% are in the arXiv abstract. PlantSeg, Paul et al., PlantDoc, Bromley et al., Sundararajan et al. and MobileNetV2 (pp. 4510-4520) were also checked. Eigen-CAM now cites its venue (IJCNN 2020).
- **Not checked against a source in this audit:** Deng et al. (ImageNet) pages, Kingma and Ba (Adam), the Gildenblat repository year, and the Kaggle access date (Sep. 2026).
- **Fixed during the audit.** Reference numbering (it was not in order of first citation). CNN, SHAP, LIME and "CAM methods" were not spelled out at first use. "Agreement between methods falls to about zero" on field photographs overstated the data; it now says the maps of different images stop correlating, the pairs with SHAP stay near zero, and Grad-CAM and Eigen-CAM no longer agree. A stray claim that ResNet50 was "near the largest-class figure" was removed.
- **Still the template's text.** The first-page footer reads `XXX-X-XXXX-XXXX-X/XX/$XX.00 ©20XX IEEE`. The organisers supply that line.
