# Paper text for report/build_icisas.py (exec'd inside it, so H1, H2, P, FIG, TBL, wide, TODO,
# the tables T1..T5 and the data frames are in scope). Sentences that wait for results use TODO().

MILD = [("blur", 0.2), ("noise", 0.05), ("occlusion", 0.1), ("brightness", 0.3), ("brightness", -0.3)]
STRONG = [("blur", 1.0), ("noise", 0.3), ("occlusion", 0.4), ("brightness", 0.6), ("brightness", -0.6)]
def stab(tag, m, S, col="mean_iou"):
    d = pd.read_csv(f"outputs/review/stability_mobilenet_v2{tag}_{m}.csv")
    return float(sum(d[(d.perturbation == k) & ((d.severity - v).abs() < 1e-9)][col].iloc[0] for k, v in S) / len(S))
CAMN = {"gradcam": "Grad-CAM", "eigencam": "Eigen-CAM", "scorecam": "Score-CAM"}

def WFIG(path, caption, scale=1.0):
    add(sect_para(2)); FIG(path, caption, wide=True, width=FULL_W * scale); add(sect_para(1))

def EQ(markup, num, size=None):
    tabs = ('<w:tabs><w:tab w:val="clear" w:pos="126pt"/><w:tab w:val="clear" w:pos="252pt"/>'
            '<w:tab w:val="center" w:pos="115pt"/><w:tab w:val="end" w:pos="243pt"/></w:tabs>')
    add(para("equation", f"\t{markup}\t({num})", ppr=tabs, font="Times New Roman", size=size))

# ------------------------------------------------------------ 300-image SHAP and LIME run
A300 = jload("outputs/review/agreement_pv300.json")
_p = A300["pairs"]; GL, GS, SL, GE = _p["gradcam-lime"], _p["gradcam-shap"], _p["shap-lime"], _p["gradcam-eigencam"]
chk("300: gradcam-lime same", GL["pearson_same_image"], 0.185, 5e-4); chk("300: n", A300["n_images"], 300, 0)

# ------------------------------------------------------------ abstract
ABSTRACT_TEXT = ("Abstract\u2014A crop disease classifier that returns only a label gives a grower no reason to trust it. We train two convolutional networks, MobileNetV2 and ResNet50, "
    "on a 15-class, 20,638-image copy of the PlantVillage dataset and explain their predictions with Grad-CAM, SHAP and LIME, adding Score-CAM and Eigen-CAM. "
    "With a frozen backbone the networks reach 91.8% and 88.9% test accuracy; fine-tuning raises this to 98.3% and 98.8%, but on 1,407 PlantDoc field photographs accuracy is only 18% to 25%. "
    "The Grad-CAM maps of the two networks overlap with an intersection over union (IoU) of 0.435 on 75 test images. When images are blurred, noised, occluded or darkened, the Grad-CAM map changes at strengths "
    "where most predictions do not: the mean IoU with the original map is about 0.5 at the mildest strength. "
    f"On {A300['n_images']} images, the correlation between the maps of one image is {GL['pearson_same_image']:.2f} for Grad-CAM and LIME ({GL['pearson_other_images']:.2f} between different images), {GS['pearson_same_image']:.2f} for Grad-CAM and SHAP ({GS['pearson_other_images']:.2f}), and {SL['pearson_same_image']:.2f} for SHAP and LIME ({SL['pearson_other_images']:.2f}). "
    "Score-CAM and Eigen-CAM do not link to SHAP or LIME better, and Integrated Gradients matches SHAP closely but not the others. Fine-tuning does not fix the weak links, and on field photographs the agreement between methods falls to about zero. "
    "A Siamese encoder trained with a supervised contrastive loss did not improve on plain correlation on unseen images: top-1 same-image matching was 0.075 to 0.117 for the encoder, "
    "0.192 for correlation, and 0.083 by chance. We list the likely causes.")

add(para("Abstract", ABSTRACT_TEXT if "ABSTRACT_TEXT" in globals() else "Abstract—[[TODO: abstract]]"))
add(para("Keywords", KEYWORDS))

# ------------------------------------------------------------ I
H1("Introduction")
P("Convolutional neural networks trained on curated image repositories [1] classify crop leaf diseases with high accuracy on held-out images from the same repository [2]. "
  "A label alone gives a grower or an agronomist little reason to trust a prediction. Explanation methods add a reason by marking where in the image the evidence lies.")
P("Three widely used methods do this in three different forms. Grad-CAM [3] returns a coarse heat map taken from the last convolutional layer. SHAP [5] returns a value for each pixel. "
  "LIME [4] returns a weight for each superpixel, a group of similar neighbouring pixels. Because the forms differ, it is not obvious how far the three agree on the same prediction, "
  "and a reader who sees three pictures has to judge by eye. If the map of one method could be matched reliably to the maps of the others, a cheap method could stand in for an expensive one, "
  "and disagreement could be flagged automatically.")
P("This paper measures that agreement and tests one way of learning it. The contributions are:")
P("1) Two classifiers on a 15-class copy of PlantVillage, each with a frozen backbone and fine-tuned, with overall and per-class test results (Section V).")
P("2) The overlap of Grad-CAM maps between the two networks, their change under four kinds of image change, and a weight-randomization sanity check [6] (Sections VI-A to VI-C). "
  "The same change test is repeated for Score-CAM [15] and Eigen-CAM [16] and for the fine-tuned networks (Section VI-D).")
P("3) A common 64 × 64 form for the maps of all methods, and a held-out test of how well the maps of one method can be matched to those of another, using plain correlation "
  "and a Siamese encoder [7] trained with a supervised contrastive loss [8] (Sections VI-E and VI-F).")
P("4) A test on field photographs from PlantDoc [17]: accuracy, and agreement between methods before and after fine-tuning (Sections V and VI-G).")
P("5) A web application that runs the whole pipeline on an uploaded leaf image.")
P("Fig. 1 shows the pipeline. The encoder did not beat plain correlation; we report that result in full.")
WFIG("report/docx_assets/fig1.png", "Pipeline. One image goes through a classifier. Three methods explain the predicted class. Each explanation becomes a 64 × 64 map, and the maps are compared. "
     "Score-CAM and Eigen-CAM take the place of Grad-CAM in Section VI-D and are added to the comparison in Section VI-E.")

# ------------------------------------------------------------ II
H1("Related Work")
P("<i>Plant disease images.</i> Hughes and Salathé [1] released an open-access repository of over 50,000 curated images of healthy and infected crop leaves. "
  "Mohanty et al. [2] trained a convolutional network on 54,306 images covering 14 crop species and 26 diseases and reported 99.35% accuracy on a held-out test set, "
  "but 31.4% on images from online sources. The gap shows that accuracy on the curated images does not carry to other photographs. "
  "PlantDoc [17] collects photographs from the web, with cluttered backgrounds, to test this.")
P("<i>Explanation methods.</i> Grad-CAM [3] uses the gradients flowing into the last convolutional layer to make a coarse heat map of the regions that drove a prediction. "
  "Score-CAM [15] weights each activation map by the class score of the image masked with that map, so it needs no gradient. "
  "Eigen-CAM [16] shows the first principal component of the activations, so it does not depend on the class. "
  "Integrated Gradients [20] sums the gradients of the class score along a straight path from a baseline image to the input. "
  "LIME [4] explains one prediction of any classifier by fitting a simple interpretable model to the classifier’s behaviour around that prediction. "
  "SHAP [5] scores how much each input feature contributed to a prediction, using additive importance measures with a unique solution that has desirable properties.")
P("<i>Checking explanations.</i> Adebayo et al. [6] propose tests for saliency methods and report that some are independent of both the trained model and the data. "
  "One of their tests re-initializes the weights of a network from the top layer to the bottom and checks that the explanation changes; we use a version of it in Section IV-E. "
  "A more direct check scores a map against a region marked by an expert. PlantSeg [18] provides pixel-level disease masks for 11,458 field images, "
  "and Paul et al. [19] scored Grad-CAM maps of papaya leaves against expert-annotated regions with the Pointing Game. We discuss this in Section VII.")
P("<i>Learned similarity.</i> A Siamese network [7] has two identical sub-networks joined at their outputs, so that two inputs are compared in a shared space. "
  "Supervised contrastive learning [8] uses class labels so that embeddings of the same class are pulled together and those of different classes are pushed apart. "
  "We use both ideas to compare explanation maps.")
P("We do not propose a new explanation method. We measure how existing ones relate on the same predictions and test whether a learned embedding helps.")

# ------------------------------------------------------------ III
H1("Data")
P("We use the Kaggle copy of PlantVillage [9]. It has 20,638 images in 15 classes: 2 of bell pepper, 3 of potato and 10 of tomato ([[T:per_class]]). "
  "The 54,306-image set used in [2] covers 14 crop species and 26 diseases; this copy covers only three crops. The images show single leaves on plain backgrounds. "
  "Class sizes range from 152 to 3,208 images, a ratio of 21.")
P("The images were split by class into 70% training, 15% validation and 15% test with a fixed seed (42): 14,447, 3,097 and 3,094 images. "
  "We did not check for near-duplicate images across the splits. If there are any, test accuracy is higher than it would be on new photographs. "
  "All images were resized to 224 × 224 and normalized with the ImageNet mean and standard deviation. "
  "Training images were also flipped horizontally at random, rotated by up to 15 degrees, and given brightness and contrast jitter of 0.2.")
for x in T1: add(x)
if PD_ACC:
    P(f"<i>Field photographs.</i> We use PlantDoc [17], a set of web photographs with cluttered backgrounds. We keep the {PD_ACC['n_images']:,} images (train and test folders together) "
      "whose class matches one of our 15 classes. That is 13 classes: healthy potato and tomato target spot have no PlantDoc folder, and tomato spider mite has 2 images, both collages of several leaves (leaving them out changes no accuracy by more than 0.001). "
      "We took PlantDoc’s bell pepper leaf spot to be our bell pepper bacterial spot, which we confirmed only by looking at sample images. None of these images was used for training, and none is a copy or near-copy of a PlantVillage image (checked by file hash and by image hash).")
else:
    TODO("PlantDoc paragraph (needs plantdoc_accuracy.json)")

# ------------------------------------------------------------ IV
H1("Methods")
H2("Classifiers")
P("We use MobileNetV2 [10] and ResNet50 [11] with ImageNet [12] weights. In the main runs the backbone weights are frozen and the final layer is replaced by a new linear layer with 15 outputs "
  "(1280 inputs for MobileNetV2, preceded by dropout 0.2; 2048 for ResNet50). Only that layer is trained: 19,215 of 2,243,087 parameters for MobileNetV2 and 30,735 of 23,538,767 for ResNet50. "
  "Batch-normalization statistics in the frozen backbone still update, because the model runs in training mode. The loss is cross-entropy with class weights "
  "<i>w</i><sub>c</sub> = <i>N</i> / (<i>K n</i><sub>c</sub>), where <i>N</i> is the number of training images, <i>K</i> = 15 and <i>n</i><sub>c</sub> the images in class <i>c</i>. "
  "We use Adam [13] with learning rate 10<sup>−3</sup>, weight decay 10<sup>−4</sup>, batch size 32 and 3 epochs, and keep the epoch with the best validation accuracy.")
P("We froze the backbones because the aim was to measure the explanations, not to reach the best accuracy, and because all runs had to fit on one laptop. "
  "A frozen backbone also keeps the features, and so the explanations, tied to the ImageNet weights, which makes the two networks easier to compare. "
  "To test what this choice costs, we also fine-tuned both networks. For MobileNetV2 the last 6 of the 19 feature blocks are trained together with the linear layer (1,818,831 trainable parameters); "
  "for ResNet50, layer3 and layer4 (22,093,839). The blocks learn at 10<sup>\u22124</sup> and the linear layer at 10<sup>\u22123</sup>, for 5 epochs. Everything else is as above.")
H2("Explanation methods")
P("All methods explain the class the network predicted. <i>Grad-CAM</i> uses the pytorch-grad-cam library [14] on the last block (<tt>features[-1]</tt> in MobileNetV2, <tt>layer4[-1]</tt> in ResNet50), "
  "whose output is a 7 × 7 grid. Because the backbone is frozen, no weight needs a gradient, so the input tensor is marked as requiring one; without this the gradient hook receives nothing. "
  "<i>Score-CAM</i> and <i>Eigen-CAM</i> come from the same library and use the same layer. "
  "<i>Integrated Gradients</i> [20] (own implementation) uses a mean-gray baseline (zeros after normalization) and 300 steps; the values are summed over the colour channels. On four test images its attributions add up to the change in the class score within 4% to 6%, as they should; a black baseline did not (the totals were 2.5 to 7 times too large), so we did not use it. "
  "<i>SHAP</i> uses GradientExplainer (shap 0.49.1) with 30 background images drawn at random from the image folder and 50 samples; the values are summed over the colour channels. "
  "<i>LIME</i> segments the image with quickshift (kernel size 4, maximum distance 200, ratio 0.2), classifies 150 perturbed copies in which hidden superpixels are set to black, "
  "fits a linear model, and gives each pixel the weight of its superpixel.")
H2("Common form of the maps")
P("The three CAM methods give non-negative maps. For SHAP and LIME we keep only positive values, so all maps show evidence for the predicted class and evidence against it is dropped. "
  "Each map is scaled to [0, 1] by its own minimum and maximum and resized to 64 × 64. A map with no positive value becomes all zeros.")
H2("Overlap and stability under image changes")
P("The overlap of two heat maps is the intersection over union of their top 25% regions,")
EQ("IoU(<i>a</i>, <i>b</i>) = |<i>T</i><sub>a</sub> ∩ <i>T</i><sub>b</sub>| / |<i>T</i><sub>a</sub> ∪ <i>T</i><sub>b</sub>|,", 1)
P("where <i>T</i> is the set of pixels whose value is at or above the 75th percentile of the map. We compare the Grad-CAM maps of the two networks on 75 test images (5 per class, seed 42).")
P("For stability we take 20 random test images (seed 42, the same for every network) and apply four changes at several strengths <i>s</i>: Gaussian blur (kernel size about 15<i>s</i>, odd and at least 3, σ = 5<i>s</i>); "
  "additive Gaussian noise with standard deviation <i>s</i> on pixel values in [0, 1]; a grey square covering the fraction <i>s</i> of the image at a random position; and a brightness shift of <i>s</i> added to pixel values in [0, 1]. "
  "Noise and the occlusion position are drawn once per image and strength. For each change we record the share of images whose predicted class differs from that of the unchanged image, "
  "and the mean IoU between the map of the unchanged and of the changed image, each for the class predicted on that image.")
H2("Sanity check")
P("Following the idea of Adebayo et al. [6], we re-initialize the layers that have parameters, starting at the output and moving to the input, in five steps of 20% of those layers each, "
  "and compute Grad-CAM after each step. We report the Spearman rank correlation between the maps of consecutive steps. We ran this for one image and for MobileNetV2 only. "
  "The re-initialization was not seeded, so a repeat run gives different values.")
H2("Linking the maps")
P("<i>Plain correlation.</i> Two 64 × 64 maps <i>a</i> and <i>b</i>, flattened, are compared with the Pearson correlation")
EQ("ρ(<i>a</i>, <i>b</i>) = Σ(<i>a</i><sub>k</sub> − <i>ā</i>)(<i>b</i><sub>k</sub> − <i>b̄</i>) / √(Σ(<i>a</i><sub>k</sub> − <i>ā</i>)² Σ(<i>b</i><sub>k</sub> − <i>b̄</i>)²),", 2)
P("<i>Siamese encoder.</i> One small network turns a 64 × 64 map into a vector of length 64 with unit norm. It has three blocks of 3 × 3 convolution, batch normalization and ReLU "
  "(1→16, 16→32 and 32→64 channels), with max pooling after the first two and global average pooling after the third, followed by two linear layers (64→64 with ReLU, then 64→64). "
  "It has 31,840 parameters. The same weights process the maps of all three methods, and the network is not told which method made a map. "
  "It is trained with the supervised contrastive loss [8]. With unit-norm embeddings <i>z</i>, temperature τ = 0.1, a batch with anchors <i>i</i>, positives <i>P</i>(<i>i</i>) and all other maps <i>A</i>(<i>i</i>),")
EQ("ℓ<sub>i</sub> = −(1/|<i>P</i>(<i>i</i>)|) Σ<sub>p∈P(i)</sub> log [exp(<i>z</i><sub>i</sub>·<i>z</i><sub>p</sub>/τ) / Σ<sub>a∈A(i)</sub> exp(<i>z</i><sub>i</sub>·<i>z</i><sub>a</sub>/τ)],", 3)
P("and the loss is the mean of ℓ<sub>i</sub> over anchors with at least one positive. We tried two labels. With the <i>class label</i>, maps of images with the same predicted class are positives, whichever method made them. "
  "With the <i>image label</i>, only the three maps of one image are positives, which is the usual Siamese pairing. Training used Adam (10<sup>−3</sup>), batch size 64 and seed 0.")
P("<i>Evaluation.</i> We took 60 random test images (seed 42) and cached their three maps from MobileNetV2 (56 of the 60 were classified correctly; 13 classes were predicted). "
  "The images were split into 5 folds by image, so the three maps of an image are never divided between training and test. For each fold an encoder was trained on 48 images and tested on the 12 held-out ones. "
  "For every ordered pair of methods (query → target) and every held-out image, we ranked the target maps of the 12 images by similarity to the query map and recorded whether the nearest one belongs to the same image (top-1), "
  "whether the same image is among the three nearest (top-3), and whether the nearest map has the same predicted class. Chance is computed from the same data: 1/12 for top-1, 3/12 for top-3, "
  "and the share of held-out images with the query’s class for same-class. We report the mean over the six ordered pairs, then the mean and standard deviation over the 5 folds. "
  "Two baselines use the same procedure: an untrained encoder with random weights, and plain correlation, Eq. (2). Plain correlation needs no training, so we also measured it on all 60 images at once (chance 1/60). "
  "The six encoder settings (two labels, 30, 100 and 300 epochs) were all run and all are reported.")
H2("Implementation")
P("Everything ran on one laptop (Apple M2, 8 GB memory). Classifier training and the CAM runs used the Apple GPU through PyTorch 2.12.0 and torchvision 0.27.0; SHAP, LIME and the encoder runs used the CPU. "
  "Caching the maps of 60 images took about 18 minutes. A Python package and a FastAPI web application serve the same pipeline for one uploaded image in about 17 seconds on the CPU. "
  "The source code and the numbers behind every table are at github.com/Shashh-wat/xaiproject.")

# ------------------------------------------------------------ V
H1("Results: Classification")
P(f"With a frozen backbone, MobileNetV2 reached {acc['mobilenet_v2']:.3f} test accuracy and ResNet50 {acc['resnet50']:.3f} ([[T:cls]]). "
  f"The 95% intervals, ±{ci['mobilenet_v2'] * 100:.1f} and ±{ci['resnet50'] * 100:.1f} points, do not overlap. "
  "ResNet50 was still improving when training stopped: its validation accuracy was 0.808, 0.869 and 0.893 over the three epochs, while MobileNetV2 peaked at 0.917 in epoch 2. "
  "The comparison therefore says little about the architectures themselves; it compares two short runs of a trained last layer.")
wide(*T2)
if FT:
    a = FT["accuracy"]; tr5 = FT_HIST["train_acc"][-1]; va5 = FT_HIST["val_acc"][-1]
    chk("ft acc", a, 0.9825, 5e-4); chk("ft val", va5, 0.9826, 5e-4); chk("ft train", tr5, 0.9767, 5e-4)
    P(f"Fine-tuning the last 6 blocks raises MobileNetV2 to {a:.3f} test accuracy (macro-F1 {FT['macro_f1']:.3f}). Training accuracy in the last epoch was {tr5:.3f}, validation accuracy {va5:.3f} and test accuracy {a:.3f}. "
      "Training accuracy is measured on augmented images, so it is not higher than validation accuracy, and validation accuracy was flat from epoch 2 (0.976 to 0.983 over the five epochs). "
      "We see no sign of overfitting, so we did not train longer. Near-duplicate images across the splits would raise all three figures alike and cannot be ruled out (Section III).")
else:
    TODO("fine-tuned accuracy paragraph")
if FT_R:
    ar = FT_R["accuracy"]; trr = FT_R_HIST["train_acc"][-1]; var = FT_R_HIST["val_acc"][-1]
    chk("r50 ft acc", ar, 0.988, 5e-4); chk("r50 ft val", var, 0.990, 5e-4)
    P(f"Fine-tuning layer3 and layer4 of ResNet50 raises it from {acc['resnet50']:.3f} to {ar:.3f} (macro-F1 {FT_R['macro_f1']:.3f}), so the gap to MobileNetV2 in Table II was an effect of the short frozen run. "
      f"In the last epoch training accuracy was {trr:.3f} and validation accuracy {var:.3f}; again there is no sign of overfitting.")
P("Recall is high for most classes and lowest for tomato early blight (0.74 for MobileNetV2, 0.62 for ResNet50; [[T:per_class]]). Class size and recall are not clearly related: the Spearman correlation between test-set class size and recall over the 15 classes is "
  f"{mn(rho['mobilenet_v2'].correlation)} for MobileNetV2 (<i>p</i> = {rho['mobilenet_v2'].pvalue:.2f}) and {mn(rho['resnet50'].correlation)} for ResNet50 (<i>p</i> = {rho['resnet50'].pvalue:.2f}). "
  "With 15 classes this cannot rule out a weak relation.")
if PD_ACC:
    fz, ft = PD_ACC["accuracy_frozen"], PD_ACC["accuracy_ft"]
    chk("pd frozen", fz, 0.2047, 5e-4); chk("pd ft", ft, 0.1784, 5e-4)
    _pp = json.load(open("outputs/review/plantdoc_predictions.json"))
    PRED = {k: max(__import__("collections").Counter(v).values()) / len(v) for k, v in _pp.items()}
    chk("pred share mobilenet frozen", PRED["mobilenet_v2"], 0.52, 5e-3); chk("pred share resnet frozen", PRED["resnet50"], 0.40, 5e-3)
    big = max(PD_ACC["per_class_n"].values()) / PD_ACC["n_images"]
    chk("pd largest class", big, 0.169, 5e-4)
    P(f"On the {PD_ACC['n_images']:,} PlantDoc photographs the frozen MobileNetV2 is right for {fz * 100:.1f}% and the fine-tuned one for {ft * 100:.1f}%. "
      f"The fall from 91.8% and 98.3% on PlantVillage is about {(acc['mobilenet_v2'] - fz) * 100:.0f} and {(FT['accuracy'] - ft) * 100:.0f} points, about as large as the fall in [2] (99.35% to 31.4%). "
      f"The largest class is {big * 100:.1f}% of these images, so the figures are not far above what answering the largest class every time would give, but the networks do not do that: "
      f"the most common answer is tomato late blight for the frozen networks ({PRED['mobilenet_v2']:.0%} and {PRED['resnet50']:.0%} of the images) and tomato early blight for the fine-tuned ones ({PRED['mobilenet_v2_ft']:.0%} and {PRED['resnet50_ft']:.0%}). "
      "Fine-tuning on PlantVillage does not help MobileNetV2 on field photographs. "
      + (f"ResNet50 reaches {PD_R['accuracy_frozen'] * 100:.1f}% frozen and {PD_R['accuracy_ft'] * 100:.1f}% fine-tuned, also near the largest-class figure. " if PD_R else "")
      + "Part of the fall may come from our class matching, which we did not check image by image.")
else:
    TODO("PlantDoc accuracy paragraph")

# ------------------------------------------------------------ VI
H1("Results: Explanations")
H2("Grad-CAM across the two networks")
P("Over the 75 test images the mean IoU between the Grad-CAM maps of the two networks is 0.435 (median 0.452, standard deviation 0.193, range 0.015 to 0.81). "
  "Fig. 2 shows one leaf where both networks look at the lesion and the overlap is 0.67. On the 67 images that both networks classify correctly the mean is 0.456; "
  "on the 8 images where at least one is wrong it is 0.259. Eight images are too few to treat the second figure as a result. "
  "By class, the lowest mean is for tomato bacterial spot (0.152) and the highest for potato late blight (0.588), with 5 images per class. "
  "The two networks agree on part of the evidence, not on all of it.")
FIG("report/figures/gradcam_example.png", "Grad-CAM of both networks on one test leaf.")
H2("Stability under image changes")
P("[[T:changes]] and Fig. 3 give all values. Blur and noise raise the share of changed predictions steadily with strength. At the mildest non-zero strength of each change, 5% to 30% of predictions change, "
  "yet the mean IoU of the Grad-CAM map with the original is already between 0.44 and 0.55; at the strongest strengths it is between 0.07 and 0.24. "
  "So a mild change moves the heat map in most images even when the predicted class stays the same. The two networks behave alike with two exceptions. "
  "ResNet50 changes its prediction more often under occlusion (0.30, 0.35 and 0.60 at 0.1, 0.2 and 0.3 of the area, against 0.10, 0.30 and 0.25), "
  "and at the darkest setting its Grad-CAM map has almost no overlap with the original (IoU 0.07, against 0.24 for MobileNetV2), with 0.90 of its predictions changed. "
  "With 20 images, each share moves in steps of 0.05 and differences below about 0.2 should not be read as real. "
  "")
WFIG("report/figures/robustness.png", "Share of predictions that change, and Grad-CAM IoU with the unchanged image, against the strength of each image change (20 test images per network).", scale=0.8)
wide(*T3)
H2("Sanity check")
P("Fig. 4 shows the maps for one image. The rank correlation between the maps of consecutive steps is 0.014, 0.366, 0.340, −0.293 and 0.040. "
  "The map already differs from the trained one after the output-side 20% of the layers are re-initialized, which is what the test expects if the map depends on the learned weights. "
  "The values are not monotone and come from one image and one network, so the check does not show more than that.")
WFIG("docs/figures/sanity_mobilenet_v2.png", "Grad-CAM for one image as more layers are re-initialized (output side first): trained network, then 20% to 100%.")
H2("Score-CAM, Eigen-CAM and fine-tuning: stability")
if os.path.exists("outputs/review/stability_mobilenet_v2_ft_scorecam.csv"):
    V = {(t, m, k): stab(t, m, S) for t in ("", "_ft") for m in CAMN for k, S in (("mild", MILD), ("strong", STRONG))}
    FL = {(t, m): stab(t, m, MILD, "flip_rate") for t in ("", "_ft") for m in CAMN}
    chk("stab gradcam mild", V["", "gradcam", "mild"], 0.50, 5e-3); chk("stab scorecam mild", V["", "scorecam", "mild"], 0.62, 5e-3)
    chk("stab ft gradcam mild", V["_ft", "gradcam", "mild"], 0.62, 5e-3); chk("stab ft scorecam mild", V["_ft", "scorecam", "mild"], 0.53, 5e-3)
    rows6 = [[CAMN[m]] + [f"{V[t, m, k]:.2f}" for t in ("", "_ft") for k in ("mild", "strong")] for m in CAMN]
    for x in TBL("Mean IoU with the unchanged image, three CAM methods", [60, 45, 46, 45, 47],
                 [["Method", ("MobileNetV2, frozen", 2), ("MobileNetV2, fine-tuned", 2)], ["", "Mildest", "Strongest", "Mildest", "Strongest"]], rows6,
                 note="20 test images; mean over the five changes at their mildest (blur 0.2, noise 0.05, occlusion 0.1, brightness \u00b10.3) and strongest strength.",
                 aligns=["start", "end", "end", "end", "end"], hsize=14):
        add(x)
    fl = [FL[t, m] for t in ("", "_ft") for m in CAMN]
    P("[[T:stab]] repeats the change test for Score-CAM and Eigen-CAM and for the fine-tuned network. "
      f"On the frozen network, Score-CAM and Eigen-CAM maps move less than Grad-CAM at both ends ({V['', 'scorecam', 'mild']:.2f} and {V['', 'eigencam', 'mild']:.2f} against {V['', 'gradcam', 'mild']:.2f} at the mildest strengths; "
      f"{V['', 'scorecam', 'strong']:.2f} and {V['', 'eigencam', 'strong']:.2f} against {V['', 'gradcam', 'strong']:.2f} at the strongest). "
      f"After fine-tuning, Grad-CAM rises to {V['_ft', 'gradcam', 'mild']:.2f} and {V['_ft', 'gradcam', 'strong']:.2f} and Eigen-CAM to {V['_ft', 'eigencam', 'mild']:.2f} and {V['_ft', 'eigencam', 'strong']:.2f}, "
      f"but Score-CAM falls to {V['_ft', 'scorecam', 'mild']:.2f} and {V['_ft', 'scorecam', 'strong']:.2f}, so the order of the methods is not the same for the two networks. "
      f"The share of predictions that change at the mildest strengths is {min(fl):.2f} to {max(fl):.2f} in all six cases. "
      "With 20 images and one fine-tuning run, we cannot tell whether the differences between methods or between networks are larger than chance. "
      "What the table does show is that none of the three maps is fixed under mild changes.")
    if os.path.exists("outputs/review/stability_resnet50_ft_gradcam.csv"):
        def stab_r(tag, S, col="mean_iou"):
            d = pd.read_csv(f"outputs/review/stability_resnet50{tag}_gradcam.csv")
            return float(sum(d[(d.perturbation == k) & ((d.severity - v).abs() < 1e-9)][col].iloc[0] for k, v in S) / len(S))
        chk("r50 mild", stab_r("", MILD), 0.47, 5e-3); chk("r50 ft mild", stab_r("_ft", MILD), 0.67, 5e-3)
        P(f"For ResNet50 we ran Grad-CAM only. Fine-tuning raises the mean IoU with the unchanged image from {stab_r('', MILD):.2f} to {stab_r('_ft', MILD):.2f} at the mildest strengths and from {stab_r('', STRONG):.2f} to {stab_r('_ft', STRONG):.2f} at the strongest, "
          f"and lowers the share of predictions that change at the mildest strengths from {stab_r('', MILD, 'flip_rate'):.2f} to {stab_r('_ft', MILD, 'flip_rate'):.2f}. "
          "The same direction as for MobileNetV2, with the same limits: 20 images and one run.")
else:
    TODO("stability table and text (needs stability_mobilenet_v2_ft_scorecam.csv)")
H2("Do the methods agree?")
P("[[T:corr]] gives plain correlation of the 64 × 64 maps over the 60 images. The maps of one image are correlated more than maps of different images for every pair, by very different amounts. "
  "Grad-CAM and LIME are clearly linked: 0.231 for the same image against 0.091 for different images, and the nearest LIME map to a Grad-CAM map belongs to the same image 8.3% of the time against 1.7% by chance. "
  "Grad-CAM and SHAP are linked weakly (0.139 against 0.108). SHAP and LIME hardly at all (0.039 against 0.031). Even for the best pair, the right image is first in 8 of 100 cases. "
  f"The nearest map has the same predicted class in {cls_avg * 100:.1f}% of cases on average, against 8.7% by chance, so the maps identify the image more than the disease.")
for x in T4: add(x)
P(f"With {A300['n_images']} images the pattern is the same. Grad-CAM and LIME: {GL['pearson_same_image']:.3f} for the same image against {GL['pearson_other_images']:.3f} for other images. "
  f"Grad-CAM and SHAP: {GS['pearson_same_image']:.3f} against {GS['pearson_other_images']:.3f}. SHAP and LIME: {SL['pearson_same_image']:.3f} against {SL['pearson_other_images']:.3f}. "
  f"Grad-CAM and Eigen-CAM: {GE['pearson_same_image']:.3f} against {GE['pearson_other_images']:.3f}. "
  f"For Grad-CAM and LIME the nearest map is the same image in {GL['top1_same_image'] * 100:.1f}% of cases, against {A300['chance_top1'] * 100:.2f}% by chance among {A300['n_images']} candidates. "
  "Grad-CAM and LIME remain the strongest link of the three, and SHAP and LIME the weakest.")
AG = jload("outputs/review/agreement_pv_base.json")
if AG:
    pr = {k: v for k, v in AG["pairs"].items() if "ig" not in k.split("-")}
    cam = [pr[k] for k in ("gradcam-scorecam", "gradcam-eigencam", "scorecam-eigencam")]
    new_ = [pr[k] for k in ("scorecam-shap", "scorecam-lime", "eigencam-shap", "eigencam-lime")]
    chk("ag gradcam-lime", pr["gradcam-lime"]["pearson_same_image"], 0.231, 5e-4); chk("ag scorecam-eigencam", pr["scorecam-eigencam"]["pearson_same_image"], 0.714, 5e-4)
    P("[[T:agree3]] (Section VI-G) adds Score-CAM and Eigen-CAM to the same 60 images. The three CAM methods agree with each other most "
      f"({min(c['pearson_same_image'] for c in cam):.2f} to {max(c['pearson_same_image'] for c in cam):.2f} for the same image), "
      f"but their maps are also correlated across different images ({min(c['pearson_other_images'] for c in cam):.2f} to {max(c['pearson_other_images'] for c in cam):.2f}). "
      "A likely reason is that all three put weight near the centre of the leaf. "
      f"Score-CAM and Eigen-CAM link to SHAP and LIME no better than Grad-CAM does: {min(c['pearson_same_image'] for c in new_):.2f} to {max(c['pearson_same_image'] for c in new_):.2f} for the same image "
      f"against {min(c['pearson_other_images'] for c in new_):.2f} to {max(c['pearson_other_images'] for c in new_):.2f} for other images, while Grad-CAM and LIME give 0.231 against 0.091. "
      "So the weak agreement is not removed by using these two methods. Eigen-CAM does not depend on the class, so it does not show evidence for the predicted class in the sense the other maps do.")
else:
    TODO("agreement with Score-CAM and Eigen-CAM (needs agreement_pv_base.json)")
if AG and "shap-ig" in AG["pairs"]:
    ig = {k: v for k, v in AG["pairs"].items() if "ig" in k.split("-")}
    chk("ig shap same", ig["shap-ig"]["pearson_same_image"], 0.513, 5e-4); chk("ig shap top1", ig["shap-ig"]["top1_same_image"], 0.983, 5e-4)
    oth = [ig[k] for k in ("gradcam-ig", "scorecam-ig", "eigencam-ig")]
    P("Integrated Gradients, run on the same 60 images, matches SHAP closely: "
      f"{ig['shap-ig']['pearson_same_image']:.3f} for the same image against {ig['shap-ig']['pearson_other_images']:.3f} for other images, "
      f"and the nearest SHAP map is the same image for {round(ig['shap-ig']['top1_same_image'] * 60)} of 60 images (chance {AG['chance_top1']:.3f}). "
      f"It links only weakly to the CAM methods ({min(c['pearson_same_image'] for c in oth):.2f} to {max(c['pearson_same_image'] for c in oth):.2f} against {min(c['pearson_other_images'] for c in oth):.2f} to {max(c['pearson_other_images'] for c in oth):.2f} for other images) "
      f"and not at all to LIME ({ig['lime-ig']['pearson_same_image']:.3f} against {ig['lime-ig']['pearson_other_images']:.3f}). "
      "The close match with SHAP is expected: the shap library describes its GradientExplainer as an extension of Integrated Gradients. "
      "It also shows that our SHAP maps carry the same signal as a method with no random samples, which the run-to-run differences of SHAP alone could not show.")
H2("A learned link")
P("[[T:enc]] gives the cross-validated results. None of the six encoder settings is clearly better than the untrained encoder. Top-1 same-image matching is 0.075 to 0.117 for the trained encoders against 0.092 ± 0.030 untrained, "
  "and the differences are smaller than the fold-to-fold spread. All six are below plain correlation (0.192 ± 0.032), and the best encoder result in top-3 (0.286) is below correlation (0.406). "
  "On the training images themselves the encoder reaches a top-1 same-image rate of only 0.05, so it is under-fitted and not over-fitted: the training loss falls from 4.72 to 4.02 in 100 epochs and the held-out loss moves from 3.56 to 3.64.")
for x in T5: add(x)
P("Fig. 5 shows why. The embeddings of the maps group by method, not by class and not by image. The network learned to tell Grad-CAM, SHAP and LIME maps apart, which is the opposite of the intended use. "
  "On one demonstration image the cosine similarities of the encoder’s embeddings were between 0.83 and 0.94 for all three pairs, while the correlations of the same maps were between 0.13 and 0.45.")
WFIG("docs/figures/correlation_tsne_mobilenet_v2.png", "t-SNE of the embeddings of all 180 maps from the encoder trained with the class label (fold 4). Left: coloured by method. Right: coloured by predicted class.", scale=0.8)
H2("Field photographs and the fine-tuned network")
AGS = {n: jload(f"outputs/review/agreement_{n}.json") for n in ("pvall_base", "pvall_ft", "pdall_base", "pdall_ft")}
if all(AGS.values()):
    def ge(n): return AGS[n]["pairs"]["gradcam-eigencam"]
    chk("pvall base same", ge("pvall_base")["pearson_same_image"], 0.532, 5e-4); chk("pdall ft same", ge("pdall_ft")["pearson_same_image"], 0.358, 5e-4)
    lab = {"pvall_base": "PlantVillage test, frozen", "pvall_ft": "PlantVillage test, fine-tuned", "pdall_base": "PlantDoc, frozen", "pdall_ft": "PlantDoc, fine-tuned"}
    rows8 = [[lab[n], f"{AGS[n]['n_images']:,}", f"{AGS[n]['accuracy_on_images']:.3f}", f"{ge(n)['pearson_same_image']:.3f}", f"{ge(n)['pearson_other_images']:.3f}",
              f"{ge(n)['top1_same_image']:.3f}", f"{AGS[n]['chance_top1']:.4f}"] for n in lab]
    for x in TBL("Grad-CAM and Eigen-CAM maps on every image", [70, 24, 27, 30, 30, 32, 30],
                 [["Images, network", "n", "Acc.", "Same image", "Other images", "Top-1 same", "Chance"]], rows8,
                 note="Pearson correlation of the 64 \u00d7 64 Grad-CAM and Eigen-CAM maps (same image; mean over different images). Top-1: the nearest Eigen-CAM map to a Grad-CAM map is the same image.",
                 aligns=["start"] + ["end"] * 6, hsize=14):
        add(x)
    gap = {n: ge(n)["pearson_same_image"] - ge(n)["pearson_other_images"] for n in lab}
    P("Grad-CAM and Eigen-CAM are cheap enough to run on every image, so [[T:all]] compares them on all 3,094 PlantVillage test images and all 1,407 PlantDoc photographs. "
      f"On PlantVillage the maps of the frozen network correlate {ge('pvall_base')['pearson_same_image']:.3f} for the same image against {ge('pvall_base')['pearson_other_images']:.3f} for other images; after fine-tuning, "
      f"{ge('pvall_ft')['pearson_same_image']:.3f} against {ge('pvall_ft')['pearson_other_images']:.3f}. On PlantDoc photographs the maps of the frozen network hardly agree "
      f"({ge('pdall_base')['pearson_same_image']:.3f} against {ge('pdall_base')['pearson_other_images']:.3f}), and those of the fine-tuned network agree less than on PlantVillage "
      f"({ge('pdall_ft')['pearson_same_image']:.3f} against {ge('pdall_ft')['pearson_other_images']:.3f}). "
      f"The part of the agreement that belongs to the image (same minus other) is smaller on PlantDoc for the frozen network ({gap['pdall_base']:.3f} against {gap['pvall_base']:.3f}) and about the same for the fine-tuned one ({gap['pdall_ft']:.3f} against {gap['pvall_ft']:.3f}). "
      f"The networks are right for only {AGS['pdall_ft']['accuracy_on_images'] * 100:.0f}% to {AGS['pdall_base']['accuracy_on_images'] * 100:.0f}% of the PlantDoc images, and Eigen-CAM does not depend on the class, "
      "so we cannot say whether the lower agreement comes from the photographs or from wrong predictions.")
else:
    TODO("all-image agreement table and text (needs agreement_pvall_*.json, agreement_pdall_*.json)")
A3 = {n: jload(f"outputs/review/agreement_{n}.json") for n in ("pv_base", "pv_ft", "pd_base")}
if all(A3.values()) and all("shap-lime" in A3[n]["pairs"] for n in A3):
    NM = {"gradcam": "Grad-CAM", "scorecam": "Score-CAM", "eigencam": "Eigen-CAM", "shap": "SHAP", "lime": "LIME"}
    keys = sorted((k for k in A3["pv_base"]["pairs"] if "ig" not in k.split("-")), key=lambda k: -A3["pv_base"]["pairs"][k]["pearson_same_image"])
    f3 = lambda x: f"{x:.3f}".replace("-", "\u2212")
    rows9 = [[" \u2013 ".join(NM[x] for x in k.split("-"))] + [f3(A3[n]["pairs"][k][c]) for n in ("pv_base", "pv_ft", "pd_base")
             for c in ("pearson_same_image", "pearson_other_images", "top1_same_image")] for k in keys]
    chk("a3 pd gradcam-lime", A3["pd_base"]["pairs"]["gradcam-lime"]["pearson_same_image"], 0.144, 5e-4)
    chk("a3 ft gradcam-scorecam", A3["pv_ft"]["pairs"]["gradcam-scorecam"]["pearson_same_image"], 0.878, 5e-4)
    wide(*TBL("All pairs of five methods on 60 images, three settings", [96] + [45] * 9,
              [["Pair", ("PlantVillage, frozen", 3), ("PlantVillage, fine-tuned", 3), ("PlantDoc, frozen", 3)], [""] + ["Same", "Other", "Top-1"] * 3], rows9,
              note=f"Pearson correlation of the 64 \u00d7 64 maps, same image and mean over different images; Top-1: the nearest map among 60 is the same image (chance {A3['pv_base']['chance_top1']:.3f}). "
                   f"MobileNetV2 is right for {A3['pv_base']['accuracy_on_images'] * 100:.0f}%, {A3['pv_ft']['accuracy_on_images'] * 100:.0f}% and {A3['pd_base']['accuracy_on_images'] * 100:.0f}% of the 60 images.",
              aligns=["start"] + ["end"] * 9, hsize=14))
    pb, pf, pdd = (A3[n]["pairs"] for n in ("pv_base", "pv_ft", "pd_base"))
    sl = ["scorecam-shap", "scorecam-lime", "eigencam-shap", "eigencam-lime", "gradcam-shap", "gradcam-lime"]
    P("[[T:agree3]] gives all ten pairs for the same 60 images in three settings. "
      f"After fine-tuning, the CAM methods agree more with each other (Grad-CAM and Score-CAM {pf['gradcam-scorecam']['pearson_same_image']:.3f} against {pb['gradcam-scorecam']['pearson_same_image']:.3f}) "
      f"and find the same image more often ({pf['gradcam-scorecam']['top1_same_image']:.3f} against {pb['gradcam-scorecam']['top1_same_image']:.3f}), "
      f"but their links to SHAP and LIME stay weak ({min(pf[k]['pearson_same_image'] for k in sl):.2f} to {max(pf[k]['pearson_same_image'] for k in sl):.2f} for the same image, "
      f"{min(pf[k]['pearson_other_images'] for k in sl):.2f} to {max(pf[k]['pearson_other_images'] for k in sl):.2f} for other images; SHAP and LIME {pf['shap-lime']['pearson_same_image']:.3f}). "
      "So fine-tuning makes the CAM methods more consistent with each other and does not remove the weak agreement with SHAP and LIME.")
    oth = [v["pearson_other_images"] for v in pdd.values()]
    P(f"On PlantDoc photographs the correlation between the maps of different images falls to about zero for every pair ({f3(min(oth))} to {f3(max(oth))}, against "
      f"{min(v['pearson_other_images'] for v in pb.values()):.2f} to {max(v['pearson_other_images'] for v in pb.values()):.2f} on PlantVillage). "
      "A likely reason is that PlantVillage leaves sit in the centre of the frame and field photographs do not. "
      f"What belongs to the image remains for some pairs (Grad-CAM and LIME {pdd['gradcam-lime']['pearson_same_image']:.3f} against {pdd['gradcam-lime']['pearson_other_images']:.3f}; "
      f"Grad-CAM and Score-CAM {pdd['gradcam-scorecam']['pearson_same_image']:.3f} against {pdd['gradcam-scorecam']['pearson_other_images']:.3f}), "
      f"but the pairs with SHAP stay near zero ({min(pdd[k]['pearson_same_image'] for k in ('gradcam-shap', 'scorecam-shap', 'eigencam-shap', 'shap-lime')):.2f} to "
      f"{max(pdd[k]['pearson_same_image'] for k in ('gradcam-shap', 'scorecam-shap', 'eigencam-shap', 'shap-lime')):.2f}) and Grad-CAM and Eigen-CAM do not agree ({f3(pdd['gradcam-eigencam']['pearson_same_image'])}). "
      f"The network is right for {A3['pd_base']['accuracy_on_images'] * 100:.0f}% of these 60 photographs, so most of these maps explain wrong predictions.")
else:
    TODO("three-setting agreement table (needs agreement_pv_base/pv_ft/pd_base with all five methods)")

# ------------------------------------------------------------ VII
H1("Discussion")
P("<i>What the results support.</i> Both networks give usable baselines on PlantVillage. Their Grad-CAM maps overlap only partly (0.435) and move under mild image changes (about 0.5), "
  "so a single map should not be read as a fixed reason for a prediction. Among the explanation methods, Grad-CAM and LIME point at similar places on the same image, Grad-CAM and SHAP slightly, SHAP and LIME almost not at all. "
  "A likely reason is scale: Grad-CAM comes from a 7 × 7 grid and LIME from superpixels, so both are coarse, while the SHAP maps vary from pixel to pixel.")
P("<i>What they do not support.</i> They do not show that a learned encoder links the methods. At this data size it did not beat plain correlation, and it learned to separate the methods instead. "
  "Likely causes are the small training set (48 images per fold), the noise in the SHAP maps (50 samples and 30 background images), and the fact that telling methods apart is easier than finding what they share.")
P("<i>Fine-tuning and field photographs.</i> Fine-tuning raises test accuracy by 6 points for MobileNetV2 and 10 for ResNet50 and, in our runs, the stability of the Grad-CAM map under image changes. "
  "It makes Grad-CAM agree more with Score-CAM and Eigen-CAM, but it leaves the agreement with SHAP and LIME weak, and it does not clearly help on field photographs. "
  "There the networks are right for 18% to 25% of the images, the correlation between the maps of different images falls to about zero, and the pairs with SHAP stay near zero. "
  "Accuracy and explanation agreement on curated images therefore say little about field use, which is consistent with the fall reported in [2].")
P("<i>Which method for use.</i> Our data does not show that one method is the most reliable: no method was compared with the diseased region, and agreement between methods is not correctness. "
  "If one must be chosen for practice, we would start with Grad-CAM. It takes about 0.3 seconds per image on the Apple GPU, against about 4.5 seconds for Score-CAM, it uses no random samples, "
  "and it is the method we checked with the weight-randomization test. Score-CAM moved less than Grad-CAM under image changes on the frozen network but not on the fine-tuned one ([[T:stab]]), "
  "so we cannot say it is more stable. SHAP is the least suitable of the three on our evidence: its maps change from run to run and agree least with the others.")
P("<i>Expert-annotated regions.</i> A map can be scored directly against a region marked by an expert, for example by the share of the map inside the lesion or by IoU with the mask. "
  "PlantSeg [18] gives pixel-level disease masks for 11,458 field images in 115 disease categories, checked by expert pathologists. "
  "Paul et al. [19] scored Grad-CAM maps against expert-annotated regions with the Pointing Game on 50 validation images of papaya leaves and report 87.3% for their layer-wise Grad-CAM. "
  "This kind of test can work for our setting. PlantVillage has no such masks and we had no expert time, so we did not do it. "
  "It would show whether a map lands on the lesion, not whether the network used the lesion, so it complements the checks here and does not replace them.")
P("<i>Threats to validity.</i> The samples are limited: 300 images for the SHAP and LIME agreement tests of the frozen network and 60 for the other settings, 20 for stability, 75 for overlap and one for the sanity check, with one split and one seed for each classifier. "
  "SHAP is random: on one image the Grad-CAM–SHAP correlation was 0.17 in one run and 0.19 in another. Only MobileNetV2 was used for the agreement tests, and Integrated Gradients was run on the 60 PlantVillage images only. "
  "The PlantVillage photographs are on plain backgrounds, and the PlantDoc test depends on how we matched its classes to ours. "
  "Keeping only positive evidence at 64 × 64 discards evidence against the class and fine detail. "
  "An earlier run used wrong SHAP maps: the installed shap version returns values in a different array layout, and our first code read them as horizontal stripes. "
  "We found this because the encoder was at chance. The code now checks the shape, and all results here use the corrected maps.")

# ------------------------------------------------------------ VIII
H1("Conclusion")
P("We trained two CNNs on a 15-class PlantVillage copy (test accuracy 0.918 and 0.889 with a frozen backbone, 0.983 and 0.988 fine-tuned), explained them with Grad-CAM, SHAP and LIME, "
  "and measured how the explanations relate. The Grad-CAM maps of the two networks overlap by 0.435 and change visibly under mild image changes. Grad-CAM and LIME maps of the same prediction are correlated "
  f"({GL['pearson_same_image']:.2f} against {GL['pearson_other_images']:.2f} for different images), Grad-CAM and SHAP weakly, SHAP and LIME barely. Score-CAM, Eigen-CAM and fine-tuning do not strengthen it; Integrated Gradients matches SHAP closely and nothing else. A Siamese encoder with a supervised contrastive loss did not improve on plain correlation on unseen images. "
  "On field photographs accuracy fell to 18% to 25% and the agreement between methods fell to about zero.")

# ------------------------------------------------------------ refs
add(para("Heading5", "References"))
REFS = [
    'D. P. Hughes and M. Salathé, “An open access repository of images on plant health to enable the development of mobile disease diagnostics,” arXiv:1511.08060, 2015.',
    'S. P. Mohanty, D. P. Hughes, and M. Salathé, “Using deep learning for image-based plant disease detection,” arXiv:1604.03169, 2016.',
    'R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, “Grad-CAM: Visual explanations from deep networks via gradient-based localization,” in <i>Proc. IEEE Int. Conf. Comput. Vis. (ICCV)</i>, 2017; arXiv:1610.02391.',
    'M. T. Ribeiro, S. Singh, and C. Guestrin, “‘Why should I trust you?’: Explaining the predictions of any classifier,” arXiv:1602.04938, 2016.',
    'S. M. Lundberg and S.-I. Lee, “A unified approach to interpreting model predictions,” in <i>Adv. Neural Inf. Process. Syst. (NIPS)</i>, 2017; arXiv:1705.07874.',
    'J. Adebayo, J. Gilmer, M. Muelly, I. Goodfellow, M. Hardt, and B. Kim, “Sanity checks for saliency maps,” arXiv:1810.03292, 2018.',
    'J. Bromley, I. Guyon, Y. LeCun, E. Säckinger, and R. Shah, “Signature verification using a ‘Siamese’ time delay neural network,” in <i>Adv. Neural Inf. Process. Syst. (NIPS)</i>, vol. 6, 1993, pp. 737–744.',
    'P. Khosla <i>et al.</i>, “Supervised contrastive learning,” arXiv:2004.11362, 2020.',
    'emmarex, “PlantVillage dataset,” Kaggle. [Online]. Available: https://www.kaggle.com/datasets/emmarex/plantdisease (accessed Sep. 2026).',
    'M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, “MobileNetV2: Inverted residuals and linear bottlenecks,” in <i>Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)</i>, 2018, pp. 4510–4520.',
    'K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” arXiv:1512.03385, 2015.',
    'J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, “ImageNet: A large-scale hierarchical image database,” in <i>Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)</i>, 2009, pp. 248–255.',
    'D. P. Kingma and J. Ba, “Adam: A method for stochastic optimization,” in <i>Proc. Int. Conf. Learn. Represent. (ICLR)</i>, 2015.',
    'J. Gildenblat and contributors, “PyTorch library for CAM methods,” GitHub, 2021. [Online]. Available: https://github.com/jacobgil/pytorch-grad-cam',
    'H. Wang <i>et al.</i>, “Score-CAM: Score-weighted visual explanations for convolutional neural networks,” in <i>Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. Workshops (CVPRW)</i>, 2020; arXiv:1910.01279.',
    'M. B. Muhammad and M. Yeasin, “Eigen-CAM: Class activation map using principal components,” arXiv:2008.00299, 2020.',
    'D. Singh, N. Jain, P. Jain, P. Kayal, S. Kumawat, and N. Batra, “PlantDoc: A dataset for visual plant disease detection,” in <i>Proc. 7th ACM IKDD CoDS and 25th COMAD</i>, 2020, pp. 249–253.',
    'T. Wei, Z. Chen, X. Yu, S. Chapman, P. Melloy, and Z. Huang, “PlantSeg: A large-scale in-the-wild dataset for plant disease segmentation,” arXiv:2409.04038, 2024.',
    'A. A. Paul, S. M. Tawhid, A. K. Mohim, and D. Nandi, “Explainable hybrid CNN-Transformer framework for papaya leaf disease classification with layer-wise Grad-CAM analysis,” <i>AIUB J. Sci. Eng.</i>, vol. 24, no. 2, pp. 156–166, 2026.',
    'M. Sundararajan, A. Taly, and Q. Yan, \u201cAxiomatic attribution for deep networks,\u201d in <i>Proc. Int. Conf. Mach. Learn. (ICML)</i>, 2017; arXiv:1703.01365.',
]
for r in REFS:
    add(para("references", r))
