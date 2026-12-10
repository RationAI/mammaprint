# Literature table, 10 December 2026

Fifty papers from three groups, each summarized in one row with the same columns, and 50 distinct ideas from them registered as planned experiments. The register record is [MP-LIT-TABLE-20261210](../index.html#MP-LIT-TABLE-20261210).

- [papers.csv](papers.csv) and [papers.jsonl](papers.jsonl): one row per paper, 44 columns.
- [ideas.jsonl](ideas.jsonl): consolidated ideas, source papers, register coverage, related experiments and the planned experiment ID.
- [dropped-ideas.jsonl](dropped-ideas.jsonl): raw ideas not carried forward, with the reason.

## Method

Three agents searched OpenAlex, Semantic Scholar and arXiv, one for each group of papers. Each search started from the papers the register already cites. The selection took 17 papers from group A, 17 from group B and 16 from group C. One agent per paper read the full text and filled the row. Cells say `not reported` when the paper is silent. The same agent listed every idea as a change from our setting to the paper's setting. A consolidation agent merged the 467 raw ideas into 50 testable settings. One agent per idea then compared that idea with the register and code and drafted a planned card against E563, the H-optimus-1 L1 CM5 residual90 ridge.

Groups: **A** MammaPrint, genomic assays and gene expression from H&E; **B** Breast cancer computational pathology; **C** General digital pathology methods.

## Columns

`paper_id`, `tier`, `title`, `first_author`, `year`, `venue`, `doi_or_arxiv`, `url`, `fulltext_read`, `task`, `target_label`, `label_type`, `cohorts`, `external_validation`, `specimen`, `magnification_mpp`, `tile_size_px`, `tile_sampling`, `tissue_mask_tile_selection`, `qc_artifacts`, `stain_norm_augmentation`, `encoder`, `encoder_training`, `feature_dim`, `aggregator`, `head`, `loss`, `multitask_auxiliary`, `training_details`, `validation_scheme`, `multiscale_context`, `clinical_fusion`, `metrics_reported`, `headline_result`, `baselines_compared`, `key_ablations`, `interpretability`, `code_available`, `weights_available`, `license`, `limitations`, `relevance_to_mammaprint`, `extraction_confidence`, `notes`

## Papers

| ID | Group | Year | Paper | Encoder | Aggregator | Relevance |
|---|---|---|---|---|---|---|
| P01 | A | 2025 | [Predicting MammaPrint Recurrence Risk from Breast Cancer Pathological Images Using a Weakly Supervised Transformer](https://pmc.ncbi.nlm.nih.gov/articles/PMC12822445/) | UNI (ViT-L/16, DINOv2 SSL on Mass-100K) for main model; ablation with Prov-GigaPath, Virch | Agent-attention transformer: Linear(1024->256)+ReLU, 2D fixed sin-cos absolute PE on tile  | 5 |
| P02 | A | 2023 | [Integration of clinical features and deep learning on pathology for the prediction of breast cancer recurrence assays and risk of recurrence](https://pmc.ncbi.nlm.nih.gov/articles/PMC10104799/) | Xception CNN pretrained on ImageNet (Keras/Slideflow), global average pooling, 1 hidden FC | Tile-level weak supervision (slide label copied to every tile); patient score = average of | 3 |
| P03 | A | 2026 | [Multi-modal AI for comprehensive breast cancer prognostication](https://pmc.ncbi.nlm.nih.gov/articles/PMC13338129/) | Kestrel (in-house, proprietary): ViT-L, 303M params, DINOv2 (DINO + iBOT) SSL on 400M patc | Two families. (1) Parameterless mean or max pooling of patch embeddings, then an FFN with  | 2 |
| P04 | A | 2026 | [An Artificial Intelligence (AI) model integrating multiscale foundation model histopathology representations with molecular and clinical features predicts early and late distant recurrence in TAILORx](https://www.nature.com/articles/s41523-026-01022-y) | Tile: CTransPath (CNN + Swin-T hybrid, SSL on TCGA+PAIP), 768-d. Slide: in-house LACTOSE = | Projection to 256-d -> 2 Transformer encoder layers (8 heads, FF 768) -> gated attention p | 3 |
| P05 | A | 2026 | [Histology-Derived Signatures Predict Recurrence Risk and Chemotherapy Benefit in Randomized Trials of Early Breast Cancer](https://www.medrxiv.org/content/medrxiv/early/2026/04/24/2026.04.23.26351499.full.pdf) | UNI (ViT-L/16, DINOv2 SSL on Mass-100K; Chen et al. Nat Med 2024) via Slideflow. Repo also | Transformer MIL ('bistro.transformer', Wagner et al. Cancer Cell 2023) implemented in Slid | 2 |
| P06 | A | 2026 | [An artificial intelligence-driven predictive model for EPclin risk assessment (ENDOPREDICT test) in HER2-negative luminal breast cancer](https://www.nature.com/articles/s41598-026-80438-9) | ResNet50 pretrained on ImageNet; output of global average pooling layer | Attention MIL: Conv1D -> PReLU -> Dropout -> FC -> PReLU -> Dropout, then attention module | 2 |
| P07 | A | 2024 | [Digital profiling of gene expression from histology images with linearized attention](https://pmc.ncbi.nlm.nih.gov/articles/PMC11564640/) | UNI (ViT-L/16, DINOv2 on Mass-100K, 1024-d) for SEQUOIA; ResNet-50 ImageNet (2048-d) as be | Linearized transformer ('tformer-lin'/ViS) over 100 k-means cluster-mean tokens: 6 blocks, | 3 |
| P08 | A | 2025 | [Predicting Nottingham grade in breast cancer digital pathology using a foundation model](https://pmc.ncbi.nlm.nih.gov/articles/PMC12008962/) | UNI (ViT-L/16, DINOv2 SSL on Mass-100K pathology images), compared with ImageNet ResNet-18 | ACMIL (Attention-Challenging MIL: multi-branch gated attention + stochastic top-K instance | 2 |
| P09 | A | 2021 | [Collagen fiber orientation disorder from H&E images is prognostic for early stage breast cancer: clinical trial validation](https://pmc.ncbi.nlm.nih.gov/articles/PMC8346522/) | No deep tile encoder for prediction. Handcrafted: derivative-of-Gaussian (Griffin et al.)  | Mean of per-neighbourhood CFOD-TS entropy over all valid neighbourhoods (whole tumour, or  | 2 |
| P10 | A | 2024 | [A panoptic segmentation dataset and deep-learning approach for explainable scoring of tumor-infiltrating lymphocytes](https://pmc.ncbi.nlm.nih.gov/articles/PMC11213912/) | Two parallel U-Nets (depth 5), trained from scratch on PanopTILs (no foundation model); Ho | Hand-crafted concept-bottleneck aggregation: global sums of TIL counts and stromal area/ce | 2 |
| P11 | A | 2026 | [Prediction of OncotypeDX recurrence score using hematoxylin and eosin-stained whole slide images](https://pmc.ncbi.nlm.nih.gov/articles/PMC13385769/) | Prov-GigaPath tile encoder (ViT-g/14, DINOv2 SSL on ~1.3B tiles from 171,189 Providence sl | Pretrained Prov-GigaPath slide encoder: 12-layer, 768-d LongNet (dilated attention) transf | 4 |
| P12 | A | 2025 | [Multimodal histopathologic models stratify hormone receptor-positive early breast cancer](https://pmc.ncbi.nlm.nih.gov/articles/PMC11873197/) | CTransPath (Swin-Transformer + CNN, SRCL self-supervised on ~30k WSIs from TCGA/PAIP) | Transformer MIL (Wagner et al. CRC model): FC 768->512 + ReLU, 2 PyTorch TransformerEncode | 4 |
| P13 | A | 2026 | [Deep learning on histopathological images to predict breast cancer recurrence risk and chemotherapy benefit: a multicentre, model development and validation study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12989675/) | Prov-GigaPath tile encoder (ViT-giant, DINOv2 SSL on 1.3B 256px tiles from 171,189 WSIs, P | Fine-tuned Prov-GigaPath LongNet slide transformer (12 layers, 768-d, CLS-token pooling, p | 5 |
| P14 | A | 2024 | [Regression-based Deep-Learning predicts molecular biomarkers from pathology slides](https://pmc.ncbi.nlm.nih.gov/articles/PMC10858881/) | RetCCL: ImageNet-initialised ResNet50 fine-tuned by retrieval-based clustering-guided cont | attMIL (Ilse et al. 2018 attention MIL; attention component unchanged, embedding-level att | 3 |
| P15 | A | 2025 | [Computational Pathology for Accurate Prediction of Breast Cancer Recurrence: Development and Validation of a Deep Learning-Based Tool](https://arxiv.org/abs/2409.15491) | CTransPath (Wang et al. 2022): Swin-Tiny + conv stem, semantically-relevant contrastive le | Deep-BCR / CASii_MB: cross-attention MIL. Per class (low/high) a key set of representative | 3 |
| P16 | A | 2021 | [Predicting Molecular Phenotypes from Histopathology Images: A Transcriptome-Wide Expression-Morphology Analysis in Breast Cancer](https://pmc.ncbi.nlm.nih.gov/articles/PMC9397635/) | Inception V3 CNN (one network per gene); ResNet50 and InceptionResNetV2 tested and worse. | Mean of tile-level predictions per slide (predict-then-average); proliferation score = mea | 3 |
| P17 | A | 2024 | [Prediction of gene expression-based breast cancer proliferation scores from histopathology whole slide images using deep learning](https://pmc.ncbi.nlm.nih.gov/articles/PMC11633006/) | Inception v3 (48-layer CNN), ImageNet-pretrained initialisation, Keras/TensorFlow. | None during training (patient label broadcast to all tiles); at inference slide/patient pr | 3 |
| P18 | B | 2021 | [Potential quality pitfalls of digitalized whole slide image of breast pathology in routine practice](https://pmc.ncbi.nlm.nih.gov/articles/PMC8711290/) | not reported (no model) | not reported | 1 |
| P19 | B | 2026 | [Generalisation of automatic tumour segmentation in histopathological whole-slide images across multiple cancer types](https://pmc.ncbi.nlm.nih.gov/articles/PMC12976075/) | ECA-NFNet-L3 (timm 0.4.12; 4/8/24/12 blocks, ECA attention, SiLU), normalisation-free CNN, | none (dense segmentation); tile outputs merged by linear distance-weighted blending into a | 2 |
| P20 | B | 2026 | [A Multicentric Dataset for Training and Benchmarking Breast Cancer Segmentation in H&E Slides](https://arxiv.org/html/2510.02037) | nnU-Net-for-Pathology (Spronck et al. 2024) self-configuring U-Net, ensemble of 5 fold mod | not applicable (dense segmentation); 5-model ensemble averaged at inference | 3 |
| P21 | B | 2026 | [Foundation model-powered computer-aided multi-task histopathological diagnosis for female breast cancer in an international multicenter study](https://www.nature.com/articles/s41467-026-79748-3) | Phikon (Owkin iBOT ViT-B/16, pan-cancer TCGA pretraining), optionally further iBOT SSL fin | ABMIL (gated attention, HistoSSLscaling implementation) at two levels: patches to ROI (ROI | 2 |
| P22 | B | 2026 | [Analysis of computational tumor-infiltrating lymphocytes in breast cancer from the results of the TIGER challenge](https://pmc.ncbi.nlm.nih.gov/articles/PMC13377072/) | CNN backbones trained from scratch/ImageNet on TIGER annotations: U-Net/UNet++/DeepLab seg | Hand-engineered: lymphocyte count/area within the defined stromal or tumor-bulk region ->  | 2 |
| P23 | B | 2022 | [TIAger: Tumor-Infiltrating Lymphocyte Scoring in Breast Cancer for the TiGER Challenge](https://arxiv.org/pdf/2206.11943) | Efficient-UNet: EfficientNet-B0 encoder (ImageNet-pretrained) with U-Net decoder (TensorFl | Rule-based: count detected lymphocytes in tumor-bulk stroma (slide-level NMS, 2048x2048 wi | 2 |
| P24 | B | 2025 | [Comprehensive Pathological Image Segmentation via Teacher Aggregation for Tumor Microenvironment Analysis](https://arxiv.org/pdf/2501.02909) | SegFormer with MiT-B5 encoder pretrained on ImageNet-1K; teachers: EfficientNet-B1 (noisy  | None for model; downstream slide features = cell-type count ratios to tumour cells (whole  | 2 |
| P25 | B | 2026 | [TILseg: Automated Whole Slide-Level Spatial Scoring of Tumor-Infiltrating Lymphocytes Reveals Prognostic Patterns in Triple Negative Breast Cancer](https://pmc.ncbi.nlm.nih.gov/articles/PMC12870677/) | VGG19 CNN tissue classifier (3CC) previously trained on breast H&E (Mittal et al. 2019), p | Ratio of summed sTIL nuclear area to summed stromal area across all patches (global) or wi | 2 |
| P26 | B | 2026 | [A clinical dataset of breast cancer pathological images for gland segmentation and classification](https://www.nature.com/articles/s41597-026-08931-4) | Benchmarks only: segmentation DeepLabV3+, U-Net, SegNet, LinkNet34, Attention U-Net; class | none (patch/instance-level tasks, no slide-level aggregation) | 1 |
| P27 | B | 2026 | [Quantitative assessment of collagen architecture from routine histopathological images shows concordance with Second Harmonic Generation microscopy](https://pmc.ncbi.nlm.nih.gov/articles/PMC13704883/) | No foundation encoder. Pretrained CNN U-Net (Park et al. 2023) trained on SHG images, appl | none (per-FOV metrics; ROI-level statistics) | 1 |
| P28 | B | 2023 | [Spatial Transcriptomics Reveal Pitfalls and Opportunities for the Detection of Rare High-Plasticity Breast Cancer Subtypes](https://www.biorxiv.org/content/10.1101/2023.04.24.538061v1.full.pdf) | not reported (no image encoder) | Pseudo-bulk: mean/pooling of all spots or tumour spots per slide for signature scoring; pe | 1 |
| P29 | B | 2026 | [Benchmarking Pathology Foundation Models for Breast Cancer Survival Prediction](https://arxiv.org/html/2604.24679) | 13 compared: ResNet-50-IN, CTransPath, RetCCL, UNI, UNI2-h, H-optimus-0, H-optimus-1, Prov | PANTHER (Song et al. CVPR 2024): per-slide Gaussian mixture with C=16 prototypes; concaten | 3 |
| P30 | B | 2025 | [Deep learning assessment of metastatic relapse risk from digitized breast cancer histological slides](https://pmc.ncbi.nlm.nih.gov/articles/PMC12216745/) | iBOT ViT-B (Phikon; Filiot et al. 2023), self-supervised masked-image-modelling on TCGA Pa | Gated attention MIL (DeepMIL, Ilse et al. 2018): linear layer to L=256, gated attention (m | 3 |
| P31 | B | 2021 | [The impact of site-specific digital histology signatures on deep learning model accuracy and bias](https://pmc.ncbi.nlm.nih.gov/articles/PMC8292530/) | Xception CNN, ImageNet-pretrained (TensorFlow 2.3) | Tile-level predictions with tile-inherited labels; slide/patient aggregation method not st | 3 |
| P32 | B | 2021 | [Improved breast cancer histological grading using deep learning](https://www.diva-portal.org/smash/get/diva2:1609616/FULLTEXT01.pdf) | InceptionV3 initialised from ImageNet, chosen after comparing several CNN architectures on | Tile P(NHG3) averaged over 20 ensemble members, slide score = upper quartile (75th percent | 3 |
| P33 | B | 2020 | [Deep learning-enabled breast cancer hormonal receptor status determination from base-level H&E stains](https://pmc.ncbi.nlm.nih.gov/articles/PMC7670411/) | ResNet-50 ImageNet-pretrained (1000-d output) followed by two FC layers (He init, dropout  | Attention MIL (Ilse et al. 2018, non-gated): Linear 512->128 + tanh, Linear 128->1, softma | 2 |
| P34 | B | 2024 | [Clinical utility of receptor status prediction in breast cancer and misdiagnosis identification using deep learning on hematoxylin and eosin-stained slides](https://pmc.ncbi.nlm.nih.gov/articles/PMC11661999/) | Pre-activation ResNet-50 (initialisation not reported) trained per receptor with slide lab | Transformer-encoder MIL over a bag of 100 tile features (architecture details e.g. layers/ | 3 |
| P35 | C | 2024 | [Virchow2: Scaling Self-Supervised Mixed Magnification Models in Pathology](https://arxiv.org/html/2408.00738) | Virchow2: ViT-H/14, 632M params, 32 layers, dim 1280, 4 registers, SwiGLU; DINOv2+iBOT wit | None for main benchmarks (single-tile linear probe). Appendix MIDOG: patch-token max pooli | 2 |
| P36 | C | 2018 | [Attention-based Deep Multiple Instance Learning](https://arxiv.org/abs/1802.04712) | Small CNN from Sirinukunwattana 2016 trained from scratch: conv(4)-36, maxpool, conv(3)-48 | Attention MIL pooling z = sum a_k h_k, a_k = softmax(w^T tanh(V h_k)); gated variant a_k = | 3 |
| P37 | C | 2021 | [Data-efficient and weakly supervised computational pathology on whole-slide images](https://pmc.ncbi.nlm.nih.gov/articles/PMC8711640/) | ResNet50 pretrained on ImageNet, truncated after third residual block, adaptive mean spati | CLAM: gated attention pooling (Ilse et al.) with N class-specific attention branches (FC 1 | 2 |
| P38 | C | 2021 | [TransMIL: Transformer based Correlated Multiple Instance Learning for Whole Slide Image Classification](https://arxiv.org/abs/2106.00908) | ResNet50 pretrained on ImageNet, truncated as in CLAM (1024-d after layer3 + avg pooling) | TransMIL: CLS token + 2 Transformer layers with Nystrom-approximated self-attention (8 hea | 2 |
| P39 | C | 2024 | [Towards a general-purpose foundation model for computational pathology](https://pmc.ncbi.nlm.nih.gov/articles/PMC11403354/) | UNI: ViT-L/16 trained with DINOv2 (iBOT-style loss, KoLeo, high-res fine-tune last 12.5k o | Gated two-layer ABMIL (input -> 512 FC, hidden 384) for all slide tasks; MI-SimpleShot (to | 2 |
| P40 | C | 2024 | [A foundation model for clinical-grade computational pathology and rare cancers detection](https://pmc.ncbi.nlm.nih.gov/articles/PMC11485232/) | Virchow: ViT-H/14, 632M params, DINOv2 SSL (iBOT masked-token + DINO CLS loss, 131,072 pro | Agata: cross-attention with a directly learned query (linear memory in tiles); K = GELU(W1 | 3 |
| P41 | C | 2025 | [Training State-of-the-Art Pathology Foundation Models with Orders of Magnitude Less Data](https://arxiv.org/html/2504.05186) | Midnight: ViT-g/14 (1.1B params) trained with DINOv2 (initialized from natural-image DINOv | Not the focus; slide-level eva tasks (Camelyon16, PANDA) use eva's default MIL protocol (n | 3 |
| P42 | C | 2025 | [Unsupervised Foundation Model-Agnostic Slide-Level Representation Learning](https://arxiv.org/html/2411.13623) | Frozen tile FMs: CTransPath (768-d), UNI (1024-d), Virchow2 (1280-d input), H-optimus-0 (1 | COBRA: per-FM embedding MLP (LayerNorm, Linear, SiLU, Linear to 768) -> 2 Mamba-2 layers - | 3 |
| P43 | C | 2024 | [A whole-slide foundation model for digital pathology from real-world data](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11153137/fullTextXML) | Prov-GigaPath tile encoder: ViT-giant/14 (DINOv2 settings, ~1.1B params per model card) pr | Slide foundation model: LongNet dilated-attention transformer over all tiles with (w,r) =  | 3 |
| P44 | C | 2024 | [A visual-language foundation model for computational pathology](https://pmc.ncbi.nlm.nih.gov/articles/PMC11384335/) | CONCH: CoCa framework; ViT-B/16 image encoder (12 layers, 768-d) initialised by iBOT SSL o | Supervised: gated ABMIL (FC 512 + ReLU, 2-layer gated attention hidden 384). Zero-shot: MI | 2 |
| P45 | C | 2026 | [Knowledge-enhanced pretraining for vision-language pathology foundation model on cancer diagnosis](https://arxiv.org/html/2412.13126v2) | KEEP: ViT-L/16 vision encoder initialised from UNI, aligned with a PubMedBERT text encoder | Zero-shot: tumour-ratio / subtype-ratio (fraction of tiles assigned to each class over all | 2 |
| P46 | C | 2020 | [FocusLiteNN: High Efficiency Focus Quality Assessment for Digital Pathology](https://arxiv.org/abs/2007.06565) | FocusLiteNN: single conv layer, N kernels of 7x7x3, stride 5, followed by learned nonlinea | Patch-level: channel-wise spatial min and max pooling with learned linear combination; reg | 2 |
| P47 | C | 2026 | [Representation-Aligned Distillation Enables Compact Networks to Match Pathology Foundation Models in Tissue Segmentation](https://arxiv.org/html/2609.03947) | Teacher: Virchow2 ViT-H/14 (632M, D=1280, 4 registers), frozen or LoRA (r=8, alpha=16, no  | not applicable (dense segmentation); student multi-level fusion: 1x1 conv per pyramid leve | 2 |
| P48 | C | 2026 | [Segment anything in pathology images with natural language](https://arxiv.org/html/2506.20988) | Segmenter: FocalNet image encoder + PubMedBERT text encoder, SEEM-style joint query decode | Standard: ABMIL. Object-aware: patch feature maps masked by each object mask with masked a | 2 |
| P49 | C | 2019 | [Structured crowdsourcing enables convolutional segmentation of histology images](https://europepmc.org/article/PMC/PMC6748796) | VGG-16 FCN-8 (ImageNet-pretrained) for segmentation; ImageNet VGG-16 for patch classifier | none (pixel/patch-level task; no slide aggregation) | 2 |
| P50 | C | 2023 | [Restaining-based annotation for cancer histology segmentation to overcome annotation-related limitations among pathologists](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC9982301/fullTextXML) | ImageNet ResNet (e.g. ResNet18) or EfficientNet (noisy-student JFT-300M) backbones via seg | not applicable (dense segmentation); multi-type WSI map built by hierarchical overwrite: s | 2 |

## Ideas and planned experiments

Coverage: `partially_tested` means a related setting, encoder or dataset was tested; `new` means no register record tested it.

### I01

**[E568](../index.html#E568)**: Read out H-optimus-1 tiles as CLS plus mean patch token. Factor `embedding`, coverage `new`, papers P35, P40, P41, P47.

The idea is new: H-optimus-1 has only ever been read out as the CLS token (1,536 values). Virchow2 (E90/E563) and Midnight (E549/E551) were stored as CLS+mean, so every encoder comparison so far also changed the readout, and no experiment has changed only the readout. It plans a new CLS+mean H1 embedding of the same residual90 L1 CM5 tiles (a new dataset card is needed before production; about E549 cost, roughly 69 h on one A40 and about 72 GB) and compares it with E563 on grouped OOF using the usual go rule. It also has a nested-alpha arm, a mean-patch-only diagnostic arm and a descriptive arm on the reused validation cohort, and it flags the CC BY-NC-ND licence. The task's 'about the E563 cost' is too low, because E563 was a 6-minute CPU ridge fit. The card also says to verify H1's four register tokens (expected token layout 1+4+256) before production.

### I02

**[E569](../index.html#E569)**: Add a per-dimension 95th-percentile block to the H-optimus-1 residual90 slide mean. Factor `embedding`, coverage `partially_tested`, papers P03, P33, P36.

The only internal test of a dispersion block added to the slide mean was E15, which added the std to L2 Virchow2 CM5 means before residual90 (mixed, CI spanning zero). Max pooling appeared only inside a learned MIL head in an unreliable pilot (MP-JUL-PILOT-MIL-SWEEP). A max or 95th-percentile block added to the H-optimus-1 residual90 mean is untested. Both use the nested alpha from E508, with a mean-only arm refitted at the same alpha as the matched control. It adds a width-matched mean+std control, the E15 recipe on H1, to tell an upper-tail signal apart from extra width.

### I03

**[E570](../index.html#E570)**: Add per-dimension tile standard deviation to the H-optimus-1 residual90 slide mean. Factor `embedding`, coverage `partially_tested`, papers P29.

E15 tried the same mean plus per-channel SD feature, but on L2 Virchow2 CM5 tiles before residual90, with a fixed alpha of 100. The result was mixed, with both intervals spanning zero. E508 added a related heterogeneity feature (cluster deviations) on H-optimus-1 parent CM5 and found no clear gain, higher MAE and more high-risk misses. No experiment has tested this on the H-optimus-1 L1 residual90 bags. It adds a nested-alpha mean-only control and an equal-width squared-mean control, so any gain from the SD block can be told apart from alpha tuning or added width.

### I04

**[E571](../index.html#E571)**: Pool raw H-optimus-1 Residual90 tiles with frozen fold-honest attention weights before ridge. Factor `training`, coverage `partially_tested`, papers P42.

This exact setting has not been tested. Pooling raw H1 Residual90 tiles with frozen attention weights from fold-honest ABMIL checkpoints, then fitting the E563 ridge, has no record. Nearby results suggest a small effect at most: end-to-end H1 attention MIL gave no gain (MP-H1-L1-MIL), learned L2 attention was nearly uniform (ESS 0.991), and a fixed epithelial weighting moved OOF AUROC by only +0.0014 (E565). COBRA's own gain over mean pooling was about zero on the breast tasks. MP-H1-L1-MIL was validation-only, so the plan needs 15 per-fold GPU retrains plus 3 full-training fits. It compares the attention-weighted mean and the concatenated [mean, weighted mean] against E563, adds a within-slide shuffled-weight control, and reports attention ESS so collapsed weights can be told apart from a true null.

### I05

**[E572](../index.html#E572)**: Train the H-optimus-1 ridge on random half-bag slide means. Factor `augmentation`, coverage `new`, papers P33, P34, P08, P01.

No register record trains a ridge on bag-subsampled slide means. Random tile sampling appears only as a 1,024-tile MIL training cap (train_tile_cap) and in scoring-time tile-budget ablations, which show the slide mean is very stable (1,000 vs 3,000 tiles dAUROC -0.0006, full minus 128 tiles +0.0008). E87, which added stain and rotation views as extra ridge rows, gave no clear gain. It adds a test-time averaging check and an exploratory 64-tile dose arm, because a 50% subset of about 3,500 tiles barely perturbs the mean and the primary arm will probably be a weak regularizer. The card passes the register's validate_record check, and no repository file was edited.

### I06

**[E573](../index.html#E573)**: Swap H-optimus-1 for the Prov-GigaPath tile encoder in the L1 CM5 Residual90 ridge. Factor `embedding`, coverage `new`, papers P01, P11, P13, P43.

The register, digest and code (preprocessing/tile_encoders.py supports only Virchow2, H-optimus-0/1 and Midnight) have no Prov-GigaPath run. Frozen-encoder swaps on this pipeline did move the result (E90/E563: H-optimus-1 beat Virchow2 by +0.016), the Midnight swap E551 is still pending, and no paper compares Prov-GigaPath with H-optimus-1, so a large gain is unlikely. The planned card against E563 needs a new Prov-GigaPath embedding of the exact E563 Residual90 coordinates (dataset card to create first, GPU job needing approval). It also flags that H-optimus-1 is CC BY-NC-ND while Prov-GigaPath is tagged Apache-2.0 but gated for research use only, and that this embedding set is the prerequisite for the slide-encoder ideas I12 and I41.

### I07

**[E574](../index.html#E574)**: Add epithelium-restricted, dust-filtered FCOS mitotic density to the H-optimus-1 residual90 ridge. Factor `other`, coverage `partially_tested`, papers P24.

The MIDOG++ FCOS detector is already in use (E487, E492, MP-L0-FCOS-MITOSIS-PRODUCTION). Its unfiltered CM5 density improves AUROC (+0.006 to +0.008) but raises strong high-risk misses (E504, E548), and human-rated precision is about 0.53. The P24 filters have never been applied: residual-clean area, carbon dust, contour and epithelium overlap. E515's tissue restriction is blocked, and no density has been fitted on the residual90 E563 baseline. It requires a new feature dataset card before any production run.

### I08

**[E575](../index.html#E575)**: Pool equal-weight per-slide k-means centroids on H-optimus-1 L1 CM5 residual90. Factor `training`, coverage `new`, papers P07, P39.

No experiment has tried per-slide k-means with equal-weight centroid pooling or cluster-representative tile selection. E508 used fold-fitted global clusters added to the mean (no_clear_gain or worse). The tile-budget records show that random subsets level off by about 128 to 256 tiles, and attention pooling did not beat the mean. Both use the dAUROC >= +0.005 go rule with CI > 0 and MAE not worse.

### I09

**[E576](../index.html#E576)**: Fit a tile-level ridge and pool tile scores at the upper quartile. Factor `training`, coverage `partially_tested`, papers P32, P17, P16, P44, P45, P31.

No register record or code has fitted a ridge on tiles labelled with their slide's index. The nearest evidence is neutral: quantiles of tile scores from a slide-trained Virchow2 L2 model did no better than the mean (MP-CM5-L2-ATTN-DIAGNOSIS). Percentile clipping in E559 and E557, and 90th-percentile PARSE summaries, also gave no gain. The card is planned against E563 on the H1 residual90 bags with three comparisons that separate training from pooling. They are: the primary upper-quartile arm (the 75th percentile of the negated index, which follows DeepGrade's high-risk direction); tile ridge with mean pooling against a nested-alpha slide-mean ridge, since 1/n tile weights add a within-slide covariance penalty, so this is not the E563 model; and mean against quantile pooling on the same tile scores. The card passed the repository's validate_record check, and no repository file was edited.

### I10

**[E577](../index.html#E577)**: Add slide tumour-fraction covariates to the H-optimus-1 residual90 ridge. Factor `other`, coverage `partially_tested`, papers P28.

The mask tumour fraction was already tried as a ridge feature in MP-L2-CM5-COVERAGE, on the pre-residual90 L2 Virchow2 parent-mask ridge, and gave no clear gain. The lab-recorded tumour-cell fraction has only been used descriptively (E141, E149) and never as a model input. No repository file was edited, nothing was committed and nothing was submitted to a cluster.

### I11

**[E578](../index.html#E578)**: Read out Virchow2 CLS only instead of CLS plus mean patch token. Factor `embedding`, coverage `new`, papers P35.

No register record or script has tested a CLS-only readout. Every Virchow2 run (E528, E563 arm 3 with residual90 OOF AUROC 0.8419) used the 2,560-value vector, which the wrapper in preprocessing/tile_encoders.py builds as [CLS, mean of the patch tokens after the four register tokens]. Because slide pooling is a mean, the first 1,280 values of each stored slide mean are exactly the mean of the tile CLS tokens, so this test needs no re-embedding and runs in CPU minutes. It sets the go rule (dAUROC >= +0.005 with CI > 0, MAE not worse), asks for a layout check on sampled tiles first and flags the CC BY-NC-ND licence on Virchow2.

### I12

**[E579](../index.html#E579)**: Replace H-optimus-1 mean pooling with the frozen Prov-GigaPath slide embedding. Factor `embedding`, coverage `new`, papers P11, P43, P04.

I12 is new. The register and code have no GigaPath, LongNet or other pretrained slide encoder. On our data, the learned aggregators tried so far gave no gain over the E563 mean ridge: attention MIL in MP-H1-L1-MIL, TransformerMIL in MP-L3-TRANSFORMER-MIL-SWEEP and region pooling in E509. Adding a second encoder also gave nothing (E497, E498), and the spatial positional-encoding run (MP-L3-SPATIAL-TRANSFORMER-MIL) has no result yet. The planned card has two arms against E563: the frozen layer-11 slide CLS alone and the same CLS concatenated with the H1 mean. The layer-5 plus layer-11 concatenation is a secondary readout. The card also asks for a contrast against the I06 GigaPath tile mean, which separates the slide encoder's effect from the encoder change. It depends on the I06 GigaPath tile-embedding dataset card and needs a new slide-embedding card. It flags three practical issues: the 3,000-tile cap, the coordinate rescaling from 224 px to the encoder's 256 px grid, and GigaPath's gated, research-only terms (with H1 still CC BY-NC-ND in the concatenated arm).

### I13

**[E580](../index.html#E580)**: Weight H-optimus-1 tiles with frozen COBRA attention. Factor `embedding`, coverage `new`, papers P42.

No COBRA, Mamba or other frozen label-free tile weighting exists in the register or code (searched ml/, configs/, scripts/). Supervised attention pooling on H-optimus-1 L1 CM5 (MP-H1-L1-MIL) and on L2 (MP-L2-ABMIL-PROJECTION, E557), plus cluster (E508) and region pooling (E509), gave no clear gain over the slide-mean ridge, so these results temper expectations. E563 already checked that the H1 and Virchow2 residual90 tiles match, so the primary arm needs no new dataset. The planned card I13 tests COBRA weights from the Virchow2 CLS vectors (single-FM mode) applied to the raw H1 vectors, paired against E563 under the go rule. It flags the non-commercial gated COBRA weights and H1 licence. The secondary multi-FM arm needs a new H-optimus-0 residual90 dataset card before any run.

### I14

**[E581](../index.html#E581)**: Replace the fixed ridge with a nested elastic net on H-optimus-1 residual90 means. Factor `training`, coverage `partially_tested`, papers P03, P09.

Only the L2 penalty has been tested. E508 tuned the ridge alpha with nested CV on parent-CM5 H-optimus-1 means and lost about 0.003 OOF AUROC against the fixed alpha 1 (0.8551 vs 0.8580). No L1 or elastic-net head exists in the register or the code (ml/, scripts/ml/). The planned card tests an elastic net on standardized E563 residual90 means against E563, choosing l1_ratio from {0.1, 0.5, 0.9} and alpha from a log path by inner family-grouped 5-fold CV. A nested pure-L2 control on the same standardized features separates the L1 effect from standardization and tuning. Primary evidence is grouped OOF (record_grouped_oof_v1), and the reused validation cohort is descriptive. The card flags the non-commercial H-optimus-1 licence and that P03 is a proprietary product, so only its penalty choice is borrowed.

### I15

**[E582](../index.html#E582)**: Bag the H-optimus-1 ridge over family bootstraps and random alpha. Factor `training`, coverage `new`, papers P03, P32, P30, P29.

No register record or repository code bags the reference ridge. The closest work averaged heterogeneous deep checkpoints (MP-SIX-CHECKPOINT-ENSEMBLE, no clear gain) or two encoders' scores (E497, worse). E508's nested alpha tuning on H-optimus-1 scored below fixed alpha 1 (0.8551 vs 0.8580), which suggests that drawing alphas up to 30 may add bias. Its descriptive arms separate the bootstrap effect from the alpha effect and show how results change with ensemble size and bag seed. CPU minutes only, research-only because of the H-optimus-1 licence.

### I16

**[E583](../index.html#E583)**: Add fold-fitted risk-prototype similarity features to the H-optimus-1 ridge. Factor `training`, coverage `new`, papers P39, P15.

No register record or code (ml/, configs/experiment/ml/, scripts/ml/) contains label-informed prototype or top-k cosine-similarity features. The nearest related work is label-free cluster features (E508: no clear gain or worse) and attention MIL (MP-H1-L1-MIL: no clear gain), so this idea is new. It cross-fits the training-slide features across inner family folds to avoid the leakage from a slide's own tiles entering its prototype. It is scored by paired dAUROC and MAE with the usual go rule and notes that H-optimus-1 is non-commercial.

### I17

**[E584](../index.html#E584)**: Add a Laplacian-variance focus filter to H-optimus-1 L1 CM5 residual90 tiles. Factor `quality control`, coverage `partially_tested`, papers P16, P17, P29, P32, P50, P05, P14, P46.

The pipeline already filters on blur: tiling drops tiles with PIQE blur clean area at or below 0.5. A stricter PIQE gate at 0.9 (uniform90, Virchow2) lost about 0.013 validation AUROC in E85 and E86, and PIQE summaries as covariates gave no gain in E477, E480 and E543. E365 showed Laplacian variance did not match human quality decisions. No experiment has tested a variance-of-Laplacian floor (or FocusLiteNN) on the H-optimus-1 residual90 bags, so coverage is partially_tested. Before any production run it needs a CPU pixel pass to build a new score table and a new dataset card.

### I18

**[E585](../index.html#E585)**: Repeat grouped 5-fold CV over five index-stratified fold seeds. Factor `evaluation`, coverage `new`, papers P19, P30, P36, P04, P06.

No registered experiment repeats grouped CV over fold seeds on residual90 inputs. Every ridge verdict, E563 included, rests on the single record_grouped_oof_v1 split. Seed variance was measured only for historical MIL training seeds. ml/ridge_screening.py has a sign-stratified outer-seed loop, but no register record uses it. It reports the mean and SD of AUROC and MAE, per-repeat deltas, sign flips and \|delta prediction\|. It makes repeated CV the primary protocol if the dAUROC SD is at least 0.0025 or any go/no-go call changes.

### I19

**[E586](../index.html#E586)**: Score H-optimus-1 ridge with the five-fold model ensemble instead of the all-training refit. Factor `evaluation`, coverage `new`, papers P01, P06, P07, P11, P13, P14, P23, P34, P37.

No experiment has compared a fold ensemble with the all-training refit for the H-optimus-1 ridge, so this idea is new. The closest test, MP-SIX-CHECKPOINT-ENSEMBLE, averaged six different checkpoints and found no gain, and the only averaging in the code is over three MIL seeds (export_h1_mil_validation.py). A descriptive second arm compares the five-fold ensemble with the refit on the reused validation cohort, reports mean +/- SD across the single fold heads, and notes that the ridge gain is expected to be small because the head is linear.

### I20

**[E587](../index.html#E587)**: Score the E563 residual90 predictions with a fuller regression and agreement metric set. Factor `evaluation`, coverage `partially_tested`, papers P01, P02, P12, P14, P16, P17, P24, P21, P11.

Part of the panel already exists, but only on the old L2 CM5 Virchow2 baseline. E144, E311 and E350 cover kappa, tiers and bootstrap intervals, E157 covers probability calibration, and E490 gives AUROC inside the predicted band (0.689). CCC, R2, calibration slope and intercept, AUPRC with each class positive, MCC, AUROC in the recorded-index band and a label-cutoff sweep have never been computed, and nothing has been run on the residual90 E563 predictions. The card scores the frozen E563 OOF and validation predictions with the full panel on CPU and checks first that it reproduces E563 exactly. It then applies the panel to the known H1-versus-Virchow2 contrast to see whether any metric disagrees with AUROC. The model go rule stays as it is, and the panel is reported beside it.

### I21

**[E588](../index.html#E588)**: Add permutation, McNemar, DeLong-Holm, Steiger and non-inferiority tests to the paired comparison report. Factor `evaluation`, coverage `new`, papers P35, P39, P44, P40, P07, P47.

No register record or script in ml/ or scripts/ml uses a permutation, McNemar, DeLong-Holm or Steiger test or a non-inferiority gate. Every contrast, including E563, reports only a paired family-bootstrap CI with the +0.005 go rule, and E563 already saved per-slide predictions. The planned card re-scores the existing residual90 contrasts (E563, E561, MP-H1-PARSE-RESIDUAL90, MP-L1-RESIDUAL90-AND-TILE-BUDGET) with these tests, applied at family level and kept secondary to the bootstrap go rule. It also adds a prespecified non-inferiority gate for cheaper variants (one-sided 95% lower bound > -0.005, dMAE upper bound < +0.002, no added strong high-risk misses).

### I22

**[E589](../index.html#E589)**: Freeze sensitivity-anchored rule-out and PPV-anchored rule-in cutoffs on the H-optimus-1 residual90 score. Factor `evaluation`, coverage `partially_tested`, papers P02, P11, P12, P13, P05, P34, P15, P33.

E491 froze symmetric deferral margins on L2 OOF and noted rule-in/rule-out asymmetry. E505 compared H-optimus-1 at matched symmetric coverage. In E542, an agreement-optimised sign-specific offset selected 0.0 in every fold. None of these froze a sensitivity >= 0.95 rule-out cutoff and a PPV >= 0.90 rule-in cutoff on the E563 residual90 score. The card adds evaluation-only cutoffs on the existing E563 predictions. The cutoffs are cross-fitted on grouped OOF, then frozen and applied to validation. It reports zone fractions, sensitivity, specificity, PPV and NPV with family-bootstrap CIs against a matched symmetric margin. It notes that dAUROC and MAE are zero by construction, so it uses an adoption rule fixed in advance instead of the project go rule.

### I23

**[E590](../index.html#E590)**: Stratify H-optimus-1 residual90 errors by tumour content, grade, format and blur. Factor `evaluation`, coverage `partially_tested`, papers P19, P18, P28, P32, P15, P20, P33, P46.

Stratification by format, year and sender exists for the pre-residual90 H-optimus-1 model (E506: TIFF 0.839 vs MRXS 0.862 AUROC, CI spanning zero). Tumour-cell fraction and grade were checked only for L2-model strong wrong signs (E141/E149) or as L2 covariates (E489/E490, no gain), and PIQE blur was tested only as an L2 covariate (E477). No record stratifies the E563 residual90 baseline by tile-count tertile, tumour-cell fraction, grade or blur with family-bootstrap CIs and a heterogeneity test. The card adds that descriptive CPU analysis on frozen E563 OOF predictions. It uses E473 PIQE as a format-confounded blur proxy until I17 is registered, flags FocusLiteNN's limited commercial-use terms, and requires any stratum-targeted fix to pass the standard go rule separately.

### I24

**[E591](../index.html#E591)**: Extend the training-size learning curve to 10-100% of families for H-optimus-1 and Virchow2 residual90. Factor `evaluation`, coverage `partially_tested`, papers P07, P29, P39, P45, P49.

E14 is the only learning curve in the register. It fitted parent-mask L2 Virchow2 means at 75/90/100% of records and found +0.003 AUROC from 75% to 100%. The idea is partially tested: E14 shows neither the curve's shape at small fractions nor its behaviour for H-optimus-1 or on residual90 tiles. ml/ridge_screening.py already builds nested sign-stratified family prefixes at 25-100%, but those results were never registered. It reports seed-averaged paired family-bootstrap dAUROC/dMAE against 100%, the encoder gap at each fraction and a power-law projection. The go rule (dAUROC >= +0.005 with CI > 0, MAE not worse) is applied to the 75%-to-100% step to decide whether more data is a priority; the comparison's verdict will be descriptive. No repository file was edited, nothing was committed and nothing was submitted to a cluster.

### I25

**[E592](../index.html#E592)**: Add TCGA-BRCA slides with an RNA-derived 70-gene research score as extra ridge training rows. Factor `data`, coverage `new`, papers P02, P15.

No experiment has added TCGA slides or any other outside training rows: TCGA was used only as a mask or nucleus reference, E14 only took in-house records away, and PARSE predicted expression added nothing (MP-H1-PARSE-RESIDUAL90). The planned card compares E563 with E563 plus TCGA HR+/HER2- H-optimus-1 L1 CM5 residual90 rows, with the NKI70 research score quantile-mapped to our index inside each fold, scored on record_grouped_oof_v1. Secondary arms add all TCGA subtypes, a label-transfer diagnostic and descriptive validation. The card says new dataset cards and an approved GPU embedding job are needed first, and it flags that H-optimus-1 is CC BY-NC-ND and that the DLRS label table has no licence.

### I26

**[E593](../index.html#E593)**: Train the H-optimus-1 slide-mean linear head with a pairwise ranking loss. Factor `training`, coverage `new`, papers P30, P46.

The register has tried other losses and targets: Huber (E06, E293: no clear gain), sign or softened-sign targets (E18: worse), joint classification plus regression (MP-L3-JOINT-OBJECTIVE: worse) and weighting strong high-risk slides (E520: mixed). None used a pairwise ranking, concordance or correlation loss, and ml/models/losses holds only the joint loss. The card plans a smoothed-concordance plus 0.5 x MSE linear head on the E563 H-optimus-1 residual90 slide means, paired against E563, with the usual go rule. It adds an MSE-only Adam control that separates the rank term from the optimizer change and checks that the L2 penalty matches ridge. The card notes that only the loss formulas are borrowed: P30 is CC BY-NC-ND with no code, and P46's code is non-commercial.

### I27

**[E594](../index.html#E594)**: Fit the H-optimus-1 residual90 ridge on index extremes only. Factor `data`, coverage `partially_tested`, papers P32.

E410 tested a soft version of this idea, index-magnitude weighting on the Virchow2 L2 ridge before residual90, and found no gain with slightly worse MAE. E14 showed that fewer fit slides cost AUROC. No experiment has fit the ridge only on the \|index\| >= 0.30 slides (about 433 of 1,428) on the E563 H-optimus-1 residual90 baseline. It compares against E563 with the continuous target kept, adds a size-matched random-subset control to separate the choice of extremes from the loss of data, and reports AUROC and MAE inside the \|index\| < 0.30 band descriptively.

### I28

**[E595](../index.html#E595)**: Append the H-optimus-1 L1 tissue residual90 mean to the CM5 residual90 mean. Factor `mask`, coverage `partially_tested`, papers P28.

Partially tested. Using H-optimus-1 L1 tissue in place of CM5 was worse (MP-H1-L1-MIL/E90, validation dAUROC -0.0113), and the two heads agree in sign on 96% of slides (E527). Two-pool and concatenation variants on other scales or encoders were worse or showed no clear gain (MP-L3-CTX-POOL, MP-L1-SEPARATE-MASK-POOLS, MP-L12-CACHED-FUSION, E564), so the prior is modest. No experiment has concatenated CM5 and tissue means for H-optimus-1, and none on residual90. The card tests the 3,072-d concatenation against E563 with nested alpha and a CM5-only nested-alpha control. It needs a new H1 L1 tissue residual90 dataset (filtered like E562 from the capped H1 tissue bags using Virchow2 L1 tissue residual_overlap), and that dataset card must be created before any production run.

### I29

**[E596](../index.html#E596)**: Route small-tissue slides from CM5 to all residual90 tissue tiles. Factor `mask`, coverage `new`, papers P23.

Coverage is new. No experiment has tested routing by tissue size: E90, E38/E40 and E131 swapped every slide to tissue tiles and lost, E527's tissue-head rule changed one answer, and existing fallbacks (MP-L1-RESIDUAL90-AND-TILE-BUDGET, E564) apply only to empty bags. The planned card against E563 uses a fixed rule: slides with residual90 tissue area under 5 mm2 use the mean of all their tissue tiles. It adds a secondary trigger at 100 CM5 tiles, a version that scores routed slides with a separate tissue head, a random-routing control and descriptive validation. A pre-check stops the work if few enough slides are routed that a +0.005 gain is out of reach; this matters because the 3,000-tile cap keeps CM5 bags near 2,900 tiles on average. The card needs a new H-optimus-1 L1 tissue residual90 dataset card, shared with I28, before any production run, and it flags the H-optimus-1 CC BY-NC-ND licence.

### I30

**[E597](../index.html#E597)**: Remove isolated CM5 tiles before H-optimus-1 mean pooling. Factor `mask`, coverage `new`, papers P45, P25.

No experiment has removed isolated CM5 tiles, either with a tile-grid opening or with a no-neighbour rule. Related removals gave no gain: outer-edge tile drops on the mean ridge and the attention model (E559, E555, MP-CM5-L2-TILE-REMOVAL-COUNTERFACTUALS) and cutoff-band switches (E58). Pixel-level openings on external tumour masks erased small true tumour components (E409, E501), so the expected headroom is small. Neighbourhoods must come from the full uncapped L1 CM5 grid (tiled cancer-mask card), because most residual90 bags are 3,000-tile random subsamples. The selection is filtered in memory with no new embeddings, and no licence problem comes from the source papers.

### I31

**[E598](../index.html#E598)**: Drop slides with fewer than 100 residual90 CM5 tiles from ridge fitting. Factor `quality control`, coverage `new`, papers P11, P13, P34.

No experiment in the register and no code under ml/, configs/ or scripts/ml/ sets a minimum per-slide tile count. Related work only used log tile count as a covariate (E477/E480), lowered caps on every slide (E514), or removed fit records at random (E14: removal costs AUROC). E562 reports no empty bags but no count distribution, so the number of affected slides is unknown and becomes step 1. It also has descriptive arms at 50, 200 and 500 tiles plus a validation arm, and stops after the count if fewer than 10 training slides are affected.

### I32

**[E599](../index.html#E599)**: Drop residual90 tiles that overlap HistoQC artefact masks. Factor `quality control`, coverage `partially_tested`, papers P09, P04, P40, P24.

Coverage is partially tested. The in-house QC service already scores residual, blur and folding. Adding blur and folding at > 0.90 (uniform90) on top of residual did not change Virchow2 grouped OOF at L1, L2 or L3, but it lost about 0.013 archived validation AUROC (E85, E86). Tile-removal counterfactuals (MP-CM5-L2-TILE-REMOVAL-COUNTERFACTUALS) and residual-concept erasure (E558) also showed no gain. HistoQC itself, with its pen, coverslip-edge, bubble and dark-tissue/debris detectors, has never been run, and H1 has never been tested with any QC beyond residual90. The HistoQC masks and filtered selection are a new dataset, so their card must be created before any production run.

### I33

**[E600](../index.html#E600)**: Drop necrosis-dominated tiles from the H-optimus-1 residual90 slide mean. Factor `quality control`, coverage `partially_tested`, papers P20, P47, P48, P25, P49.

Necrosis has come up before, but no experiment has removed necrotic tiles across the cohort. MP-CM5-L2-TILE-REMOVAL-COUNTERFACTUALS tested other tile drops on an older Virchow2 L2 model, and TMEseg necrosis was only looked at on small field panels (E164, E165, E168), with no gain and a 'keep necrosis' decision. The card adds a planned E563-based test: drop residual90 tiles whose distilled BEETLE necrosis fraction is above 0.5, compared against a matched random-removal control. It needs a new per-tile necrosis dataset card, a separately approved inference job, and a note that BEETLE and its distilled checkpoint are non-commercial (CC BY-NC-SA / NC-ND).

### I34

**[E601](../index.html#E601)**: Resample H-optimus-1 L1 tiles to exactly 0.5 µm/px. Factor `magnification`, coverage `new`, papers P19, P37.

No experiment has tried exact-MPP resampling. Tiles are read at the level closest to 0.485 µm/px with no resize (configs/data/levels/l1.yaml, preprocessing/resolution_embeddings.py). Format and level work (E531, E532, E34, MP-H1-L1-L2-TILE-BUDGET) tested other contrasts. Existing metadata suggests the 5% gate will probably fail: MRXS L1 is 0.485595 µm/px (E213), and training L0 spans 0.234-0.243 µm/px (FCOS card). That gives an L1 spread of about 3.8% if L1 is 2x L0, but the QC-resampled TIFF pyramids and the validation and test splits were never tabulated. The card plans a CPU metadata gate by format and split first. Only if the spread exceeds 5% does it re-embed H1 at an exact 0.5 µm/px (INTER_AREA from the nearest finer level) against E563, using the usual paired go rule. It needs a new dataset card before production and inherits the CC BY-NC-ND licence of H-optimus-1.

### I35

**[E602](../index.html#E602)**: Apply per-slide Macenko normalization before H-optimus-1 embedding. Factor `augmentation`, coverage `new`, papers P12, P14, P16, P17, P29, P31, P32.

We have tested stain handling only as random HED-jitter augmentation on Virchow2 L2 (E87, no clear gain) and in drift studies (E521, E525, E41). No experiment normalizes the embedding input, nothing stain-related has been run with H-optimus-1, and the code has no Macenko step for the pipeline. MP-STAIN-FORMAT-YEAR-EFFECTS did show that 2025-26 TIFF slides are darker than MRXS. It is scored against E563 with the standard go rule, plus a descriptive format/year arm and a validation arm. It also notes that H-optimus-1 is CC BY-NC-ND, that torchstain is MIT, and that the staintools Vahadane path depends on GPL SPAMS. The dataset card and GPU approval are needed before any run.

### I36

**[E603](../index.html#E603)**: Reinhard-normalise tiles before H-optimus-1 embedding. Factor `augmentation`, coverage `partially_tested`, papers P02, P15, P49.

No experiment has tested Reinhard or any other stain normalisation, and the preprocessing code has no normalisation step. The nearest settings are stain jitter as augmentation: E87 (Virchow2 L2, no gain) and the E521/E525 drift checks. MP-STAIN-FORMAT-YEAR-EFFECTS found that stain added nothing beyond year, so the chance of an internal gain is low. The card plans a label-blind single-reference Reinhard re-embedding of the H-optimus-1 residual90 tiles against E563, with OOF as the primary arm, a scan-format and assay-year subgroup diagnostic and descriptive validation. It needs a new dataset card before production and is meant as the comparator to I35 (Macenko).

### I37

**[E604](../index.html#E604)**: Probe sender, format and year encodability of H-optimus-1 residual90 slide means. Factor `evaluation`, coverage `partially_tested`, papers P31.

Coverage: partially tested. Earlier sender, format and year work measured only effects on the index model, and none of it gained: E506 descriptive shifts on parent-mask H-optimus-1, E143/E289/E351 sender calibration and whole-sender holdout on Virchow2 L2, and E312/E424 format contrasts. No record probes how strongly the residual90 slide means themselves encode sender, file format or assay year, and none tests low-resolution colour or GLCM statistics across senders. A follow-up arm that removes the probe directions runs only if a probe clearly beats the index-only one, and the dAUROC go rule applies to that arm. If the colour and texture table is stored for reuse, it needs a dataset card first, and computing it needs approval because it reads slide pixels.

### I38

**[E605](../index.html#E605)**: Swap H-optimus-1 for the distilled H0-mini encoder in the residual90 ridge. Factor `embedding`, coverage `new`, papers P29.

**Outcome:** H0-mini has never been embedded or tested here, so I wrote a planned card for it. It has the same CC BY-NC-ND licence as H-optimus-1, so it brings no licence gain. **Next step:** none  Its teacher, H-optimus-0, trailed H-optimus-1 by about 0.010 OOF AUROC on L1 CM5 (E90). P29 reports that H0-mini beats its teacher and comes close to H1, but on breast survival rather than the MammaPrint index. That means the go rule (dAUROC >= +0.005, CI > 0) will probably not be met. The card keeps E563 as the primary baseline with the required go rule. It adds four things: a nested-alpha arm, a descriptive teacher arm (H-optimus-0 residual90, filtered in memory from the existing card), a non-inferiority reading with GPU cost, and a reused-validation arm. It also flags that the embedding is a new dataset that needs its card first and Hugging Face gated access, and that it has no entry in tile_encoders.py yet.

### I39

**[E606](../index.html#E606)**: Swap H-optimus-1 for CONCH v1.5 in the L1 CM5 residual90 ridge. Factor `embedding`, coverage `partially_tested`, papers P29, P44.

No CONCH or other vision-language encoder has been tried. preprocessing/tile_encoders.py has no CONCH wrapper, and none of the experiment records mention CONCH. We have already swapped encoders on this frozen mean-pool ridge recipe. H-optimus-1 beat Virchow2 in E90 and on residual90 in E563, mixing the two encoders gave no gain in E498, and the Midnight-12k swap E551 is waiting on its embeddings. It notes that a new CONCH v1.5 dataset card, an encoder wrapper and an approved GPU re-embedding run are needed first. It also flags that the CONCH v1.5 weights are gated under CC BY-NC-ND 4.0, so the swap does not move the pipeline toward the MIT-only preference.

### I40

**[E607](../index.html#E607)**: Swap H-optimus-1 for UNI2-h in the L1 CM5 residual90 ridge. Factor `embedding`, coverage `new`, papers P05, P29, P07, P08, P39.

No UNI or UNI2-h experiment exists in the register, and preprocessing/tile_encoders.py has no UNI2-h encoder. Related encoder swaps are E90 (H-optimus-1 beat Virchow2 by +0.016 OOF AUROC), E551 (Midnight against E563, blocked) and the E497/E498 fusion tests (no clear gain). It needs a new dataset card and approved GPU re-embedding. The card flags the gated CC BY-NC-ND licence and the low expected gain: in P29, UNI2-h had a lower survival C-index than H-optimus-1.

### I41

**[E608](../index.html#E608)**: Fine-tune the pretrained Prov-GigaPath LongNet slide encoder on the index. Factor `training`, coverage `partially_tested`, papers P11, P13, P43.

We have tested learned MIL aggregation before, and none of it helped: gated attention on H-optimus-1 L1 gave no gain over the ridge (MP-H1-L1-MIL), TransformerMIL was the worst aggregator, and region pooling gave no gain (E509). The repository has no Prov-GigaPath or LongNet code, and no pretrained slide encoder has ever been fine-tuned here. The planned card I41 fine-tunes gigapath_slide_enc12l768d, using the Cohen et al. recipe fixed in advance, on Prov-GigaPath tiles of the E563 residual90 CM5 L1 tile set. Those tiles depend on the I06 dataset card, which must exist before any run. The card compares against E563 (primary, grouped OOF, go rule dAUROC >= +0.005 with CI > 0 and MAE not worse) and against the frozen I12 slide-encoder ridge, which isolates the effect of fine-tuning. It flags that the gated weights are for research use only, and that the Cohen code casts labels to long, which would truncate the index.

### I42

**[E609](../index.html#E609)**: Train gated ABMIL on random 512-tile bags, with and without mean-embedding tile replacement. Factor `training`, coverage `partially_tested`, papers P04, P05, P30, P33, P21, P43.

Our gated-ABMIL recipe already trains on a fresh random 1,024-tile bag each epoch with full-bag inference (SingleScaleDataset train_tile_cap, ABMIL presets). MP-H1-L1-MIL, which most likely used it (verify via MLflow params), did not beat the H-optimus-1 ridge, and tile-budget experiments show the ridge does not depend on bag size. Untested so far: 512-tile bags, mean-embedding tile replacement (p=0.25), and any MIL on residual90 bags or grouped OOF.

### I43

**[E610](../index.html#E610)**: Replace the H-optimus-1 mean ridge with TransMIL using PPEG on the real L1 tile grid. Factor `training`, coverage `partially_tested`, papers P38.

TransformerMIL without positional encoding was the worst aggregator on L3 Virchow2 tissue bags (MP-L3-TRANSFORMER-MIL-SWEEP, MP-SWEEP-OCT17-SEEDS). The only positional-encoding test (sinusoidal, MP-L3-SPATIAL-TRANSFORMER-MIL, with its shuffle control) diverged and cannot be read. MP-H1-L1-MIL found that gated-attention and mean MIL on H1 L1 bags do not beat the ridge. No experiment has tried PPEG, Nystrom attention or the TransMIL optimizer recipe, and no transformer MIL has been run on the residual90 H1 baseline. It adds two controls, PPEG off and shuffled grid positions, a target-scale sanity gate, and a descriptive validation arm. It also flags that the TransMIL repository has no licence (reimplement it) and that H1 is CC BY-NC-ND.

### I44

**[E611](../index.html#E611)**: Add a peri-epithelial 50 um stromal TIL scalar to the H-optimus-1 residual90 ridge. Factor `other`, coverage `partially_tested`, papers P22, P23, P25, P10, P24.

I44 is partially tested. Global TIL scalars already gave no clear gain: as a weighting branch in E24 and as slide summaries in E26 (frozen in E30; independent scoring in E55 is blocked). Those scalars were Virchow2 L2 embedding-student estimates of TIL content inside cancer-mask (CM5) tiles, made before residual90. No run has used whole-slide MuTILs, a 50 um stromal band around epithelium, or H-optimus-1. It appends the peri-epithelial band TIL fraction to the E563 baseline in a nested stacker, with a second comparison against global stromal TIL to test the TILseg (P25) spatial claim. TIAger and TILseg are flagged as non-commercial and not used. The card passes the register's validate_record check.

### I45

**[E612](../index.html#E612)**: Add a peri-epithelial stroma H-optimus-1 mean beside the CM5 residual90 mean. Factor `mask`, coverage `partially_tested`, papers P09, P22, P23, P25, P10.

Context and stroma branches outside CM5 have been tested only at L3 with Virchow2 and unfiltered or epithelial-overlap-gated context (MP-L3-CTX-POOL was worse; MP-L3-CTX-BOUND and MP-L3-CTX-HE gave no clear gain or mixed results), and H1 tissue-only bags lost to CM5 (MP-H1-L1-MIL). No experiment has used a distance-to-epithelium stroma band, H1 L1 residual90 tiles or nested selection of d and alpha. The card proposes a second H1 mean over non-CM5 residual90 stroma within d um of epithelial clusters >=797 um2, concatenated with the E563 CM5 mean. It includes a nested-alpha CM5-only control and a count-matched random-tissue control, and needs a new dataset card first; note that the tissue bags are capped at 3,000 tiles per slide and the 50 um band is below the 112 um tile size.

### I46

**[E613](../index.html#E613)**: Review exact E563 ridge tile contributions by clustered pathologist concepts. Factor `review`, coverage `partially_tested`, papers P30, P01, P33, P07, P13, P36, P14, P11, P48, P12, P42.

Partially tested. Exact tile-removal and additive decompositions exist only for single slides on older Virchow2 or L2 heads (E560, E209). Blinded morphology reviews (E430, E469) and concept reviews (MP-M3-S1-REVIEW, MP-K16-CONCEPT-DICTIONARY, E223) covered pre-residual90 models and found no miss-specific signal. The project has no Leiden or HoVer-Net code, and no cohort-level clustered attribution with a powered blinded chi-square/BH test exists for the E563 H-optimus-1 residual90 ridge. The card adds exact per-tile E563 contributions from replayed fold heads, Leiden concept clusters tested against random panels and class-wise cluster-drop dAUROC, MAE and miss shifts. It is interpretive only: a concept can feed a later go-rule card only if it reaches q<0.05 enrichment and moves the two assay classes in opposite directions. It flags the CC BY-NC-SA HoVer-Net PanNuke weights and CC BY-NC-ND H-optimus-1 licences.

### I47

**[E614](../index.html#E614)**: Categorise the E563 confident errors and re-check flagged assay records. Factor `review`, coverage `partially_tested`, papers P40, P34, P25.

Earlier work triaged or counted errors only on older pre-residual90 models: E141 (metadata cross-tab of 39 strong wrong signs), MP-CM5-L2-VISUAL-ERROR-REVIEW (12 test-set misses, one possible block mismatch), the E46/E47/E80 margin and leverage review queues (low margin kept, leverage no clear gain) and E48. None built a pathologist error taxonomy, re-checked assay records or listed influence outliers for the E563 residual90 baseline. It adds a paired refit with corrected labels, scored against the E563 go rule. The card notes that H-optimus-1 is CC BY-NC-ND and that the work needs pathologist time and lab record access.

### I48

**[E615](../index.html#E615)**: Check the frozen E563 ridge against outcomes in TCGA-BRCA HR+/HER2- patients. Factor `evaluation`, coverage `new`, papers P01.

No register record has tested any of our heads against survival outcomes or on outside slides. TCGA-BRCA has only been a mask or nucleus reference (E45, E140, E286), and the independent assay-linked test E511 (with E507) is blocked on access. The draft planned card scores HR+/HER2- TCGA-BRCA diagnostic slides with the frozen E563 head, using each patient's mean score and the assay-sign cutoff of 0 fixed in advance. It then runs KM log-rank and multivariable Cox (age, stage, PR, nodes) on DMFS (primary), DFI and PFI, and compares the result with the CPMP DMFS HRs (3.14 univariable, 2.76 multivariable). The card notes three limits: the in-house dAUROC/MAE go rule cannot be evaluated because TCGA has no assay label, power is low, and the TCGA embedding and mask dataset cards shared with I25 must be created before any production run.

### I49

**[E616](../index.html#E616)**: Lock prevalence-matched sign cutoffs inside H-optimus-1 residual90 training folds. Factor `evaluation`, coverage `partially_tested`, papers P03, P04, P06, P09, P32.

A cutoff learned on training data and replayed unchanged has been tested only before residual90, on Virchow2 L2/L3 CM5. That was one pooled balanced-accuracy (Youden-type) cutoff, which gave mixed or no gain in MP-L1-L2-CUTOFFS and a worse result in MP-L3-REGULARIZATION. Related offset and calibration work (E157, E316, E541/E542) kept or chose the zero threshold. Prevalence-matched cutoffs locked inside each fold have never been tried on the E563 H-optimus-1 residual90 baseline. The card plans that test on CPU with nested inner OOF scores, using Youden as a secondary rule. Because a threshold-only change leaves AUROC and MAE identical by construction, the card replaces the dAUROC go rule with one based on wrong signs (paired CI below zero), no increase in strong high-risk misses, and a cutoff-shifted MAE that is not worse.

### I50

**[E617](../index.html#E617)**: Lock one residual90 evaluation protocol before the E507 read or E511 access. Factor `evaluation`, coverage `partially_tested`, papers P19, P04.

Locked evaluation protocols already exist. E507 has a preregistered one-read rule with family-bootstrap paired AUROC, MAE, a strong-miss guard and a hashed score bundle. E511 freezes its heads and separates a label-free score phase from a custodian outcome join. Both protocols lock parent-mask CM5 heads (E503/E492/E554) rather than the residual90 E563 head that E561/E563 now require. E507 has no frozen H1 cutoff, omits wrong signs and subgroups, and its analyst also joins the outcomes. The card commits one amended protocol before any read. It fixes the E563 head, the I22/I49 cutoffs, a residual90 L2 comparator and pre-named endpoints and subgroups, and a scorer without label access runs the score phase. No compute is needed. (I49 was not found among the drafted cards, so it is referenced by ID only.)

