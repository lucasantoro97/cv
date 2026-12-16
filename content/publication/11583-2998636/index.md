---
title: "A physics-informed framework for feature extraction and defect segmentation in pulsed infrared thermography"
authors:
  - "Luca Santoro"
  - "Raffaella Sesana"
date: 2025-06-01
lastmod: 2026-12-16
date_precision: month
publication_types:
  - article-journal
publication: "Engineering Failure Analysis"
publication_detail: "vol. 175, 109542"
doi: "10.1016/j.engfailanal.2025.109542"
handle: "11583/2998636"
pdf_open: "https://iris.polito.it/bitstream/11583/2998636/1/1-s2.0-S1350630725002833-main.pdf"
tags:
  - Active thermography
  - Machine learning
featured: true
reading_time: false
abstract: "This paper presents a robust and interpretable methodology for defect detection in active infrared thermography data applied to polyvinyl chloride (PVC) specimens. Our approach integrates a physics-based cooling model to describe the transient thermal response of each pixel, from which five primary temporal features are extracted via least-squares fitting. These features are then enriched with local spatial statistics through neighborhood-based computations, resulting in a 15-dimensional descriptor per pixel. The resulting feature set is used to train a random forest classifier, which achieves high overall accuracy (99.3%), competitive intersection-over-union (0.705), and an outstanding ROC AUC (0.998). In contrast to deep encoder–decoder networks that require extensive computational resources and large annotated datasets, the proposed pipeline offers enhanced interpretability and significantly reduced computational overhead. Comparative analysis with state-of-the-art deep learning models, such as those reported in Wei et al., (2023), demonstrates that our approach achieves similar performance while providing a transparent insight into the contribution of each feature. The proposed method is especially suitable for engineering failure analysis where model transparency, rapid evaluation, and integration into existing inspection protocols are critical. Future work will extend the framework to accommodate a broader range of defect types and material systems, aiming to further enhance industrial applicability and diagnostic reliability."
---
