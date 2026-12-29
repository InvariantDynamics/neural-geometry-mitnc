# Evidence Map

This document tracks external anchors and claim safety. It is not a full literature review; it is the repo's initial citation and evidence-control surface.

## Source hierarchy

Prefer:

1. peer-reviewed papers and conference proceedings
2. arXiv/bioRxiv preprints, clearly labeled as preprints
3. official research posts and technical reports
4. GitHub repos and examples
5. blogs, commentary, and social media only as context

## Core sources

| Topic | Source | Evidence class | Safe use |
| --- | --- | --- | --- |
| Goodfire Neural Geometry agenda | Goodfire, “The World Inside Neural Networks,” 2026. https://www.goodfire.ai/research/the-world-inside-neural-networks | official research agenda / lab post | Cite as Goodfire's framing of neural geometry, examples, and SAE-shattering critique. |
| Manifold steering | Wurgaft et al., “Manifold Steering Reveals the Shared Geometry of Neural Network Representation and Behavior,” arXiv:2605.05115, 2026. https://arxiv.org/abs/2605.05115 | preprint / primary technical source | Cite as reported evidence that geometry-aware steering follows behavior manifolds better than linear steering on selected tasks. |
| Manifold steering explainer | Goodfire, “Steering Along Manifolds to Control Neural Networks.” https://www.goodfire.ai/research/manifold-steering | official explainer | Cite for accessible description of weekdays, behavior manifold, activation manifold, Hellinger geometry, and linear steering failures. |
| Representation-computation separation | Feucht et al., “Arithmetic in the Wild: Llama uses Base-10 Addition to Reason About Cyclic Concepts,” arXiv:2605.01148, 2026. https://arxiv.org/abs/2605.01148 | preprint / primary technical source | Cite as reported evidence that Llama 3.1 8B can reuse base-10 Fourier computational features for addition-like cyclic reasoning instead of computing directly in the native concept period. |
| Geometric calculator explainer | Goodfire, “A Geometric Calculator Inside a Neural Network,” 2026. https://www.goodfire.ai/research/a-geometric-calculator | official research blog paired with preprint | Cite for accessible framing of mechanisms and manifolds, general-purpose addition module, and numbers-as-circles explanation. |
| TCAV / concept activation vectors | Kim, Wattenberg, Gilmer, Cai, Wexler, Viegas, and Sayres, “Interpretability Beyond Feature Attribution: Quantitative Testing with Concept Activation Vectors (TCAV),” ICML/PMLR 2018, PMLR 80:2668–2677. https://proceedings.mlr.press/v80/kim18d.html | peer-reviewed conference paper | Cite as canonical concept-vector/probe lineage. |
| Activation Addition / activation engineering | Turner et al., “Steering Language Models With Activation Engineering,” arXiv:2308.10248. https://arxiv.org/abs/2308.10248 | preprint | Cite as activation-steering baseline and linear-vector intervention lineage. |
| Representation Engineering | Zou et al., “Representation Engineering: A Top-Down Approach to AI Transparency,” arXiv:2310.01405. https://arxiv.org/abs/2310.01405 | preprint | Cite as population-level representation monitoring/manipulation lineage. |
| Linear representation hypothesis | Park, Choe, and Veitch, “The Linear Representation Hypothesis and the Geometry of Large Language Models,” arXiv:2311.03658. https://arxiv.org/abs/2311.03658 | ICML 2024 accepted / preprint page | Cite for formalizing linear representation and emphasizing metric/inner-product dependence. |
| Sparse autoencoders | Cunningham, Ewart, Riggs, Huben, and Sharkey, “Sparse Autoencoders Find Highly Interpretable Features in Language Models,” ICLR 2024; arXiv:2309.08600. https://arxiv.org/abs/2309.08600 and https://proceedings.iclr.cc/paper_files/paper/2024/hash/1fa1ab11f4bd5f94b2ec20e794dbfa3b-Abstract-Conference.html | peer-reviewed conference paper / preprint record | Cite for SAE motivation: polysemanticity, superposition, sparse feature directions. |
| UMAP | McInnes, Healy, and Melville, “UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction,” arXiv:1802.03426. https://arxiv.org/abs/1802.03426 | widely used preprint/software paper | Cite for Riemannian/topological foundation of UMAP, with warning that visualizations need validation. |
| Evo 2 | Brixi et al., “Genome modelling and design across all domains of life with Evo 2,” Nature 2026. https://www.nature.com/articles/s41586-026-10176-5 | peer-reviewed Nature article | Cite for Evo 2 architecture, training scale, open artifacts, variant prediction, generation, and mechanistic interpretability findings. |
| Steering reliability / brittleness | Da Silva, Sethuraman, Rajagopal, Hajishirzi, and Kumar, “Steering off Course: Reliability Challenges in Steering Language Models,” ACL 2025, Proceedings of ACL 2025 Long Papers, 19856–19882; arXiv:2504.04635. DOI: 10.18653/v1/2025.acl-long.974. https://aclanthology.org/2025.acl-long.974/ and https://arxiv.org/abs/2504.04635 | peer-reviewed conference paper / preprint record | Cite as external evidence that activation-steering behavior can be unreliable across model/task settings; use to motivate steering gates and simulation-only posture, not as SNO validation. |
| SAE scaling and manifold structure | Zaher, Trzaskowski, Nguyen, and Roosta, “The Geometric Wall: Manifold Structure Predicts Layerwise Sparse Autoencoder Scaling Laws,” arXiv:2605.09887, 2026. https://arxiv.org/abs/2605.09887 | preprint / unreviewed external anchor | Cite only as a recent hypothesis-grade preprint proposing manifold-structure links to SAE scaling; do not present as established scaling law or independent validation of SNO/tomology. |

> ML/AI SME citation-target note — Future methods sections should add verified primary citations for manifold and topology estimators before public expansion: Isomap for geodesic manifold learning; diffusion maps for diffusion geometry; persistent homology / topological data analysis for Betti-style summaries; probability-distribution geometry for Hellinger/Fisher distances; and model calibration / selective prediction for surrogate-observer confidence. These are citation targets, not new evidence for repo claims until exact sources and supported claims are audited.

> Research SME citation-audit note — Treat the Goodfire posts, Wurgaft et al., and Feucht et al. as one closely related May 2026 research cluster unless independent replications or peer-reviewed follow-up sources are added. They can anchor hypotheses and external motivation, but they should not be counted as independent corroboration for SNO, tomology, OSTR, steering safety, arithmetic mechanisms, or biological/clinical claims.

## Foundational citation targets

These are citation targets for future manuscript and public-doc expansion. They are not evidence upgrades for the current repo until each source is independently verified against the exact claim being made.

| Topic needing support | Candidate primary or survey source | Safe use before expansion |
| --- | --- | --- |
| Isomap / geodesic manifold learning | Tenenbaum, de Silva, and Langford, “A Global Geometric Framework for Nonlinear Dimensionality Reduction,” Science 2000, DOI: 10.1126/science.290.5500.2319 | Cite for graph-geodesic manifold-learning lineage and its sampling/connectivity assumptions. |
| Diffusion maps / diffusion distances | Coifman and Lafon, “Diffusion Maps,” Applied and Computational Harmonic Analysis 2006; Coifman et al., “Geometric diffusions as a tool for harmonic analysis and structure definition of data,” PNAS 2005 | Cite for diffusion-distance and multiscale spectral geometry lineage. |
| Persistent homology and TDA | Edelsbrunner, Letscher, and Zomorodian, “Topological Persistence and Simplification,” DCG 2002; Zomorodian and Carlsson, “Computing Persistent Homology,” DCG 2005; Carlsson, “Topology and Data,” Bull. AMS 2009; Edelsbrunner and Harer, Computational Topology, 2010 | Cite for Betti/persistence concepts and limits; do not imply the current threshold-graph adapter is persistent homology. |
| Hellinger/Fisher probability geometry | Hellinger 1909; Bhattacharyya 1943; Amari and Nagaoka, Methods of Information Geometry, 2000 | Cite for probability-distribution geometry and Fisher-style metric language. |
| Calibration and selective prediction | Guo et al., “On Calibration of Modern Neural Networks,” ICML 2017; Geifman and El-Yaniv, “Selective Classification for Deep Neural Networks,” NeurIPS 2017; Platt 1999 for probabilistic calibration lineage | Cite for surrogate-observer calibration, abstention, and risk/coverage reporting. |
| Sparse coding foundation | Olshausen and Field, “Emergence of simple-cell receptive field properties by learning a sparse code for natural images,” Nature 381, 607–609, 1996. DOI: 10.1038/381607a0 | Cite as sparse-coding lineage for SAE/sparse-feature context, not as evidence about transformer internals by itself. |
| Superposition lineage | Elhage et al., “Toy Models of Superposition,” Anthropic Transformer Circuits / arXiv:2209.10652, 2022. https://transformer-circuits.pub/2022/toy_model/index.html and https://arxiv.org/abs/2209.10652 | Cite as industry research / toy-model superposition framing; do not treat as peer-reviewed universal law. |
| Autointerpretability lineage | Bills et al., “Language models can explain neurons in language models,” OpenAI research publication, 2023. https://openai.com/research/language-models-can-explain-neurons-in-language-models | Cite as industry research on automated neuron explanation; do not treat as validation of SAE/tomology claims. |
| Latent steering vectors | Subramani, Suresh, and Peters, “Extracting Latent Steering Vectors from Pretrained Language Models,” Findings of ACL 2022, 669–679; arXiv:2205.05124. https://arxiv.org/abs/2205.05124 | Cite as peer-reviewed predecessor for latent steering-vector methods. |
| Plug-and-play controlled generation | Dathathri et al., “Plug and Play Language Models: A Simple Approach to Controlled Text Generation,” ICLR 2020. https://openreview.net/forum?id=H1edEyBKDS | Cite as controlled-generation / gradient-guided steering lineage, not as geometry-aware steering evidence. |
| Causal abstraction in neural networks | Geiger, Lu, Icard, and Potts, “Causal Abstractions of Neural Networks,” NeurIPS 2021; arXiv:2106.02997. https://arxiv.org/abs/2106.02997 | Cite when discussing causal-chain interpretability and abstraction, distinct from SNO observer-frame mapping. |
| Causal abstraction theory for mechanistic interpretability | Geiger, Lu, Icard, and Potts, “Causal Abstraction: A Theoretical Foundation for Mechanistic Interpretability,” arXiv:2301.04709, 2023. https://arxiv.org/abs/2301.04709 | Cite as preprint/theory background for causal abstraction framing. |
| Mapper / topological summaries | Singh, Mémoli, and Carlsson, “Topological Methods for the Analysis of High Dimensional Data Sets and 3D Object Recognition,” Symposium on Point Based Graphics 2007, 91–100. DOI: 10.2312/SPBG/SPBG07/091-100 | Cite for Mapper-style topological summaries in product/docs context. |
| KL divergence / information distance | Kullback and Leibler, “On Information and Sufficiency,” Annals of Mathematical Statistics 22(1), 79–86, 1951. DOI: 10.1214/aoms/1177729694 | Cite when KL divergence or information-sufficiency language appears in behavior/path metrics. |

> Research SME verification note — SAE and TCAV metadata have been checked against ICLR/arXiv and PMLR records for this evidence map. Da Silva et al. should use arXiv `2504.04635`, not the miscited `2505.01234`. Zaher et al. remains a recent unreviewed preprint and must keep hypothesis-grade framing.

## Goodfire-specific safe claims

Safe:

- Goodfire frames neural geometry as a research agenda for understanding and controlling models via curved internal structures.
- Goodfire's manifold-steering paper reports that manifold-respecting interventions yield more natural behavior trajectories than linear steering on selected cyclic, sequential, graph-like, and physical-dynamics tasks.
- Goodfire's explainer uses behavior distributions over weekdays with Hellinger geometry as an example of behavior space.
- Goodfire and Feucht et al. report a Llama 3.1 8B addition mechanism around layer 18 that operates over Fourier/circular numerical features and is reused across addition-like cyclic tasks.
- Goodfire argues that sparse autoencoder features can fragment a coherent manifold into local semantic patches in at least one slant-rhyme example.

Use with attribution and caution:

- “Tree of life lies on a complex manifold” — cite as Goodfire's report unless independently supported by a peer-reviewed paper.
- “Alzheimer's biomarkers” — cite only as Goodfire's interpretability-derived hypothesis / proof-of-concept, not as validated clinical biology.

Avoid:

- “Manifold steering is universally better than linear steering.”
- “Cyclic concept manifolds are always the computational manifolds used for cyclic reasoning.”
- “The Feucht et al. mechanism is a universal law across model families or all cyclic reasoning tasks.”
- “Neural geometry proves models understand the world.”
- “SAEs are obsolete.”
- “Goodfire discovered validated Alzheimer's biomarkers.”
- “Low-dimensional plots are evidence by themselves.”
- “SNO is trying to replicate Goodfire's causal-chain discovery program.”
- “A structural observer report proves the model uses the detected structure causally.”

## SNO synthesis claims

> SME update note — The repo now implements a cyclic tomology diagnostic chain ending in OSTR. Its evidence class is implemented diagnostic / metadata-only plumbing. It may support internal review of observer-frame compatibility, ambiguity, residual structure, and future dataset design, but it does not upgrade any claim to open-model benchmark evidence, topology recovery, behavior alignment, arithmetic-mechanism evidence, H1/H2 support, or steering safety. The proposed OSTR → signature/fidelity dataset → baseline or MFKAN surrogate observer path remains planned research engineering.

> ML/AI SME claim-boundary note — A surrogate observer trained on OSTR/signature/fidelity rows would be evidence about **predicting the repository's diagnostic labels under its split policy**, not evidence that the model has learned a true state manifold. Public claims should name the supervised target and the split that survived controls; avoid wording such as “discovers latent geometry” unless independently validated against known-geometry positives and destructive controls.

High-confidence synthesis:

- Linear methods remain useful local approximations. A smooth curve is locally linear; concept vectors can behave as tangent directions, chords, secants, or probe-induced projections.
- Global nonlinear structure creates failure modes for linear steering when straight-line paths cut through low-density or invalid activation regions.
- Observer-frame dependence is not incidental. Metric choice, projection choice, layer, token position, and input distribution can change the apparent geometry.
- Representation geometry and computational geometry can diverge. A visible concept manifold may differ from the manifold used by the model to perform an intermediate computation.
- Structural maps are not causal explanations by default. A map can be useful for monitoring, guardrails, and risk localization even before the underlying causal chain is isolated.
- Steering should be downstream of validated navigational awareness: frame fidelity, negative controls, invariant checks, and off-manifold risk estimates come before intervention claims.

Research hypothesis:

- Projection Shadow Error will predict steering failure, while bounded Projection Shadow score will anticorrelate with steering failure.
- LGDisc will identify unstable local navigation regions.
- SAE feature sets can sometimes be reassembled into a manifold atlas rather than treated only as isolated monosemantic directions.

Speculative until validated here:

- Operational incident trajectories and neural activation trajectories obey the same measurable frame-fidelity laws.
- Horizon Geometry Lab can generalize from model internals to agent and infrastructure observability without domain-specific redesign.

## Citation posture for public artifacts

Use explicit evidence language:

- “Goodfire reports...”
- “Wurgaft et al. test...”
- “Kim et al. introduced...”
- “The evidence suggests...”
- “This repo hypothesizes...”

Do not flatten preprints, official posts, and peer-reviewed papers into the same authority class.
