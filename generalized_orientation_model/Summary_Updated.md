# Generalized Orientation Model

## 1. UMAP training on simulated datasets (single phase)
- Datasets:
  - nickel (fcc)
  - ferrite (bcc)
  - sigma steel (tetragonal)
- Data preparation:
  - For each phase, we define reference orientations **R₀** by aligning a set of high-symmetry zone axes (e.g., ⟨001⟩, ⟨011⟩/⟨110⟩, ⟨111⟩ for cubic crystals) with the detector normal (pattern center direction), and generate the corresponding Kikuchi patterns by projecting from the EBSD master pattern.
  - Around each reference orientation $R_0$, we sample a random misorientation $\Delta R$ from an isotropic distribution in $\mathrm{SO}(3)$ constrained to small angles:

    - the rotation axis $\mathbf{n}$ is drawn uniformly on the unit sphere $S^2$,  
    - the rotation angle $\theta$ is sampled within $[0, \theta_{\max}]$ (with $\theta_{\max}=15^\circ$).
  - The perturbed orientation is then given by $R = R_0 \circ \Delta R$ (right-multiplication), ensuring that the generated patterns form a local neighborhood in orientation space around each high-symmetry zone axis.  
  - To emulate experimental variability, we apply controlled noise augmentations (e.g., additive Gaussian noise at multiple levels) to the simulated patterns.

- Training:
  - Fit UMAP on each single-phase dataset independently.
  - Typical hyperparameters: component_number(3), n_neighbors (5–150), min_dist (0.0–0.5), metric (euclidean or orientation-aware/cosine here).
- Visualization
![UMAP embedding visualization for nickel dataset](./umap_train_results/umap_train_simualted_embedding_all_nickel.png) 
![UMAP embedding visualization for ferrite dataset](./umap_train_results/umap_train_simualted_embedding_all_ferrite.png) 
![UMAP embedding visualization for sigmasteel dataset](./umap_train_results/umap_train_simualted_embedding_all_sigmasteel.png) 

  - For these three different phases with different Bravais lattice (fcc, bcc, tetragonal) but all three zone axis (high point-group symmetry), umap works well for segmenting three group of orientations? with distinct hyperparameters (need to investigate more deeply later) even for the noisy dataset
## 2. Transfer test
- Goal: apply a single-phase UMAP (component=3) model to transform another dataset in the same space.
- Steps:
  - Load the single-phase (nickel) UMAP model and call transform() on the target data.
  - Evaluate transfer quality via visualization, cluster overlap,
  - Visualization
  ![UMAP embedding visualization for transformed ferrite dataset](./umap_outputs_3d/route1_fit_Ni_transform_others_ferrite.png)
  ![UMAP embedding visualization for transformed ferrite plus nickel dataset](./umap_outputs_3d/route1_fit_Ni_transform_others_ni_ferrite.png)
  - No domain shift was observed between the two phases. The 3-component UMAP model trained on nickel is able to segment nickel orientation clusters, and the learned embedding can also be successfully transferred to ferrite, despite ferrite having a different Bravais lattice (BCC vs. FCC).
  Interestingly, the ferrite orientations are also dominated by the typical {001}, {110}, and {111} families, which overlap with the orientation indexing of nickel. This suggests that the UMAP embedding is not purely data-specific but is likely directly correlated with crystallographic orientation indexing.
  However, because the two phases exhibit little to no domain shift, the transferred 3-component embedding does not provide clear phase separation, indicating that this single-phase-trained UMAP mainly captures orientation-driven structure rather than phase-specific features.
  - But for the sigma-steel which has three distinct high-symmetry zone axes ({001}, {100}, and {110}), the umap trained with nickel dataset is transformed to embed sigma-steel dataset, and the result shows the model is sensitive to symmetry since an embedding trained on FCC patterns generalizes better to another cubic phase (BCC ferrite) than to a tetragonal σ-phase.
  ![UMAP embedding visualization for transformed sigma steel dataset](./umap_outputs_3d/route1_fit_Ni_transform_others_Sigma_steel.png)
## 3. Generalized UMAP
### 3.1 Training on multi-phases
- Combine multiple phase datasets (balanced 2400 samples for each class) to train one umap model; 
![UMAP embedding visualization for all three dataset](./umap_outputs_3d/route2_jointFit_Z12_PCA3_ni_ferrite_sigma_steel.png)
- knn classifier for the embedding vector implies the zone accuracy 0.8458 for three phases, and 0.9823 for two phases (nickel/ferrite); phase accuracy 0.4694 for three but 0.621875 for two
- These results suggest that as the number of phases increases—especially when incorporating phases with distinct crystal symmetry (e.g., tetragonal σ-steel)—the learned embedding becomes increasingly dominated by inter-phase variability. Consequently, the separability of orientation-related features (zone axes) in the latent space degrades (zone accuracy decreases from 0.9823 for two cubic phases to 0.8458 for three phases). This indicates that a more structured representation learning pipeline may be required, such as incorporating a **phase-invariant pre-embedding step** prior to UMAP or adopting symmetry-aware/parametric models to map patterns from different phases into a shared feature space.


### 3.2 Optimizing UMAP
- Add PCA:
  - Optionally run PCA before UMAP to denoise and reduce dimensionality (retain 95% variance or a fixed n_components like 50?).
  - PCA 3d visualization
- Adjust neighbor number:
  - Tune n_neighbors to control local vs. global structure (small values capture local details, larger values capture global relations).
  - Perform grid search (e.g., n_neighbors ∈ {5, 15, 30, 50}) with evaluation metrics (zone and phase accuracy). Zone/ phase accuracy is defined as measuring how well the embedding discriminate patterns belonging to different zone-axis families and different crystallographic phases. A knn classifier is trained on umap embedding vector and we measured the classification accuracy on a held-out test split.
  - The best (relatively) result is zone accuracy 0.9875; phase accuracy 0.6593; the only 3d-Umap embedding for phases (without pre-pca) is 0.9823 for zone, 0.6042 for phase
  - Parameters: umap component number/ number of neighbors/ min distance/ distance metric
  ![PCA visualization_for_umap_embedding_pipeline](./umap_runs/V3_prePCA50_w1_umap12_nn50_md0.15_metriccosine.png)

### Thinking
- Optimization: 
  - Semi-supervised: use a small labelled dataset for training a classifier to predict and classify by phases first and then index the orientation?
  - hierarchical pipeline: 1. phase grating: extraction of crystal-structural related characteristics like reflection, band densities and intensities- Spectral characteristics (radial average of FFT power spectrum), Gradient intensity histogram (HOG-like), band-contrast / entropy / intensity histogram; 2. per-phase orientation embedding
  - Encoder: embedding of crystal-structural related characteristics?
    - physical-informed descriptors as gating/teacher (pseudo labels) 
    - combined descriptors to latent features