

Goal: Train and deploy a 10 m deep learning model that detects karst features (sinkholes, compound sinks, dry valleys, etc.) in Arizona as a **binary semantic segmentation** mask, then converts predictions to **feature polygons/points** and produces a **statewide karst-feature density map**.

**Arizona v1 implementation choices**

- Task: binary semantic segmentation
- Inputs: DEM + slope + multiscale TPI (5/15/30/50 cells at 10 m)
- CRS: NAD83(2011) / UTM Zone 12N; snapped 10 m grid
- Outputs: prob raster → mask → polygons/points → density (features/km²)
- Minimum mapped feature: ≥ 3 pixels (≥300 m²)

---

## 0) Decisions (locked in for v1)

- **Resolution:** 10 m only (v1)
- **Task:** Binary **semantic segmentation** (karst vs not-karst)
- **Outputs:**
  - Probability raster (float 0–1)
  - Binary mask raster
  - Vector features (polygons + centroid points)
  - Statewide density raster / grid (features per km²)
- **Input channels (v1):**
  - DEM (elevation)
  - Slope
  - TPI at 4 scales: circular neighborhoods of **5, 15, 30, 50 cells** (i.e., 50 m, 150 m, 300 m, 500 m radii at 10 m resolution)
- **Evaluation focus:** object-level detection + density error (not just pixel IoU)

**Target CRS:** NAD83(2011) / UTM Zone 12N
    
- **Target pixel size:** 10 m
- **Snap grid:** origin (0,0) in UTM meters; all rasters snapped to this 10 m grid

**Label encoding**

- 1 = karst
    
- 0 = background
    
- -1 = ignore (outside AOI or uncertainty ring)
    
- Loss and metrics always mask out -1 pixels

- **Minimum feature size:** keep polygons ≥ **3 pixels** (at 10 m, ≥ 300 m²)    

---

## 1) Repository + structure (recommended)

- `configs/`  
    Holds **all run settings** so you can reproduce experiments without editing code.
    
    - `data_build.yaml` — where to find DEMs/labels, target CRS/grid, which derivatives to compute (DEM+slope+TPI scales), output paths, nodata rules.
        
    - `train.yaml` — model + training knobs: patch size, batch size, sampling ratios (pos/neg), loss (focal+dice), learning rate, epochs, augmentations, train/val/test AOI lists.
        
    - `infer.yaml` — statewide prediction settings: tile list, window size/overlap, normalization stats to use, checkpoint path, probability threshold(s), output formats.
        
    - `postprocess.yaml` — how to turn masks into features + density: min area filters, morphology cleanup, polygonization settings, density grid size (e.g., 1 km²), smoothing options.
        
- `src/karstnet/`  
    The **actual Python package** (importable), organized by responsibility.
    
    - `data/` — everything about **turning rasters + labels into training batches**:
        
        - rasterize polygons → label masks, apply AOI ignore masks
            
        - generate patch coordinates, stratified sampling, hard negatives
            
        - PyTorch `Dataset` / `DataLoader` code
            
    - `features/` — compute and validate **DEM-derived channels**:
        
        - slope, dem gradient dx, dy, TPI (5/15/30/50), stacking band order, edge/nodata handling
            
    - `models/` — model definitions and loss functions:
        
        - U-Net architecture, input channels, final sigmoid/logits head
            
        - focal loss, dice loss, combined loss wrapper
            
    - `train/` — training orchestration:
        
        - training loop, checkpointing, early stopping
            
        - metric computation (dice/IoU + object-level metrics hooks)
            
        - logging to CSV/W&B, saving example predictions
            
    - `infer/` — inference at scale on big rasters:
        
        - sliding window / tiled inference, overlap blending, stitching
            
        - writing prob + mask rasters consistently (georeferencing intact)
            
    - `post/` — outputs you actually need for hydrology:
        
        - mask cleanup, connected components, polygonization
            
        - filtering (min area, optional shape filters)
            
        - density grid creation (features per km²), export to GPKG/GeoTIFF
            
    - `utils/` — shared utilities you don’t want duplicated:
        
        - geospatial IO (raster read/write), reprojection helpers
            
        - normalization stats calc/apply
            
        - QA plotting helpers and sanity checks (band ranges, nodata, alignment)
            
- `data/`  
    The **on-disk workspace** for inputs/outputs (keeps raw vs derived vs predictions separated).
    
    - `raw/` — source-of-truth inputs:
        
        - downloaded DEM tiles, AOI boundaries, your label polygons
            
    - `derived/` — “ready to train/infer” products:
        
        - stacked multiband rasters (`stack.tif`), label masks (`label.tif`)
            
    - `patches/` — optional cache to speed iteration:
        
        - pre-cut patches or patch indexes (so you don’t retile every run)
            
    - `pred/` — model results:
        
        - per-tile `prob.tif`/`mask.tif`, merged statewide vectors, density layers/rasters
            
- `notebooks/`  
    Optional, but useful for **visual QA and debugging**:
    
    - quicklook overlays (DEM/TPI vs predictions)
        
    - inspecting failure modes (false positives, misses)
        
    - one-off exploratory plots without cluttering `src/`

---

## 2) Data inputs you need (Arizona)

### 2.1 DEM coverage
- Statewide 10 m DEM tiles (or mosaic by region) in consistent projection.

### 2.2 Labels
- Your polygon layer(s) for karst features (AOIs where you mapped features).
- Ensure each AOI has:
  - boundary polygon (where labels are valid)
  - feature polygons (karst = 1)

### 2.3 Splits (by geography)
- Split by **AOI**, not random patches, to avoid leakage:
  - Train AOIs: ~70%
  - Val AOIs: ~15%
  - Test AOIs: ~15%
- Prefer test AOIs in *different physiographic settings* than training AOIs.

Deliverable: `data/splits.json` mapping AOIs → train/val/test.

---

## 3) Feature engineering pipeline (10 m)

Component: `build_features.py` (config-driven)

For each AOI (training) or DEM tile (inference):

### 3.1 Standardize raster grid
- Reproject to target CRS
- Snap to common grid / pixel alignment
- Set nodata consistently
- Optional: fill small nodata holes if needed (document method)

### 3.2 Compute input layers (v1)
- `dem.tif` (float)
- `slope.tif` (degrees or percent — pick one and keep consistent)
- `tpi_5.tif`  (circular neighborhood radius = 5 cells)
- `tpi_15.tif`
- `tpi_30.tif`
- `tpi_50.tif`

**TPI definition (recommended):**
- `TPI = DEM - mean(DEM within neighborhood)`
- Use circular kernel; edge handling documented (reflect/ignore nodata).

### 3.3 Stack to multiband
- Create `stack.tif` with bands in fixed order:
  1. DEM
  2. slope
  3. TPI_5
  4. TPI_15
  5. TPI_30
  6. TPI_50

Deliverable: `data/derived/<AOI_ID>/stack.tif`

---

## 4) Label rasterization (training only)

Component: `build_labels.py`

For each AOI:

### 4.1 Create binary mask
- Rasterize karst polygons to match the stack grid:
  - karst pixels = 1
  - background = 0
- Clip to AOI boundary; outside AOI = nodata (ignored in loss)

### 4.2 Optional “uncertainty buffer” (recommended)
If polygon boundaries are fuzzy:
- Create an **ignore ring** (e.g., 1–2 pixels) around polygons
- Mark those pixels as nodata in the label mask (ignored during training)

Deliverable: `data/derived/<AOI_ID>/label.tif`

---

## 5) Patch dataset builder + sampling strategy (imbalance control)

Component: `make_patches.py` or on-the-fly sampling in dataloader

### 5.1 Patch size + stride
- Start with:
  - patch size: **512×512** (10 m → 5.12 km per side)
  - stride during inference: **256** (50% overlap)
- During training, patch locations are sampled (not uniform grid).

### 5.2 Stratified sampling (critical)
Per epoch:
- 70% “positive” patches: contain ≥1 karst polygon pixel (or ≥0.1% positive pixels)
- 30% “negative” patches:
  - mixture of random background + **hard negatives**
  - hard negatives = areas with sink-like terrain but unlabeled (e.g., high |TPI| or high convergence indicators if you later add them)

Deliverable: reproducible sampling via fixed seed + logged patch IDs.

---

## 6) Model training (v1)

Component: `train.py`

### 6.1 Architecture
- U-Net (binary output) with 6 input channels
- Output: per-pixel probability

### 6.2 Normalization
- Per-channel robust normalization (recommended):
  - compute per-channel median/IQR (or mean/std) from training AOIs
  - apply same stats to val/test/inference

Store: `artifacts/norm_stats.json`

### 6.3 Loss (handles imbalance)
- Start with: **Focal + Dice**
  - Dice emphasizes overlap of sparse positives
  - Focal reduces dominance of easy negatives

### 6.4 Training loop
- Early stopping on validation object-F1 (or Dice if you must)
- Save best checkpoint + last checkpoint
- Log metrics and sample predictions each epoch

Artifacts:
- `artifacts/model_best.pt`
- `artifacts/model_last.pt`
- `artifacts/train_log.csv` (or wandb run)

---

## 7) Evaluation (match your downstream density goal)

Component: `evaluate.py`

Run on **held-out test AOIs**.

### 7.1 Pixel metrics (secondary)
- Dice / IoU on valid pixels (ignore nodata)

### 7.2 Object metrics (primary)
Postprocess prediction mask into polygons and compute:
- Object precision / recall / F1
  - define match: IoU ≥ threshold (try 0.2 and 0.5)
- False positives per km²
- Missed features per km²

### 7.3 Density accuracy (primary)
On a chosen grid (e.g., 1 km² or 2 km²):
- Compare predicted feature count density vs labeled density
- Report:
  - MAE (features/km²)
  - bias (mean error)
  - correlation (optional)

Deliverable: `reports/test_metrics.md` + figures.

---

## 8) Inference pipeline (statewide)

Component: `infer_statewide.py`

### 8.1 Tile loop
For each DEM tile:
- build stack (DEM+slope+TPI scales)
- run sliding-window inference
- write:
  - `prob.tif` (float)
  - `mask.tif` (uint8)

### 8.2 Threshold selection
- Choose threshold from validation curves to balance:
  - recall (don’t miss features)
  - false positives per km² (manageable postprocessing)

Store threshold in config: `infer.yaml`

Deliverable: `data/pred/tiles/<tile_id>/{prob.tif, mask.tif}`

---

## 9) Postprocessing: mask → features (polygons/points)

Component: `postprocess.py`

For each tile:
- clean mask (remove speckle; fill tiny holes)
- connected components → polygons
- filter polygons by:
  - minimum area (e.g., ≥ N pixels)
  - optional max area (to avoid huge false blobs)
  - optional shape filters (circularity/elongation) **only if needed**

Export:
- `features.gpkg` (polygons)
- `features_points.gpkg` (centroids)

Merge all tiles → statewide `az_karst_features.gpkg`

---

## 10) Density mapping (statewide product)

Component: `density.py`

Choose density reporting method:

### Option A: Grid density (recommended)
- Create a statewide grid (hex or square), e.g. **1 km²**
- Count features per cell → `features_per_km2`

### Option B: KDE / smoothed density
- Kernel density estimation on points (choose bandwidth in km)

Outputs:
- `karst_density.gpkg` (grid with counts)
- `karst_density.tif` (rasterized grid or KDE)

---

## 11) QA + sanity checks (must-have)

Component: `qa.py` / notebook
- Random tile quicklooks:
  - DEM / TPI / slope vs predicted mask overlay
- “Edge cases” checks:
  - nodata boundaries
  - tile seam artifacts (overlap + stitching)
  - projection alignment
- Spot-check false positives and missed regions:
  - build a “review set” of 50–200 patches for manual inspection

---

## 12) Iteration roadmap (after v1 works)

1. Add hard-negative mining (from model false positives)
2. Add curvature or openness/SVF if needed
3. Try alternative TPI scales if v1 misses dry valleys:
   - add a larger scale (e.g., 75 or 100 cells) OR a smaller one (e.g., 3 cells)
4. Improve postprocessing to better separate compound features:
   - distance transform + watershed to split instances
5. Move to 1 m model once coverage is adequate (separate pipeline)

---

## Immediate next actions (what to build first)

1. `build_features.py` for DEM + slope + TPI(5,15,30,50) + stack.tif
2. `build_labels.py` rasterize polygons to label.tif with AOI mask + ignore ring
3. `train.py` U-Net + Focal+Dice + stratified patch sampling
4. `evaluate.py` object metrics + density error on held-out AOIs
5. `infer_statewide.py` + `postprocess.py` + `density.py`


# Lessons of Lit Review:

**Semantic segmentation first (not YOLO, not instance)**

Rafique et al. (2022), Zhu et al. (2024), Stefanovski et al. (2024), Da Rocha Nunes de Castro et al. (2024) all show:

- **U-Net-style semantic segmentation is the dominant, most robust approach**
    
- Instance segmentation (Mask R-CNN, YOLO) adds complexity and is only useful when bounding boxes are the scientific goal (hazard mapping), not density estimation
- goal = **counting + density**, not precise object outlines → semantic segmentation + postprocessing is correct.

**DEM-derived inputs only (no RGB, no satellite imagery)**

plan to focus on DEM, slope, and TPI is _very well justified_.

Across studies:

- **Aerial imagery often adds little or nothing** (Rafique et al. 2022)
- RGB imagery is context-dependent and harms generalization
- DEM-derived morphology generalizes better across regions
    

This is especially true for Arizona where:
- vegetation + shadows + land use vary wildly
- DEM morphology is the _hydrologically relevant signal_

**Multiscale terrain context**

use of **TPI at multiple scales** is directly supported by:

- AMFENet (multiscale feature fusion)
- SinkholeNet discussions of scale sensitivity
- Stefanovski et al. (2024) emphasis on context in doline delineation
- The repeated observation that **single-scale terrain attributes miss compound features and dry valleys**

chosen scales (5, 15, 30, 50 cells at 10 m) are reasonable and defensible.

**Avoiding hillshade as a primary input**

probably best practice, even though one paper contradicts it.
Most studies (Rafique 2022, Zhu 2024) show:
- hillshade is **illumination-dependent**
- performance gains are inconsistent
- generalization suffers

One Anatolia YOLO study found hillshade helpful, but:
- different task (object detection)
- different metric (mAP)
- different geology
- different DEM creation method

For Arizona recharge science, hillshade should remain **optional / experimental**, not core.