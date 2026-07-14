"""
Docstring and code partially generated using Anthropic's Claude Opus 4.8
"""

import numpy as np
import cv2
from pathlib import Path
import json
import lichtfeld as lf

REF_SCALE = 10000.0   # Cubert ReferenceValue100: DN value representing 100% reflectance

# ── SAM config ────────────────────────────────────────────────────────────────
# Set these once to your checkpoint. Loaded lazily and cached, so the model is
# only built on the first -sam call and reused for every frame afterwards.
_SAM_CFG = {
    "checkpoint": r"SAM_CHECKPOIUNT_PATH",  # <-- your path
    "model_type": "vit_h",   # vit_h | vit_l | vit_b (must match the checkpoint)
}
_SAM_PREDICTOR = None


def _get_sam_predictor(checkpoint=None, model_type=None, device=None):
    """Build the SAM predictor once and cache it in a module-level singleton.

    The checkpoint is only loaded on the first call; every later call returns
    the same :class:`SamPredictor`, so the (heavy) ViT weights are not
    re-uploaded to the GPU for each frame. ``torch`` and ``segment_anything``
    are imported lazily so that the non-SAM code paths of this module work
    without them installed.

    Args:
        checkpoint: Path to the SAM ``.pth`` checkpoint. Falls back to
            ``_SAM_CFG["checkpoint"]``.
        model_type: SAM backbone, one of ``vit_h`` / ``vit_l`` / ``vit_b``; must
            match the checkpoint. Falls back to ``_SAM_CFG["model_type"]``.
        device: Torch device string. Defaults to ``cuda`` when available,
            otherwise ``cpu``.

    Returns:
        SamPredictor: The cached predictor, already in eval mode.

    Note:
        The arguments are only honoured on the very first call; afterwards the
        cached predictor is returned regardless of what is passed in.
    """
    global _SAM_PREDICTOR
    if _SAM_PREDICTOR is None:
        import torch
        from segment_anything import sam_model_registry, SamPredictor
        checkpoint = checkpoint or _SAM_CFG["checkpoint"]
        model_type = model_type or _SAM_CFG["model_type"]
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        sam = sam_model_registry[model_type](checkpoint=checkpoint).to(device)
        sam.eval()
        _SAM_PREDICTOR = SamPredictor(sam)
        lf.log.info(f"[sam] loaded {model_type} on {device}")
    return _SAM_PREDICTOR


# ── band / reflectance loading ────────────────────────────────────────────────
def _load_reflectance(path) -> np.ndarray:
    """Read a Cubert ``_ref_`` band image and convert it to a reflectance fraction.

    The frames are 16-bit reflectance in percent, scaled so that a DN of
    ``REF_SCALE`` (10000) corresponds to 100 % reflectance. Dividing by that
    scale yields a float array in roughly [0, 1] (values above 1 are possible
    for specular highlights and are not clipped).

    Args:
        path: Path to the single-band TIFF.

    Returns:
        np.ndarray: float32 array of reflectance fractions, same shape as the
        file on disk.

    Raises:
        FileNotFoundError: If OpenCV cannot read the image.
    """
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"cv2 could not read {path}")
    return img.astype(np.float32) / REF_SCALE        # -> reflectance fraction [0..~1]


def _band_path(cam: int, jsonFolder: Path, band: str) -> str:
    """Look up the image path of one band for one camera in the band config.

    Each ``<band>.json`` in ``jsonFolder`` holds an ordered list of file paths,
    one per view, so the camera index doubles as the list index.

    Args:
        cam: Camera / view index into the band's path list.
        jsonFolder: Folder containing the per-band JSON config files.
        band: Band name matching the JSON filename, e.g. ``"800nm"``.

    Returns:
        str: Path of the band image belonging to ``cam``.
    """
    with open(jsonFolder / f"{band}.json") as f:
        return json.load(f)[cam]


def _load_rgb_uint8(cam, jsonFolder) -> np.ndarray:
    """Load the pre-rendered RGB preview of one camera as an RGB uint8 array.

    The PNG lives in ``<jsonFolder>/../rgb/<cam>.png`` and is stored BGR by
    OpenCV, so it is converted to RGB for SAM. It shares the capture geometry
    with the VI map, meaning prompt points sampled from the VI line up
    pixel-for-pixel with the image SAM segments.

    Args:
        cam: Camera / view index; used as the PNG filename.
        jsonFolder: Folder with the band JSONs; the ``rgb`` folder is its
            sibling.

    Returns:
        np.ndarray: HxWx3 uint8 array in RGB channel order.

    Raises:
        FileNotFoundError: If OpenCV cannot read the PNG.
    """
    rgb_path = jsonFolder.parent / "rgb" / f"{cam}.png"
    img = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cv2 could not read {rgb_path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ── VI computation + prompt sampling ──────────────────────────────────────────
def _compute_vi(nir, red, base) -> np.ndarray:
    """Compute a per-pixel vegetation index from a NIR and a red band.

    Supported indices:

    * ``ndvi`` — ``(nir - red) / (nir + red)``
    * ``rvi``  — ``nir / red``

    Pixels where ``nir + red <= 0`` are set to 0 instead of producing a
    division warning. Note that ``rvi`` is also gated on ``nir + red`` rather
    than on ``red`` alone, so a zero red value can still divide by zero.

    Args:
        nir: Reflectance array of the NIR band.
        red: Reflectance array of the red band, same shape as ``nir``.
        base: Index name, ``"ndvi"`` or ``"rvi"``.

    Returns:
        np.ndarray: The vegetation index map, or an all-zero array (plus a
        warning in the log) if ``base`` is unknown.
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        if base == "ndvi":
            return np.where(nir + red > 0, (nir - red) / (nir + red), 0.0)
        if base == "rvi":
            return np.where(nir + red > 0, nir / red, 0.0)
    lf.log.warn(f"{base} not recognized")
    return np.zeros_like(nir)


def _sample_points(pos_mask, neg_mask, n_pos=40, n_neg=20, erode=5, seed=0):
    """Draw random positive and negative SAM prompt points from two masks.

    ``pos_mask`` is eroded first so the positive points sit in the interior of
    the region rather than on its edges; if erosion would empty the mask, the
    un-eroded mask is kept. Points are then drawn uniformly without replacement
    from the non-zero pixels of each mask (fewer than requested if the mask is
    small, none if it is empty).

    Args:
        pos_mask: Boolean/uint8 mask of the foreground to sample positives from.
        neg_mask: Boolean/uint8 mask of the background to sample negatives from.
        n_pos: Maximum number of positive points.
        n_neg: Maximum number of negative points.
        erode: Side length of the square erosion kernel; ``<= 0`` disables it.
        seed: Seed of the RNG, so the sampling is reproducible per frame.

    Returns:
        tuple: ``(coords, labels, n_pos_actual, n_neg_actual)`` where ``coords``
        is a ``(K, 2)`` float32 array of ``(x, y)`` pixel coordinates (positives
        first), ``labels`` a ``(K,)`` int32 array of 1 for positives and 0 for
        negatives, and the last two ints are how many points were actually
        drawn from each mask.
    """
    rng = np.random.default_rng(seed)
    pos_mask = pos_mask.astype(np.uint8)
    neg_mask = neg_mask.astype(np.uint8)

    if erode > 0 and pos_mask.any():
        eroded = cv2.erode(pos_mask, np.ones((erode, erode), np.uint8))
        if eroded.any():                              # keep interior, unless it empties
            pos_mask = eroded

    def _sample(m, n):
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            return np.empty((0, 2), np.float32)
        idx = rng.choice(len(xs), size=min(n, len(xs)), replace=False)
        return np.stack([xs[idx], ys[idx]], axis=1).astype(np.float32)  # (k,2) x,y

    pos = _sample(pos_mask, n_pos)
    neg = _sample(neg_mask, n_neg)
    coords = (np.concatenate([pos, neg], axis=0)
              if len(pos) or len(neg) else np.empty((0, 2), np.float32))
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))]).astype(np.int32)
    return coords, labels, len(pos), len(neg)


def _sample_prompt_points(vi_arr, thresh, low_thresh=None,
                          n_pos=40, n_neg=20, erode=5, seed=0):
    """Derive SAM prompt points directly from the vegetation index map.

    Positives are taken from pixels above ``thresh`` (confident vegetation),
    negatives from pixels below ``low_thresh`` (confident non-vegetation), so
    the ambiguous band in between contributes no prompts at all. The actual
    sampling is delegated to :func:`_sample_points`.

    Args:
        vi_arr: The vegetation index map.
        thresh: VI value above which a pixel counts as vegetation.
        low_thresh: VI value below which a pixel counts as background. Defaults
            to half of ``thresh``.
        n_pos: Maximum number of positive points.
        n_neg: Maximum number of negative points.
        erode: Erosion kernel size applied to the positive mask.
        seed: RNG seed.

    Returns:
        tuple: Same as :func:`_sample_points` —
        ``(coords, labels, n_pos_actual, n_neg_actual)``.
    """
    if low_thresh is None:
        low_thresh = thresh * 0.5
    pos_mask = (vi_arr > thresh)
    neg_mask = (vi_arr < low_thresh)
    return _sample_points(pos_mask, neg_mask, n_pos, n_neg, erode, seed)


def _run_sam(predictor, coords, labels):
    """Run one SAM prediction with point prompts and return the single best mask.

    ``multimask_output=False``, so SAM returns exactly one mask rather than the
    usual three ambiguity candidates. The predictor must already have had
    ``set_image`` called on it.

    Args:
        predictor: A :class:`SamPredictor` with an image embedding set.
        coords: ``(K, 2)`` array of ``(x, y)`` prompt coordinates.
        labels: ``(K,)`` array of 1 (foreground) / 0 (background) labels.

    Returns:
        tuple: ``(mask, score)`` — a boolean HxW array and SAM's predicted IoU
        confidence for it as a float.
    """
    masks, scores, _ = predictor.predict(
        point_coords=coords,
        point_labels=labels,
        multimask_output=False,
    )
    return masks[0].astype(bool), float(scores[0])


def _background_component(sam_mask):
    """Extract the largest border-touching connected component of a SAM mask.

    A component whose bounding box reaches an image edge and which is large is
    almost certainly the backdrop (Molton / sky) rather than the subject, since
    the plant sits in the interior of the frame. Components that do not touch
    the border are ignored regardless of their size.

    Args:
        sam_mask: Boolean/uint8 mask, typically the output of a first SAM pass.

    Returns:
        np.ndarray: HxW uint8 mask with 1s on the selected background component,
        all zeros if no component touches the border.
    """
    m = sam_mask.astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    H, W = m.shape
    best_i, best_area = 0, 0
    for i in range(1, n):                             # 0 is the (unselected) background label
        x, y = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
        w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]
        touches = (x == 0 or y == 0 or x + w == W or y + h == H)
        if touches and area > best_area:
            best_i, best_area = i, area
    out = np.zeros((H, W), np.uint8)
    if best_i > 0:
        out[labels == best_i] = 1
    return out


def _largest_components(bin_mask, k=3, min_area=0):
    """Keep only the ``k`` largest connected components of a binary mask.

    Components are ranked by pixel area (8-connectivity) and everything outside
    the top ``k`` is dropped, which removes speckle from a thresholded VI map.

    Args:
        bin_mask: Boolean/uint8 input mask.
        k: How many components to keep.
        min_area: Components smaller than this are discarded before ranking.

    Returns:
        np.ndarray: HxW uint8 mask containing the kept components as 1s.
    """
    m = bin_mask.astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    comps = [(i, stats[i, cv2.CC_STAT_AREA]) for i in range(1, n)
             if stats[i, cv2.CC_STAT_AREA] >= min_area]
    comps.sort(key=lambda c: c[1], reverse=True)
    out = np.zeros_like(m)
    for i, _ in comps[:k]:
        out[labels == i] = 1
    return out


def _component_masks(bin_mask, k=None, min_area=0):
    """Split a binary mask into one boolean mask per connected component.

    Unlike :func:`_largest_components`, which merges the survivors into a single
    mask, this returns them separately so SAM can be prompted once per object.

    Args:
        bin_mask: Boolean/uint8 input mask.
        k: Keep at most this many components; ``None`` keeps all of them.
        min_area: Components smaller than this are discarded.

    Returns:
        list[np.ndarray]: Boolean HxW masks, sorted by area in descending order;
        empty if nothing survives the filters.
    """
    m = bin_mask.astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    comps = [(i, stats[i, cv2.CC_STAT_AREA]) for i in range(1, n)
             if stats[i, cv2.CC_STAT_AREA] >= min_area]
    comps.sort(key=lambda c: c[1], reverse=True)
    if k is not None:
        comps = comps[:k]
    return [labels == i for i, _ in comps]


def _dark_mask(rgb, dark_thresh=35):
    """Find near-black pixels, i.e. the Molton backdrop.

    Brightness is approximated by the maximum of the three channels, so a pixel
    only counts as dark when *every* channel is below the threshold. This is
    purely photometric and therefore independent of the vegetation index.

    Args:
        rgb: HxWx3 uint8 image.
        dark_thresh: Per-channel ceiling below which a pixel is considered dark.

    Returns:
        np.ndarray: Boolean HxW mask, True on dark pixels.
    """
    return (rgb.max(axis=2) < dark_thresh)


# ── main entry ────────────────────────────────────────────────────────────────
def vi(nirBand: str, redBand: str, cam: int, jsonFolder: Path, vi: str, thresh: float,
       n_pos=40, n_neg=20, n_objects=3, min_area=400,
       dark_thresh=35, max_bg_overlap=0.35,
       sam_checkpoint=None, sam_model_type=None):
    """
    vi in {"ndvi", "rvi"}            -> plain threshold mask (unchanged).
    vi in {"ndvi-sam", "rvi-sam"}    -> VI seeds +/- prompts, SAM output is mask.
    vi in {"ndvi-sam2", "rvi-sam2"}  -> multi-object: near-black pixels (Molton)
                                        and any bright edge-anchored background
                                        are excluded from the VI, then SAM is run
                                        once per remaining object blob and the
                                        results are unioned. A per-object result
                                        that leaks into the excluded region is
                                        dropped.

    In every case the mask is written to  <jsonFolder>/../mask/<vi>/<cam>.png,
    so runProjection(mask_folder=.../mask/<vi>) reads it with no changes.

    Pipeline:
        The NIR and red bands for ``cam`` are loaded as reflectance and reduced
        to a VI map. Without SAM the mask is simply ``vi_arr > thresh``. With
        SAM, the RGB preview is embedded once and a first VI-seeded prediction
        (pass 1) is made; the multi-object variant additionally builds an
        exclusion region from the dark backdrop plus pass 1's border-anchored
        component, splits the remaining above-threshold VI into blobs, and runs
        SAM per blob. Objects whose result overlaps the exclusion region by more
        than ``max_bg_overlap`` are discarded, and if nothing survives (or no
        blob is found at all) the pass-1 mask is used as a fallback.

    Args:
        nirBand: Name of the NIR band, matching its JSON config, e.g. ``"800nm"``.
        redBand: Name of the red band, e.g. ``"670nm"``.
        cam: Camera / view index; selects the frame and names the output PNG.
        jsonFolder: Folder holding the per-band JSON configs. The ``rgb``,
            ``mask`` folders are resolved relative to its parent.
        vi: Mode string — ``ndvi`` / ``rvi``, optionally suffixed with ``-sam``
            or ``-sam2``. Also used as the output subfolder name.
        thresh: VI threshold separating vegetation from background.
        n_pos: Maximum positive prompt points per SAM call.
        n_neg: Maximum negative prompt points per SAM call.
        n_objects: Maximum number of object blobs segmented individually.
        min_area: Minimum pixel area for a blob to be treated as an object.
        dark_thresh: Per-channel ceiling for the near-black backdrop mask.
        max_bg_overlap: Fraction of a per-object SAM mask allowed to fall inside
            the exclusion region before that object is dropped.
        sam_checkpoint: Optional SAM checkpoint override (first call only).
        sam_model_type: Optional SAM backbone override (first call only).

    Returns:
        np.ndarray: HxW uint8 mask with values 0 / 255, identical to the PNG
        written to ``<jsonFolder>/../mask/<vi>/<cam>.png``.

    Note:
        ``two_pass`` is set from ``vi.endswith("-sam")``, so the multi-object
        branch currently runs for the ``-sam`` suffix while ``-sam2`` takes the
        single-pass branch — the inverse of the mapping described above. Left
        as-is here since the behaviour was not to be changed.
    """
    jsonFolder = Path(jsonFolder)
    base     = vi.split("-")[0]          # "ndvi" / "rvi"
    use_sam  = "-sam" in vi
    two_pass = vi.endswith("-sam")

    nir = _load_reflectance(_band_path(cam, jsonFolder, nirBand))
    red = _load_reflectance(_band_path(cam, jsonFolder, redBand))
    vi_arr = _compute_vi(nir, red, base)

    if not use_sam:
        # ── plain VI threshold mask ────────────────────────────────────────────
        mask = (vi_arr > thresh).astype(np.uint8) * 255

    elif not (vi_arr > thresh).any():
        lf.log.warn(f"[{vi} {cam}] no pixels above thresh={thresh}; empty mask")
        mask = np.zeros(vi_arr.shape, np.uint8)

    else:
        rgb = _load_rgb_uint8(cam, jsonFolder)
        predictor = _get_sam_predictor(sam_checkpoint, sam_model_type)
        predictor.set_image(rgb)                      # embed once, reuse both passes

        # ── pass 1: VI-seeded SAM (same as single-pass -sam) ──────────────────
        coords, labels, np1, nn1 = _sample_prompt_points(
            vi_arr, thresh, n_pos=n_pos, n_neg=n_neg
        )
        sam1, score1 = _run_sam(predictor, coords, labels)

        if not two_pass:
            mask = sam1.astype(np.uint8) * 255
            lf.log.info(f"[{vi} {cam}] SAM score={score1:.3f} "
                        f"pos={np1} neg={nn1} veg={mask.mean()/255:.1%}")
        else:
            # ── build the exclusion region ────────────────────────────────────
            #   dark  : near-black Molton (index-independent)
            #   bg    : bright, edge-anchored background caught by pass-1 SAM
            dark = _dark_mask(rgb, dark_thresh)
            bg   = _background_component(sam1) > 0
            exclude = dark | bg

            vi_fg = (vi_arr > thresh) & ~exclude
            obj_masks = _component_masks(vi_fg, k=n_objects, min_area=min_area)

            if not obj_masks:
                lf.log.warn(f"[{vi} {cam}] no object blobs after exclusion; "
                            f"falling back to pass-1 mask")
                mask = sam1.astype(np.uint8) * 255
            else:
                # negatives shared by every object: the excluded region + low-VI
                neg_mask = exclude | (vi_arr < thresh * 0.5)

                final = np.zeros(vi_arr.shape, dtype=bool)
                kept = 0
                for om in obj_masks:
                    coords_i, labels_i, npi, _ = _sample_points(
                        om, neg_mask, n_pos=n_pos, n_neg=n_neg
                    )
                    if npi == 0:
                        continue
                    sam_i, _ = _run_sam(predictor, coords_i, labels_i)
                    area = int(sam_i.sum())
                    if area == 0:
                        continue
                    # drop objects whose SAM result bleeds into the background
                    leak = int((sam_i & exclude).sum()) / area
                    if leak > max_bg_overlap:
                        continue
                    final |= sam_i
                    kept += 1

                if kept == 0:
                    lf.log.warn(f"[{vi} {cam}] all objects leaked into bg; "
                                f"falling back to pass-1 mask")
                    mask = sam1.astype(np.uint8) * 255
                else:
                    mask = final.astype(np.uint8) * 255
                    lf.log.info(f"[{vi} {cam}] SAM2 objects={kept}/{len(obj_masks)} "
                                f"dark={dark.mean():.1%} bg={bg.mean():.1%} "
                                f"veg={mask.mean()/255:.1%}")

    outDir = jsonFolder.parent / "mask" / vi
    outDir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(outDir / f"{cam}.png"), mask)

    lf.log.info(f"[{vi} {cam}] {base} med={np.median(vi_arr):.3f} "
                f"min={vi_arr.min():.3f} max={vi_arr.max():.3f} "
                f"| veg={mask.mean()/255:.1%}")
    return mask