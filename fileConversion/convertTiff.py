"""
Docstring was generated with Anthropic's Claude Opus 4.8
"""

import json
import lichtfeld as lf
import cv2
from pathlib import Path
import numpy as np
import shutil
import traceback

def convert(inputFolder: Path, rootFolder: Path, projectName: str):
    """Run the full conversion for a single project.

    Creates the project folder path from ``rootFolder / projectName`` and
    delegates the actual work to :func:`convertBands`. Progress is reported
    through the Lichtfeld Studio logger.

    Args:
        inputFolder: Folder holding the raw hyperspectral capture, i.e. the
            ``*_ref_???nm.tiff`` files (either directly or in subfolders).
        rootFolder: Parent directory in which the project folder lives.
        projectName: Name of the project; used as the folder name under
            ``rootFolder``.
    """
    lf.log.info(f"Starting Conversion for project {projectName}. Using input folder {inputFolder} and root folder {rootFolder}")
    projectFolder = rootFolder / projectName
    convertBands(inputFolder, projectFolder)
    lf.log.info(f"Finished Conversion for project {projectName}")

def convertBands(inputFolder: Path, projectFolder: Path):
    """Copy every spectral band image into a per-band folder layout.

    Recursively searches ``inputFolder`` for files matching
    ``*_ref_???nm.tiff`` and copies each one into
    ``projectFolder/img/<band>nm/<viewID>.tiff`` (see :func:`createNewPath`).
    Afterwards :func:`createRGB` is called on the ``img`` folder to derive an
    RGB preview set.

    Exceptions are caught and reported via ``lf.log.error`` rather than
    propagated, so a failure here will not abort the caller.

    Args:
        inputFolder: Folder that is searched recursively for band TIFFs.
        projectFolder: Destination project folder; the ``img`` subfolder is
            created if it does not exist.
    """
    try:
        lf.log.info(f"convertBands called: {inputFolder} -> {projectFolder}")
        (projectFolder / "img").mkdir(exist_ok=True, parents=True)
        lf.log.info("mkdir done")
        for f in inputFolder.rglob("*_ref_???nm.tiff"):
            lf.log.info(f"{f}")
            output = createNewPath(f, projectFolder / "img")
            shutil.copy2(str(f.as_posix()), str(output.as_posix()))
        createRGB(projectFolder / "img")
    except Exception as e:
        lf.log.error(f"convertBands error: {e}")

def createNewPath(input: Path, output: Path):
    """Build the destination path for one band image and create its folder.

    The filename convention is assumed to be
    ``..._<viewID>_<something>_ref_<band>nm.tiff``. The third-to-last
    underscore-separated token is taken as the new file stem (the view /
    capture identifier) and the last token (e.g. ``630nm``) as the spectral
    band, which becomes the subfolder name.

    Args:
        input: Path of the source TIFF whose stem is parsed.
        output: Base output folder (e.g. ``<project>/img``).

    Returns:
        Path: ``output/<band>nm/<viewID>.tiff``. The parent directory is
        created as a side effect; the file itself is not written here.
    """
    newStem = f"{input.stem.split('_')[-3]}.tiff"
    spectralBand = f"{input.stem.split('_')[-1]}"
    newPath = output / spectralBand / newStem
    newPath.parent.mkdir(exist_ok=True, parents=True)
    return newPath

def createRGB(input: Path):
    """Compose 8-bit RGB previews from the three bands closest to R, G and B.

    Expects ``input`` to contain per-band JSON files named ``<band>nm.json``,
    each holding an ordered list of image paths for that band (as written by
    :func:`createConfigFiles`). The bands nearest to 630 nm, 532 nm and 465 nm
    are selected via :func:`closest`, the corresponding images are read with
    OpenCV and processed per view:

    1. stack the three channels,
    2. apply a fixed gain of 5,
    3. normalize by the 16-bit maximum (65535) and clip to [0, 1],
    4. apply a gamma of 0.45,
    5. scale to 8 bit and reorder to BGR for OpenCV.

    Results are written as ``<index>.png`` into a sibling ``rgb`` folder
    (``input.parent / "rgb"``), where ``index`` is the position in the band
    lists.

    Args:
        input: Folder containing the ``<band>nm.json`` config files.

    Returns:
        Path: The folder the PNG previews were written to.
    """
    RGB = [630, 532, 465]
    specBands = sorted([int(sB.stem.split("nm")[0]) for sB in input.iterdir() if sB.suffix == ".json"])
    rgb = [closest(specBands, c) for c in RGB]
    configDir = []
    rgbFolder = input.parent / "rgb"
    rgbFolder.mkdir(exist_ok=True, parents=True)
    lf.log.info(f"Picked following bands for rgb: {rgb}")

    for c in rgb:
        with open(input / f"{c}nm.json", encoding="utf-8") as f:
            configDir.append(json.load(f))
    lf.log.info(f"{len(configDir[0])}")
    for index, (r_path, g_path, b_path) in enumerate(zip(configDir[0], configDir[1], configDir[2])):
        r = cv2.imread(r_path, cv2.IMREAD_UNCHANGED)
        g = cv2.imread(g_path, cv2.IMREAD_UNCHANGED)
        b = cv2.imread(b_path, cv2.IMREAD_UNCHANGED)
        rgbFile = np.stack([r, g, b], axis=-1)
        gained = rgbFile * 5
        normalized = np.clip(gained / 65535, 0, 1)
        corrected = np.power(normalized, 0.45)
        scaled = (corrected * 255).astype(np.uint8)
        # cv2 is BGR so stack as B,G,R for correct output
        bgr = cv2.merge([b_proc := (corrected[:,:,2] * 255).astype(np.uint8),
                         g_proc := (corrected[:,:,1] * 255).astype(np.uint8),
                         r_proc := (corrected[:,:,0] * 255).astype(np.uint8)])
        cv2.imwrite(str(rgbFolder / f"{index}.png"), bgr)

    lf.log.info("DONE CONVERTING TO RGB")
    return rgbFolder

def closest(lst, n):
    """Return the element of a sorted list that is numerically nearest to ``n``.

    Uses a binary search to find the first element >= ``n`` and then compares
    it with its predecessor, so the cost is O(log len(lst)).

    Args:
        lst: Non-empty list of numbers, sorted in ascending order.
        n: Target value to match.

    Returns:
        The value from ``lst`` with the smallest absolute distance to ``n``.
        On a tie the smaller value wins.
    """
    lo, hi = 0, len(lst) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if lst[mid] < n:
            lo = mid + 1
        else:
            hi = mid
    if lo == 0:
        return lst[0]
    if abs(lst[lo] - n) < abs(lst[lo - 1] - n):
        return lst[lo]
    return lst[lo - 1]

def createDictionary(input: Path, bands: dict):
    """Register one band image in the band -> file-list mapping.

    The spectral band is taken from the last underscore-separated token of the
    filename stem (e.g. ``630nm``) and used as the dictionary key. ``bands`` is
    modified in place.

    Args:
        input: Path of a single ``*_ref_???nm.tiff`` file.
        bands: Mapping from band name to a list of file paths (as strings);
            a new list is created for bands seen for the first time.
    """
    spectralBand = input.stem.split("_")[-1]
    bands.setdefault(spectralBand, []).append(str(input))

def createConfigFiles(inputFolder: Path, projectFolder: Path):
    """Write one JSON file per spectral band listing all images of that band.

    Looks for ``*_ref_???nm.tiff`` files directly inside ``inputFolder`` first;
    only if none are found does it fall back to iterating over the immediate
    subfolders and searching those recursively. The collected paths are grouped
    by band (:func:`createDictionary`) and dumped to
    ``projectFolder/config/<band>nm.json``, sorted so that the index of a file
    is consistent across bands. Finally :func:`createRGB` is run on the config
    folder to generate the RGB previews.

    Exceptions are logged via ``lf.log.error`` and the traceback is printed;
    they are not re-raised.

    Args:
        inputFolder: Folder containing the band TIFFs, either flat or one level
            of subfolders deep.
        projectFolder: Project folder in which the ``config`` subfolder is
            created.
    """
    configFolder = projectFolder / "config"
    print(configFolder)
    if not configFolder.exists():
        configFolder.mkdir(exist_ok=True, parents=True)
    lf.log.info(f"Created config folder at {configFolder}.")
    try:
        bands = {}
        directFiles = sorted(inputFolder.glob("*_ref_???nm.tiff"))
        if directFiles:
            lf.log.info(f"Found files directly in input folder, skipping subfolder search.")
            for f in directFiles:
                createDictionary(f, bands)
        else:
            for subfolder in sorted(inputFolder.iterdir()):
                if not subfolder.is_dir():
                    continue
                lf.log.info(f"Processing subfolder: {subfolder.name}")
                files = sorted(subfolder.rglob("*_ref_???nm.tiff"))
                if not files:
                    lf.log.warn(f"No tiff files found in {subfolder}")
                    continue
                for f in files:
                    createDictionary(f, bands)

        for band in sorted(bands.keys()):
            with open(configFolder / f"{band}.json", "w", encoding="utf-8") as f:
                json.dump(bands[band], f, ensure_ascii=False, indent=4)
        createRGB(configFolder)
    except Exception as e:
        lf.log.error(f"Failed to create config file: {e}")
        traceback.print_exc()