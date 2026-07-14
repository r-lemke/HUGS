import cv2
import pycolmap
from pathlib import Path
import subprocess
COLMAP_PATH = r"DEFINE/COLMAP/PATH/HERE"

def adjustFolder(folder:Path, out:Path):
    """
    This function runs adjustImageContrast for each image in the folder.
    :param folder: Path to the folder containing the images to adjust
    :param out: Path to export to
    :return:
    """
    out.mkdir(exist_ok=True, parents=True)
    for f in sorted(folder.iterdir()):
        if f.suffix == ".png":
            adjustImageContrast(f, out)

def adjustImageContrast(img:Path, out:Path):
    """
    This function increases the contrast on rgb images, in order to get more features for reconstruction. Worked better with the datasets of this work.
    :param img: Input image path
    :param out: Output image path
    :return:
    """
    brightness = 10
    contrast = 1.5
    original = cv2.imread(img)
    adjusted = cv2.convertScaleAbs(original, alpha=contrast, beta=brightness)
    return cv2.imwrite(str(out / img.name), adjusted)

def featureExtractor(img:Path, db:Path)->subprocess.CompletedProcess[bytes]:
    """
    Runs the CLI colmap feature extractor
    :param img: path to image dir
    :param db: path to database dir
    :return:
    """
    cmd = [
        COLMAP_PATH, "feature_extractor",
        "--image_path", str(img),
        "--database_path", str(db),
        "--ImageReader.camera_model", "SIMPLE_RADIAL"
    ]
    result = subprocess.run(cmd)
    return result

def exhaustiveMatcher(db:Path)->subprocess.CompletedProcess[bytes]:
    """
    Runs the CLI colmap exhaustive matcher
    :param db: colmap database path
    :return:
    """
    cmd = [
        COLMAP_PATH, "exhaustive_matcher",
        "--database_path", str(db),
    ]
    result = subprocess.run(cmd)
    return result

def mapper(img:Path, db:Path, out:Path)->subprocess.CompletedProcess[bytes]:
    """
    Runs the CLI colmap mapper
    :param img: image dir path
    :param db: database dir
    :param out:
    :return:
    """
    out.mkdir(exist_ok=True, parents=True)
    cmd = [
        COLMAP_PATH, "mapper",
        "--image_path", str(img),
        "--database_path", str(db),
        "--output_path", str(out)
    ]
    result = subprocess.run(cmd)
    return result

def imageUndistorter(img:Path, input:Path, out:Path)->subprocess.CompletedProcess[bytes]:
    """
    Runs the CLI colmap undistorter
    :param img: image dir path
    :param input: distorted image path
    :param out: output dir
    :return:
    """
    out.mkdir(exist_ok=True, parents=True)
    distorted = input / "0"
    cmd = [
        COLMAP_PATH, "image_undistorter",
        "--image_path", str(img),
        "--input_path", str(distorted),
        "--output_path", str(out)
    ]
    result = subprocess.run(cmd)
    return result

def regradePoints(pointsPath: Path)->list:
    """
    obsolete function to adjust point color after undistortion of graded images. Instead image_undistorter can be run on the original rgb images.
    :param pointsPath: path of reconstructed points folder
    :return:
    """
    recon = pycolmap.Reconstruction(str(pointsPath))
    pt = next(iter(recon.points3D.values()))
    return pt.color

def chooseRichestReconstruction(modelFoler:Path)->Path:
    """
    This function chooses the colmap reconstruction model with the most registered images.
    :param modelFoler: path to reconstruction parent folder
    :return: path of richest model
    """
    models = list(modelFoler.iterdir())
    numImg = []
    for m in models:
        recon = pycolmap.Reconstruction(str(m))
        numImg.append(len(recon.images))
    return models[numImg.index(max(numImg))]