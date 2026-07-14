"""Main panel for HUGS plugin."""

import lichtfeld as lf
from pathlib import Path
from fileConversion import convertTiff as ct
from reconstruct import colmap
from lfsUtils import sceneUtils, projectImageGPU
from reconstruct.colmap import adjustFolder
from compareImages import compareSB
import numpy as np
import time


class MainPanel(lf.ui.Panel):
    """Example plugin panel using the unified Panel API."""

    id = "hugs.main_panel"
    label = "HUGS"
    space = lf.ui.PanelSpace.MAIN_PANEL_TAB
    order = 100
    template = str(Path(__file__).resolve().with_name("main_panel.rml"))

    def __init__(self):
        self._click_count:int = 0
        self._enabled:bool = True
        self._strength:float = 0.35
        self._imgFolder:str = r"IMAGEFOLDER"
        self._rootFolder:str = r"ROOTNAME"
        self._projectName:str = ""
        self._cropBox:str = ""
        self._comparison = ""
        self._thresh = 0.9
        self._selection = np.array([0,0,0], dtype=bool)
        self._cameraCount = 10
        self._minVotes = 7

    def draw(self, ui):
        """
        Draw the main panel. Claude has been used to generate parts of the ui layout.
        :param ui:
        :return:
        """

        self.header(ui)

        if ui.collapsing_header("File Setup", default_open=False):
            ui.text_disabled("Configure input and output folder here.")
            self.fileIO(ui)
            self.setupFiles(ui)

        ui.separator()

        self.sceneUtils(ui)

        self.colmap(ui)

        if ui.collapsing_header("Cropbox Tools", default_open=False):
            ui.label("Match box B to box A")
            if ui.button("Copy Cropbox to all splats"):
                sceneUtils.cropAllSceneSplats(self, "", ui)

        ui.separator()
        self.defineComparison(ui)
        ui.text_wrapped(
            f"enabled={self._enabled} | strength={self._strength:.2f} | clicks={self._click_count}"
        )

    def fileIO(self, ui):
        if ui.button("Set Input Folder…"):
            picked = lf.ui.open_folder_dialog(title="Select input folder", start_dir="")
            if picked:
                self._imgFolder = picked
                lf.log.info(f"Selected input folder: {Path(self._imgFolder).as_posix()}")
        ui.same_line()
        ui.text_wrapped(f"{self._imgFolder}")

    def setupFiles(self, ui):
        if ui.button(f"Setup Tiff Files"):
            if self._imgFolder == "":
                lf.log.error("No input folder selected.")
                return
            elif self._rootFolder == "":
                lf.log.error("No root folder selected.")
                return
            elif self._projectName == "":
                lf.log.warn("No project name selected, setting to HUGS")
                self._projectName = "HUGS"
                ct.createConfigFiles(Path(self._imgFolder), Path(f"{self._rootFolder}/{self._projectName}"))
                return
            ct.createConfigFiles(Path(self._imgFolder), Path(f"{self._rootFolder}/{self._projectName}"))
            lf.log.info("Setup complete.")

    def colmap(self, ui):
        reconfolder = Path(self._rootFolder) / self._projectName / "reconstruction"
        rgbPath = Path(self._rootFolder) / self._projectName / "rgb"
        adjustedImages = reconfolder / "adjusted"
        dbPath = reconfolder / "database.db"
        distortedPath = reconfolder / "distorted"
        undistortedPath = reconfolder / "undistorted"
        if ui.button("Colmap"):
            adjustedImages.mkdir(parents=True, exist_ok=True)
            adjustFolder(rgbPath, adjustedImages)
            colmap.featureExtractor(adjustedImages, db=dbPath)
            colmap.exhaustiveMatcher(dbPath)
            colmap.mapper(rgbPath, dbPath, distortedPath)
            colmap.imageUndistorter(rgbPath, distortedPath, undistortedPath)

    def header(self, ui):
        self._projectName = ui.input_text_enter(
            "Project Name",
            self._projectName
        )[1]

        if ui.button("Set Root Folder…"):
            picked = lf.ui.open_folder_dialog(title="Select output folder", start_dir="")
            if picked:
                self._rootFolder = picked
                lf.log.info(f"Selected root folder: {Path(self._rootFolder).as_posix()}")
        ui.same_line()
        ui.text_wrapped(f"{self._rootFolder}")
        ui.separator()

    def sceneUtils(self, ui):
        if ui.button("Load .ply Files"):
            sceneUtils.loadPretrained(Path(self._rootFolder) / self._projectName / "ply")

    def defineComparison(self,ui):

        self._thresh = float(ui.input_text_enter(
            "Threshold",
            str(self._thresh)
        )[1])
        self._cameraCount = int(ui.input_text_enter(
            "Camera Count",
            str(self._cameraCount)
        )[1])
        self._minVotes = int(ui.input_text_enter(
            "Min Votes",
            str(self._minVotes)
        )[1])
        ui.separator()
        rgb = Path(r"N:\01_artists\Robsen\HUGS") / self._projectName / "rgb"
        if ui.button("RVI"):
            lf.log.info("RVI")
            self._selection = self.viRunner(rgb, "rvi")
        ui.same_line()
        if ui.button("NDVI"):
            lf.log.info("NDVI")
            self._selection = self.viRunner(rgb, "ndvi")
        ui.separator()
        if ui.button("NDVI-SAM"):
            lf.log.info("NDVI-SAM")
            self._selection = self.viRunner(rgb, "ndvi-sam")
        ui.same_line()
        if ui.button("RVI-SAM"):
            lf.log.info("RVI-SAM")
            self._selection = self.viRunner(rgb, "rvi-sam")
        ui.separator()
        if ui.button("Select Splats"):
            lf.get_scene().set_selection_mask(lf.Tensor.from_numpy(self._selection))

    import time

    def viRunner(self, rgb, vi):
        t_start = time.perf_counter()

        scene = lf.get_scene()
        sceneSelect = lf.get_selected_node_name()
        if not sceneSelect:
            lf.log.warn("Please select a node")
            return None
        for n in lf.get_scene().get_nodes():
            print(n.name)
            if (n.name != sceneSelect) and (str(n.type).endswith("SPLAT")):
                scene.get_node(n.name).visible = False
        # all available frames, sorted numerically
        frames = sorted(int(f.stem) for f in rgb.iterdir() if f.suffix.lower() == ".png")

        # subsample to N_VIEWS evenly spaced views for good angular coverage
        if len(frames) > self._cameraCount:
            idx = np.linspace(0, len(frames) - 1, self._cameraCount).round().astype(int)
            frames = [frames[i] for i in idx]

        project_path = str(Path(self._rootFolder) / self._projectName)
        mask_path = str(Path(self._rootFolder) / self._projectName / f"mask/{vi}")

        votes = None
        n_gauss = None
        frame_times = []
        for frame in frames:
            t_frame = time.perf_counter()
            lf.log.info(str(frame))

            # make sure the mask for this frame exists first:
            t_vi = time.perf_counter()
            compareSB.vi(
                nirBand="910nm",
                redBand="630nm",
                cam=frame,
                jsonFolder=Path(self._rootFolder) / self._projectName / "config",
                vi=vi,
                thresh=float(self._thresh)
            )
            vi_dt = time.perf_counter() - t_vi

            t_proj = time.perf_counter()
            contributing = projectImageGPU.runProjection(
                project=project_path,
                frame=frame,
                mask_folder=mask_path,
                apply=False,
                splat_node=lf.get_selected_node_name()
            )
            proj_dt = time.perf_counter() - t_proj

            v = contributing.astype(np.int32)  # (N,) 0/1 for this view
            votes = v if votes is None else votes + v
            n_gauss = v.shape[0]

            frame_dt = time.perf_counter() - t_frame
            frame_times.append(frame_dt)
            lf.log.info(
                f"frame {frame}: {frame_dt:.2f}s "
                f"(mask/vi {vi_dt:.2f}s, projection {proj_dt:.2f}s)"
            )

        selected = votes >= self._minVotes  # (N,) bool — the voted result
        lf.log.info(f"{int(selected.sum())} / {len(votes)} splats selected (>= {self._minVotes}/{len(frames)} views)")

        # ── timing summary ────────────────────────────────────────────────
        total_dt = time.perf_counter() - t_start
        n_frames = len(frame_times)
        avg_frame = (sum(frame_times) / n_frames) if n_frames else 0.0
        # average time per frame, per gaussian (seconds) and a friendlier ns figure
        per_g = (avg_frame / n_gauss) if n_gauss else 0.0
        lf.log.info(
            f"viRunner total: {total_dt:.2f}s over {n_frames} frames | "
            f"avg {avg_frame:.2f}s/frame | "
            f"{n_gauss} gaussians | {per_g * 1e9:.1f} ns/frame/gaussian"
        )

        return selected