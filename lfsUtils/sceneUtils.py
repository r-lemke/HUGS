import lichtfeld as lf
from pathlib import Path

def loadPretrained(input:Path):
    scene = lf.get_scene()

    if not scene.get_node("splats"):
        scene.add_group(
            name="splats",
            parent=-1)
    for f in input.iterdir():
        if f.suffix == ".ply" and f.stem not in [n.name for n in scene.get_nodes()]:
            lf.load_file(
                path=f.as_posix(),
                is_dataset=False
            )
            scene.reparent(
                scene.get_node(f.stem).id,
                scene.get_node("splats").id
            )

def cropAllSceneSplats(self, input, ui):
    scene = lf.get_scene()
    nodes = scene.get_nodes()
    cropNode = scene.get_node(input)
    if input == "":
        #check for cropbox object in scene
        cropboxList = [n for n in nodes if str(n.type).endswith("CROPBOX")]
        if len(cropboxList) > 1:
            lf.log.warn(f"Multiple cropboxes found, please select one: {[c.name for c in cropboxList]}")
            return None
        else:
            cropNode = scene.get_node_by_id(cropboxList[0].id)
    lf.log.info(f"Using {cropNode.name}")
    transMatrixOriginal = lf.get_node_transform(cropNode.name)
    parent = cropNode.parent_id
    splats = [n for n in nodes if (n.id not in [parent, cropNode.id]) & str(n.type).endswith("SPLAT")]
    print(splats)
    for s in splats:
        lf.log.info(f"Adding box to {s.name}")
        cropTarget = scene.get_or_create_cropbox_for_splat(s.id)
        cropName = scene.get_node_by_id((cropTarget))
        lf.set_node_transform(cropName.name, transMatrixOriginal)
        cropName.cropbox().min = cropNode.cropbox().min
        cropName.cropbox().max = cropNode.cropbox().max
    return cropNode