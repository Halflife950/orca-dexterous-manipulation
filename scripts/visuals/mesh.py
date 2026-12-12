"""Depth-buffer rendering of the released visual meshes at recorded rigid poses."""
import ctypes
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

ASSETS = Path(__file__).resolve().parents[2] / "methods/orca_reversal/simulator/assets"
STL = np.dtype([("normal","<f4",3),("vertices","<f4",(3,3)),("attribute","<u2")])
COLORS = {"red":(209,78,65), "green":(54,157,99), "blue":(68,112,201),
          "white":(238,238,233), "yellow":(242,187,48), "cyan":(65,182,187)}

def unit(v):
    return v / np.maximum(np.linalg.norm(v,axis=-1,keepdims=True), 1e-10)

class Camera:
    def __init__(self, names, view):
        directory = ASSETS / "orcahand"
        xml = ElementTree.parse(directory/"orcahand.xml")
        assets = {m.get("name"):m for m in xml.findall(".//asset/mesh")}
        self.groups = []
        for body in xml.findall(".//worldbody//body"):
            for geom in body.findall("geom"):
                ref = assets[geom.get("mesh")]
                mesh = directory / ref.get("file").replace("collision","visual")
                local = np.fromfile(mesh, dtype=STL, offset=84)["vertices"] * np.fromstring(ref.get("scale"),sep=" ")
                quat = np.roll(np.fromstring(geom.get("quat","1 0 0 0"),sep=" "),-1)
                local = local @ Rotation.from_quat(quat).as_matrix().T + np.fromstring(geom.get("pos","0 0 0"),sep=" ")
                color = (208,217,216) if geom.get("class")=="skin" else (76,94,108)
                self.add(names.index(body.get("name")),local,color)

        vertices = []
        for row in (ASSETS/"urdf/cube_multicolor.obj").read_text().splitlines():
            parts = row.split()
            if not parts:
                continue
            if parts[0]=="v":
                vertices.append(np.array(parts[1:],float)*.06)
            elif parts[0]=="usemtl":
                color = COLORS[parts[1]]
            elif parts[0]=="f":
                face = [vertices[int(index.split("/")[0])-1] for index in parts[1:]]
                self.add(names.index("object"),np.array([face]),color)
        self.view = unit(np.array(view))
        side = unit(np.cross([0,0,1],self.view))
        self.basis = np.array([side,-np.cross(self.view,side),self.view],np.float32).T
        self.light = unit(np.array([-.32,-.55,1.]))
        self.build = TemporaryDirectory()
        binary = Path(self.build.name)/"raster.so"
        subprocess.run(["c++","-O3","-shared","-fPIC",str(Path(__file__).with_name("raster.cpp")),"-o",str(binary)],check=True)
        self.paint = ctypes.CDLL(str(binary)).paint
        ptr, integer = ctypes.c_void_p, ctypes.c_int
        self.paint.argtypes = [ptr,ptr,integer,integer,ptr,ptr,integer]

    def add(self, index, faces, color):
        normals = unit(np.cross(faces[:,1]-faces[:,0],faces[:,2]-faces[:,0]))
        self.groups.append((index,faces.astype("f"),normals.astype("f"),np.array(color)))

    def render(self, pose, center, scale, size):
        width,height = size
        frame = np.full((height,width,3),255,np.uint8)
        depth = np.full((height,width),-1e5,np.float32)
        rotations = Rotation.from_quat(pose[:,3:]).as_matrix().astype("f")
        for idx,faces,normals,color in self.groups:
            rt = rotations[idx].T
            screen = np.ascontiguousarray(faces @ (rt @ self.basis) + (pose[idx,:3]-center) @ self.basis,dtype="f")
            screen[:,:,:2] *= scale
            screen[:,:,:2] += [width/2,height/2]
            shade = .62 + .33*np.maximum(normals@(rt@self.light),0) + .09*np.abs(normals@(rt@self.view))
            fill = np.ascontiguousarray(np.clip(shade[:,None]*color,0,255),dtype="uint8")
            self.paint(frame.ctypes.data,depth.ctypes.data,width,height,screen.ctypes.data,fill.ctypes.data,len(faces))
        return Image.fromarray(frame)
