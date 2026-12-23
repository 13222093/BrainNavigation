# PyInstaller spec for DwiNOS 3.65-ex. Two builds from the same files (build_exe.bat makes both):
#   DWINOS_BUILD=uji  -> dist/DwiNOS_Uji/DwiNOS_Uji.exe   everything, including the testing tools
#   DWINOS_BUILD=lean -> dist/DwiNOS/DwiNOS.exe           the same program without testing.py and
#                                                         testing_page.py (main.py then hides them)
# Copy the whole dist/<name> folder (the .exe needs its _internal folder). Build on Windows.
#
# tracking_b is NOT put inside the exe. stylus.py imports it at run time from the
# Neuronav product/tracking_b folder, so their code stays untouched and their updates need no
# rebuild. The libraries THEIR code imports must still be inside the exe: TRACKING_B_NEEDS.
# -*- mode: python ; coding: utf-8 -*-

import os
from importlib.util import find_spec
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

HERE = Path(SPECPATH)
LEAN = os.environ.get("DWINOS_BUILD", "uji") == "lean"
NAME = "DwiNOS" if LEAN else "DwiNOS_Uji"
THEIR_MODULES = ["config", "geometri", "tracker_core", "pelacak_stylus", "kirim_data", "arsip",
                 "kalibrasi_inti", "setelan_lokal", "stylus_cincin", "led_hilang"]
TRACKING_B_NEEDS = ["cv2", "numpy", "itertools", "json", "os", "shutil", "socket", "sys", "threading", "time"]
TESTING_FILES = ["testing", "testing_page"]
NOT_USED = ["torch", "torchvision", "tensorflow", "scipy", "pandas", "sklearn", "jax",      # large, and only pulled in when
            "tkinter", "IPython", "pytest", "matplotlib"]                                   # this Python happens to have them

hidden = TRACKING_B_NEEDS + collect_submodules("pydicom") + collect_submodules("vtkmodules")
if find_spec("pygrabber"):               # camera names, so step 1 of Kalibrasi can skip virtual cameras
    hidden += collect_submodules("pygrabber") + collect_submodules("comtypes")
datas = collect_data_files("pydicom")

a = Analysis(
    [str(HERE / "main.py")],
    pathex=[str(HERE)],
    datas=datas,
    hiddenimports=sorted(set(hidden)),
    excludes=THEIR_MODULES + NOT_USED + (TESTING_FILES if LEAN else []),
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name=NAME,
          console=False)        # no console window; messages go to dwinos.log in the user's home folder
coll = COLLECT(exe, a.binaries, a.datas, name=NAME)
