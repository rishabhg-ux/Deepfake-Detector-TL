import runpy
import sys
from pathlib import Path

import gdown
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models" / "FFc23.tar"
FILE_ID = "1X0-NYT8KPursLZZdxduRQju6E52hauV0"   # c23 weights linked by mapooon/SelfBlendedImages

if not WEIGHTS.exists():
    WEIGHTS.parent.mkdir(exist_ok=True)
    partial = WEIGHTS.with_suffix(".part")
    if not gdown.download(id=FILE_ID, output=str(partial), quiet=False):
        st.error("Could not download the model weights. Please try again later.")
        st.stop()
    partial.replace(WEIGHTS)

sys.path.insert(0, str(ROOT))
runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
