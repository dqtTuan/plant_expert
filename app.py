"""Streamlit entry point for the plant expert application."""
import os
from pathlib import Path

import streamlit as st

from plant_expert.ui.chat import render_chat
from plant_expert.ui.diagnosis import diagnosis_context

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="Trợ lý cây trồng")
with st.sidebar:
    diagnosis = diagnosis_context(ROOT)

render_chat(diagnosis, Path(os.environ.get("PLANT_CHAT_DB", ROOT / "data/chat_history.sqlite3")))
