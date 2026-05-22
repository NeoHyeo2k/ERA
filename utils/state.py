import streamlit as st

from utils.data import load_attrition_data
from utils.model import load_or_train_model, score_employees


@st.cache_data(show_spinner=False)
def get_data():
    return load_attrition_data()


@st.cache_resource(show_spinner=False)
def get_model_bundle(force_train: bool = False):
    data = load_attrition_data()
    return load_or_train_model(data, force_train=force_train)


@st.cache_data(show_spinner=False)
def get_scored_data(force_train: bool = False):
    data = load_attrition_data()
    bundle = load_or_train_model(data, force_train=force_train)
    return score_employees(data, bundle)


def refresh_artifacts():
    get_model_bundle.clear()
    get_scored_data.clear()

