from . import *
from .glm import glmModel

LANGUAGE_MODELS = {
    "glm": glmModel
}

def get_language_model(language_model_name):
    assert language_model_name in LANGUAGE_MODELS.keys(), f"Language model type {language_model_name} is not supported."
    return LANGUAGE_MODELS[language_model_name]
    
