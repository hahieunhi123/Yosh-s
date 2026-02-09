from sentence_transformers import SentenceTransformer
from PIL import Image
import numpy as np
from typing import Union, List

class RepresentationModel:
    def __init__(self, model_name: str = 'clip-ViT-B-32'):
        """
        Initializes the CLIP model.
        """
        print(f"Loading model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        print("Model loaded.")

    def encode_image(self, image: Union[Image.Image, List[Image.Image]]) -> np.ndarray:
        """
        Generates embeddings for an image or a list of images.
        """
        return self.model.encode(image)

    def encode_text(self, text: Union[str, List[str]]) -> np.ndarray:
        """
        Generates embeddings for a text or a list of texts.
        """
        return self.model.encode(text)
