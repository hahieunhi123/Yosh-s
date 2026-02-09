import numpy as np
from typing import List, Dict, Any
from PIL import Image
from niva.representation import RepresentationModel
from niva.retrieval import TasteGraph

class Recommender:
    def __init__(self, representation_model: RepresentationModel, taste_graph: TasteGraph):
        self.model = representation_model
        self.graph = taste_graph

    def recommend(self, images: List[Image.Image], n_results: int = 5) -> Dict[str, Any]:
        """
        Takes a list of user input images, aggregates their embeddings, and queries for recommendations.
        """
        if not images:
            return {}

        # 1. Get embeddings for all input images
        # The model returns an array of shape (N, D)
        embeddings = self.model.encode_image(images)

        # 2. Aggregate embeddings (mean pooling) to get a "Taste Vector"
        # If multiple images, average them. If single image, it's just the embedding.
        if len(embeddings.shape) == 2:
            taste_vector = np.mean(embeddings, axis=0)
        else:
            taste_vector = embeddings

        # 3. Query the Taste Graph
        results = self.graph.query(taste_vector, n_results=n_results)

        return results
