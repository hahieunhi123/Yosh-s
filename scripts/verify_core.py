import sys
import os
import shutil
import numpy as np
from PIL import Image

# Add the project root to the python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from niva.representation import RepresentationModel
from niva.retrieval import TasteGraph
from niva.recommendation import Recommender

def main():
    print("Verifying core modules...")

    # Clean up previous test db if exists
    if os.path.exists("./test_db"):
        shutil.rmtree("./test_db")

    # 1. Initialize models
    print("Initializing RepresentationModel...")
    rep_model = RepresentationModel()

    print("Initializing TasteGraph...")
    # Use a temporary DB for verification
    graph = TasteGraph(db_path="./test_db")

    print("Initializing Recommender...")
    rec_sys = Recommender(rep_model, graph)

    # 2. Create dummy data
    # Create a simple red image
    print("Creating dummy image...")
    img = Image.new('RGB', (224, 224), color = 'red')

    # 3. Add to graph
    print("Adding dummy item to graph...")
    embedding = rep_model.encode_image(img)
    # The add_item method was not implemented in TasteGraph (I implemented add_items),
    # but let's check retrieval.py content again.
    # Ah, I implemented add_items. I should use that.
    graph.add_items(["item_1"], [embedding.tolist()], [{"name": "Red Image", "color": "red"}])

    # 4. Recommendation
    print("Testing recommendation...")
    results = rec_sys.recommend([img], n_results=1)

    print("Results:", results)

    # Verify result
    # Chroma returns lists of lists for queries
    retrieved_id = results['ids'][0][0]
    print(f"Retrieved ID: {retrieved_id}")

    assert retrieved_id == "item_1"
    print("Verification SUCCESS!")

    # Cleanup
    if os.path.exists("./test_db"):
        shutil.rmtree("./test_db")

if __name__ == "__main__":
    main()
