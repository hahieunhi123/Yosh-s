import sys
import os
import requests
from PIL import Image
from io import BytesIO

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from niva.representation import RepresentationModel
from niva.retrieval import TasteGraph

SAMPLE_IMAGES = [
    # Furniture / Interior
    {"url": "https://images.unsplash.com/photo-1555041469-a586c61ea9bc?w=600", "id": "furniture_1", "desc": "Green sofa in living room"},
    {"url": "https://images.unsplash.com/photo-1524758631624-e2822e304c36?w=600", "id": "furniture_2", "desc": "Modern beige armchair"},
    {"url": "https://images.unsplash.com/photo-1567225557594-88d73e55f2cb?w=600", "id": "furniture_3", "desc": "Minimalist wooden chair"},
    # Fashion
    {"url": "https://images.unsplash.com/photo-1515886657613-9f3515b0c78f?w=600", "id": "fashion_1", "desc": "Colorful fashion outfit"},
    {"url": "https://images.unsplash.com/photo-1483985988355-763728e1935b?w=600", "id": "fashion_2", "desc": "Street style fashion"},
    # Nature / Textures
    {"url": "https://images.unsplash.com/photo-1501854140884-074bf6b24363?w=600", "id": "nature_1", "desc": "Blue ocean water"},
    {"url": "https://images.unsplash.com/photo-1441974231531-c6227db76b6e?w=600", "id": "nature_2", "desc": "Green forest sunlight"},
]

def download_image(url):
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return Image.open(BytesIO(response.content)).convert("RGB")
    except Exception as e:
        print(f"Failed to download {url}: {e}")
        return None

def main():
    print("Seeding data...")

    rep_model = RepresentationModel()
    graph = TasteGraph() # Uses default ./niva_db

    ids = []
    embeddings = []
    metadatas = []

    for item in SAMPLE_IMAGES:
        print(f"Processing {item['id']}...")
        img = download_image(item['url'])
        if img:
            emb = rep_model.encode_image(img)
            ids.append(item['id'])
            # Assuming add_items handles list of arrays or list of lists
            embeddings.append(emb)
            metadatas.append({"description": item['desc'], "url": item['url']})

    if ids:
        print(f"Adding {len(ids)} items to TasteGraph...")
        graph.add_items(ids, embeddings, metadatas)
        print("Done!")
    else:
        print("No items to add.")

if __name__ == "__main__":
    main()
