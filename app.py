import streamlit as st
import numpy as np
from PIL import Image
from niva.representation import RepresentationModel
from niva.retrieval import TasteGraph
from niva.recommendation import Recommender

# Page config
st.set_page_config(page_title="NIVA MVP", layout="wide")

# Title and description
st.title("NIVA")
st.markdown("""
**Discover and name your aesthetic patterns.**
Upload images that represent your taste, and we'll recommend items that fit your consistent representation.
""")

# Initialize models (cached)
@st.cache_resource
def load_models():
    rep_model = RepresentationModel()
    graph = TasteGraph() # Uses default ./niva_db
    recommender = Recommender(rep_model, graph)
    return rep_model, graph, recommender

try:
    with st.spinner("Loading models..."):
        rep_model, graph, recommender = load_models()
except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()

# Sidebar for inputs
with st.sidebar:
    st.header("Your Visual Inputs")
    uploaded_files = st.file_uploader("Upload images (Outfits, Interiors, Objects)", type=['png', 'jpg', 'jpeg'], accept_multiple_files=True)

if uploaded_files:
    # Layer 1: Representation
    st.header("Visual Profile")

    input_images = []

    # Display uploaded images in a grid
    cols = st.columns(4)
    for i, file in enumerate(uploaded_files):
        image = Image.open(file).convert('RGB')
        input_images.append(image)
        cols[i % 4].image(image, use_column_width=True)

    # Layer 4: Recommendation
    st.divider()
    st.header("Recommendations")
    st.markdown("Here are adjacent directions you'd likely enjoy:")

    if st.button("Generate Recommendations", type="primary"):
        with st.spinner("Analyzing your taste graph..."):
            results = recommender.recommend(input_images, n_results=3)

        if results and results['ids'] and len(results['ids'][0]) > 0:
            ids = results['ids'][0]
            metadatas = results['metadatas'][0]
            distances = results['distances'][0]

            rec_cols = st.columns(3)
            for i, (id, meta, dist) in enumerate(zip(ids, metadatas, distances)):
                with rec_cols[i % 3]:
                    # In a real app, we would store image paths or URLs.
                    # For MVP, we used URLs in seeding.
                    if 'url' in meta:
                        st.image(meta['url'], caption=meta.get('description', id), use_column_width=True)
                    else:
                        st.write(f"Item: {id}")
                        st.write(meta)
                    # dist is distance. Smaller is better.
                    # Cosine distance: 0 is identical, 2 is opposite.
                    # Convert to similarity for display? 1 - distance is good for small distances.
                    st.caption(f"Match Score: {1 - dist:.2f}")
        else:
            st.warning("No recommendations found.")

else:
    st.info("Upload some images in the sidebar to get started.")
