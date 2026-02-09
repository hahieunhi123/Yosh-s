# NIVA MVP

NIVA helps people discover and name their aesthetic patterns, then systematically apply them.

This MVP implements the core 4-layer architecture:
1.  **Representation**: Uses CLIP (via `sentence-transformers`) to turn images into embeddings.
2.  **Structure**: Organizes embeddings. (For MVP, this is implicit in the Vector DB).
3.  **Retrieval & Ranking**: Uses ChromaDB to match user inputs against a catalog.
4.  **Recommendation**: Proposes items based on visual consistency.

## Project Structure

- `niva/`: Core logic modules.
    - `representation.py`: Image embedding logic.
    - `retrieval.py`: Vector database management.
    - `recommendation.py`: Recommendation logic.
- `scripts/`: Helper scripts.
    - `seed_data.py`: Downloads sample data and populates the database.
    - `verify_core.py`: Smoke tests for core modules.
- `app.py`: Streamlit frontend application.

## Setup

1.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

2.  Seed the database (this will download sample images):
    ```bash
    python scripts/seed_data.py
    ```

3.  Run the application:
    ```bash
    streamlit run app.py
    ```

## Usage

1.  Open the Streamlit app in your browser.
2.  Upload one or more images that represent your aesthetic taste.
3.  The app will display your "Visual Profile" and recommend similar items from the catalog.
