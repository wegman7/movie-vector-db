# %% [markdown]
# # 🎬 Simple Movie Vector Database with FAISS
# This notebook shows how to:
# 1. Create a small dataset of movie descriptions
# 2. Embed them with SentenceTransformers
# 3. Store and search in a FAISS vector index
# 4. Save and reload your mini database

# %% [markdown]
## 1️⃣ Setup

# Install required packages:
# !pip install sentence-transformers faiss-cpu

# %%
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle

# %% [markdown]
## 2️⃣ Create a Tiny Movie Dataset

# %%
movies = [
    ("Interstellar", "A team travels through a wormhole to find a new home for humanity."),
    ("The Martian", "An astronaut is stranded on Mars and must survive until rescue."),
    ("Gravity", "Two astronauts fight to survive after debris destroys their shuttle."),
    ("Inception", "A thief enters dreams to plant an idea in a target's mind."),
    ("The Godfather", "A mafia family navigates power, loyalty, and betrayal."),
    ("Finding Nemo", "A clownfish crosses the ocean to rescue his son."),
    ("Mad Max: Fury Road", "Post-apocalyptic car chases across the desert to escape a tyrant."),
    ("Toy Story", "Toys come to life and grapple with friendship and change."),
]

titles = [t for t, _ in movies]
descriptions = [d for _, d in movies]

# %% [markdown]
## 3️⃣ Build Embeddings and a FAISS Vector Index

# %%
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

embeddings = model.encode(descriptions, normalize_embeddings=True)
embeddings = np.asarray(embeddings, dtype="float32")

index = faiss.IndexFlatIP(embeddings.shape[1])  # Inner product for cosine similarity
index.add(embeddings)

print(f"Indexed {index.ntotal} movie descriptions.")

# %% [markdown]
## 4️⃣ Define a Simple Search Function

# %%
def search(query: str, k: int = 3):
    q_emb = model.encode([query], normalize_embeddings=True).astype("float32")
    scores, idxs = index.search(q_emb, k)
    results = []
    for score, idx in zip(scores[0], idxs[0]):
        results.append({
            "title": titles[idx],
            "description": descriptions[idx],
            "score": float(score)
        })
    return results

# %% [markdown]
## 5️⃣ Try a Few Example Queries

# %%
for q in ["space survival", "crime family drama", "animated toys", "post-apocalyptic chase"]:
    print(f"\n🔍 Query: {q}")
    for r in search(q, k=3):
        print(f"  - {r['title']}  (score={r['score']:.3f})")

# %% [markdown]
## 6️⃣ Save the Vector Database to Disk

# %%
faiss.write_index(index, "movie_index.faiss")
with open("movie_meta.pkl", "wb") as f:
    pickle.dump({"titles": titles, "descriptions": descriptions}, f)

print("✅ Saved FAISS index and metadata.")

# %% [markdown]
## 7️⃣ (Optional) Load the Vector Database Later and Search Again

# %%
index2 = faiss.read_index("movie_index.faiss")

with open("movie_meta.pkl", "rb") as f:
    meta = pickle.load(f)

titles2 = meta["titles"]
descriptions2 = meta["descriptions"]

print(f"✅ Loaded index with {index2.ntotal} items.")

# quick test query
query = "toys"
q_emb = model.encode([query], normalize_embeddings=True).astype("float32")
scores, idxs = index2.search(q_emb, 3)
print(f"\n🔍 After reload, query: {query}")
for score, idx in zip(scores[0], idxs[0]):
    print(f"  - {titles2[idx]}  (score={score:.3f})")
