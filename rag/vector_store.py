import faiss
import numpy as np

from sentence_transformers import SentenceTransformer


class VectorStore:

    def __init__(self):

        print("Loading embedding model...")

        self.embedding_model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

        self.index = None

        self.documents = []

        print("Embedding model loaded successfully!")

    # Add document chunks
    def add_documents(self, chunks):

        embeddings = self.embedding_model.encode(
            chunks,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        embeddings = np.asarray(
            embeddings,
            dtype="float32"
        )

        if self.index is None:

            dimension = embeddings.shape[1]

            self.index = faiss.IndexFlatIP(dimension)

        self.index.add(embeddings)

        self.documents.extend(chunks)

        print("Documents added to FAISS successfully!")

    # Search similar documents
    def search(self, query, top_k=3):

        if self.index is None or not self.documents:
            return []

        query_embedding = self.embedding_model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype="float32"
        )

        k = min(top_k, len(self.documents))

        scores, indices = self.index.search(
            query_embedding,
            k
        )

        results = []

        for index in indices[0]:

            if index >= 0:
                results.append(self.documents[index])

        return results