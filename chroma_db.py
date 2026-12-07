import chromadb
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any, Optional, Union
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)



class ChromaDBManager:
    def __init__(
        self,
        collection_name: str = "portfolio",
        persist_directory: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db"),
    ):
        self.collection_name = collection_name
        self.persist_directory = persist_directory

        # Load embedding model
        self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        logger.info("Embedding model loaded successfully.")

        # Initialize ChromaDB Persistent Client
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.collection = self._get_or_create_collection()

    def _get_or_create_collection(self):
        try:
            collection = self.client.get_collection(self.collection_name)
            logger.info(f"Loaded existing collection: {self.collection_name}")
            return collection
        except Exception:
            collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(f"Created collection: {self.collection_name}")
            return collection

    def add_portfolio_items(
        self,
        texts: List[str],
        metadatas: List[Dict[str, Any]],
        ids: Optional[List[str]] = None,
    ) -> None:
        if len(texts) != len(metadatas):
            raise ValueError("texts and metadatas must have the same length.")

        # Convert texts to embeddings and then to list
        embeddings = self.embedding_model.encode(texts).tolist() # type: ignore

        if ids is None:
            ids = [str(i) for i in range(len(texts))]

        try:
            # Convert list metadata to strings
            clean_metadatas = []

            for metadata in metadatas:
                clean = {}

                for key, value in metadata.items():
                    if value is None:
                        continue  # ChromaDB metadata values cannot be None
                    if isinstance(value, list):
                        clean[key] = ", ".join(map(str, value))
                    else:
                        clean[key] = value

                clean_metadatas.append(clean)

            self.collection.add(
                ids=ids,
                documents=texts,
                metadatas=clean_metadatas,
                embeddings=embeddings,
            )
            logger.info(f"Added {len(texts)} portfolio items.")
        except Exception as e:
            logger.error(f"Error adding items: {e}")
            raise

    def query_similar(
        self,
        query: str,
        n_results: int = 3,
    ) -> Dict[str, Any]:
        try:
            # Generate embedding for the query
            query_embedding = self.embedding_model.encode(query).tolist() # type: ignore

            count = self.collection.count()
            if count == 0:
                raise ValueError("The portfolio collection is empty.")
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=min(n_results, count),
            )
            logger.info("Similarity search completed.")
            return results # type: ignore
        except Exception as e:
            logger.error(f"Query failed: {e}")
            return {
                "documents": [[]],
                "metadatas": [[]],
                "distances": [[]],
                "ids": [[]],
            }

    def get_all_items(self) -> Dict[str, Any]:
        try:
            return self.collection.get() # type: ignore
        except Exception as e:
            logger.error(f"Error getting items: {e}")
            return {
                "ids": [],
                "documents": [],
                "metadatas": [],
            }

    def clear_collection(self) -> None:
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass

        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("Collection cleared successfully.")

    def get_collection_stats(self) -> Dict[str, Any]:
        try:
            items = self.collection.get()
            return {
                "collection_name": self.collection_name,
                "persist_directory": self.persist_directory,
                "total_items": len(items.get("ids", [])),
            }
        except Exception as e:
            logger.error(f"Stats error: {e}")
            return {
                "collection_name": self.collection_name,
                "persist_directory": self.persist_directory,
                "total_items": 0,
                "error": str(e),
            }


if __name__ == "__main__":
    db = ChromaDBManager()
    print(db.get_collection_stats())