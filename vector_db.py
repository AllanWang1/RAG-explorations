from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

class QdrantStorage: 
    # This is just for local dev
    def __init__(self, url="http://localhost:6333", collection="docs", dim=3072): 
        self.client = QdrantClient(url=url, timeout=30)
        self.collection = collection
        if not self.client.collection_exists(self.collection): 
            self.client.create_collection(
                collection_name=self.collection, 
                # This is what's used to compare the distance between vectors, use cosine for the embeddings
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )
            
    def upsert(self, ids, vectors, payloads): 
        # Payloads is human readable data, these will be inserted into the vector database
        points = [PointStruct(id=ids[i], vector=vectors[i], payload=payloads[i]) for i in range(len(ids))]
        self.client.upsert(self.collection, points=points)
    
    def search(self, query_vector, top_k: int = 5): 
        results = self.client.query_points(
            collection_name=self.collection,
            query=query_vector, 
            with_payload=True,
            # Only look for top k results in the vector database
            limit=top_k
        ).points
        contexts = []
        sources = set()
        for r in results: 
            payload = getattr(r, "payload", None) or {}
            text = payload.get("text", "")
            source = payload.get("source", "")
            if text: 
                contexts.append(text)
                sources.add(source)       
        return {"contexts": contexts, "sources": list(sources)}