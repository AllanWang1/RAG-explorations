import pydantic 

class ChunkAndSrc(pydantic.BaseModel):
    chunks: list[str]
    source_id: str = None
    
class UpsertResult(pydantic.BaseModel):
    upserted: int
    
class SearchResult(pydantic.BaseModel):
    contexts: list[str]
    sources: list[str]
    
class QueryResult(pydantic.BaseModel):
    answer: str
    sources: list[str]
    num_contexts: int