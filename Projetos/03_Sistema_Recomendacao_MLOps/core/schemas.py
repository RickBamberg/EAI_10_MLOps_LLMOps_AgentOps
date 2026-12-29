"""Schemas compartilhados entre as versões da API (v1/v2/v3)."""
from pydantic import BaseModel
from typing import List, Optional


class RecommendationRequest(BaseModel):
    cliente_id: int
    top_k: int = 5
    categoria: Optional[str] = None  # filtro opcional


class RecommendationItem(BaseModel):
    produto_id: str
    produto_nome: str
    score: float
    explicacao: Optional[str] = None  # preenchido pela camada LLM (v3)


class RecommendationResponse(BaseModel):
    cliente_id: int
    recomendacoes: List[RecommendationItem]
    modelo_versao: str
