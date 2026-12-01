"""Compatibilidad hacia atrás: re-exporta src.agents.flow."""
from src.agents.flow import ESTADOS_FINALES, State, evaluar_discrepancia, graph

__all__ = ["ESTADOS_FINALES", "State", "evaluar_discrepancia", "graph"]
