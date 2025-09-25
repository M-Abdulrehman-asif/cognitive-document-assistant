from typing import Dict, List, Optional, Annotated
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage


class AgentState(TypedDict):
    question: str
    messages: Annotated[List[BaseMessage], "add_message"]

    retrieved_documents: List[Dict]
    relevant_documents: List[Dict]

    current_step: str
    reasoning_chain: List[str]
    verification_results: List[Dict]

    final_answer: Optional[str]
    confidence_score: float
    sources: List[str]

    error: Optional[str]
    retry_count: int