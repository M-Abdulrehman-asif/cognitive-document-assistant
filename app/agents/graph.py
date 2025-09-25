from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage
from agents.state import AgentState
from agents.nodes import AgentNodes
import logging

logger = logging.getLogger(__name__)


class AgenticRAGGraph:
    def __init__(self):
        self.nodes = AgentNodes()
        self.graph = self._build_graph()
        self.checkpointer = MemorySaver()

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph state machine"""
        workflow = StateGraph(AgentState)

        workflow.add_node("retrieve", self.nodes.retrieve_documents)
        workflow.add_node("analyze", self.nodes.analyze_relevance)
        workflow.add_node("generate", self.nodes.generate_answer)
        workflow.add_node("verify", self.nodes.verify_answer)
        workflow.add_node("handle_error", self._handle_error)

        workflow.set_entry_point("retrieve")

        workflow.add_edge("retrieve", "analyze")
        workflow.add_edge("analyze", "generate")
        workflow.add_edge("generate", "verify")

        workflow.add_conditional_edges(
            "verify",
            self._should_retry,
            {
                "retry": "retrieve",
                "accept": END,
                "error": "handle_error"
            }
        )

        workflow.add_conditional_edges(
            "handle_error",
            self._after_error,
            {
                "retry": "retrieve",
                "fail": END
            }
        )

        return workflow.compile()

    def _should_retry(self, state: AgentState) -> str:
        """Decide whether to retry or accept the answer"""
        confidence = state.get("confidence_score", 0)
        retry_count = state.get("retry_count", 0)

        if not state.get("retrieved_documents") and retry_count == 0:
            state["final_answer"] = "No text in your documents matches the query."
            state["confidence_score"] = 0.0
            state["reasoning_chain"].append("No matching text found → stopping.")
            return "accept"

        if state.get("error"):
            return "error"

        if confidence < 0.6 and retry_count < 2:
            state["retry_count"] = retry_count + 1
            state["reasoning_chain"].append(f"Low confidence ({confidence}), retrying (attempt {retry_count + 1})")
            return "retry"

        if confidence >= 0.3:
            return "accept"
        else:
            return "error"

    def _after_error(self, state: AgentState) -> str:
        """Handle error state"""
        retry_count = state.get("retry_count", 0)

        if retry_count < 2:
            state["retry_count"] = retry_count + 1
            state["error"] = None
            state["reasoning_chain"].append(f"Retrying after error (attempt {retry_count + 1})")
            return "retry"
        else:
            state[
                "final_answer"] = "I apologize, but I encountered difficulties processing your question. Please try rephrasing or uploading more relevant documents."
            return "fail"

    def _handle_error(self, state: AgentState) -> AgentState:
        """Error handling node"""
        error_msg = state.get("error", "Unknown error occurred")
        state["reasoning_chain"].append(f"Error handled: {error_msg}")
        return state

    def query(self, question: str, config: dict = None) -> dict:
        """Execute the agentic RAG pipeline"""
        try:
            initial_state: AgentState = {
                "question": question,
                "messages": [HumanMessage(content=question)],
                "retrieved_documents": [],
                "relevant_documents": [],
                "current_step": "started",
                "reasoning_chain": [],
                "verification_results": [],
                "final_answer": None,
                "confidence_score": 0.0,
                "sources": [],
                "error": None,
                "retry_count": 0
            }

            final_state = self.graph.invoke(
                initial_state,
                config=config or {"configurable": {"thread_id": "default"}}
            )

            response = {
                "answer": final_state.get("final_answer", "No answer generated"),
                "confidence": final_state.get("confidence_score", 0.0),
                "sources": final_state.get("sources", []),
                "reasoning_chain": final_state.get("reasoning_chain", []),
                "documents_used": len(final_state.get("relevant_documents", [])),
                "verification_results": final_state.get("verification_results", [])
            }

            logger.info(f"Agentic RAG completed with confidence: {response['confidence']}")
            return response

        except Exception as e:
            logger.error(f"Agentic RAG execution failed: {e}")
            return {
                "answer": "I encountered an error while processing your request.",
                "confidence": 0.0,
                "sources": [],
                "reasoning_chain": [f"Error: {str(e)}"],
                "documents_used": 0,
                "error": str(e)
            }

agentic_rag = AgenticRAGGraph()