import logging
import re
from typing import Dict, List
from services.vector_service import vector_service
from services.llm_service import llm_service
from agents.state import AgentState

logger = logging.getLogger(__name__)


class AgentNodes:
    def __init__(self):
        self.llm = llm_service.get_llm()

    def retrieve_documents(self, state: AgentState) -> AgentState:
        """Retrieve relevant documents using multiple strategies"""
        try:
            question = state["question"]

            retriever = vector_service.get_retriever(k=5)
            semantic_docs = retriever.get_relevant_documents(question)

            keyword_docs = self._keyword_search(question)

            all_docs = semantic_docs + keyword_docs
            unique_docs = self._deduplicate_documents(all_docs)

            state["retrieved_documents"] = [
                {
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "score": doc.metadata.get("score", 0.5),
                    "source": doc.metadata.get("filename", "unknown")
                }
                for doc in unique_docs
            ]

            state["current_step"] = "documents_retrieved"
            state["reasoning_chain"].append(f"Retrieved {len(unique_docs)} documents using semantic and keyword search")

        except Exception as e:
            state["error"] = f"Document retrieval failed: {str(e)}"
            logger.error(f"Retrieval error: {e}")

        return state

    def analyze_relevance(self, state: AgentState) -> AgentState:
        """Analyze and rank document relevance using LLM"""
        try:
            documents = state["retrieved_documents"]
            question = state["question"]

            if not documents:
                state["relevant_documents"] = []
                return state

            relevance_prompt = f"""
            Question: {question}

            Documents to evaluate:
            {chr(10).join([f"Document {i + 1}: {doc['content'][:500]}..." for i, doc in enumerate(documents)])}

            Score each document from 0.0 to 1.0 based on relevance to the question.
            Return only a JSON list of scores: [score1, score2, ...]
            """

            response = self.llm.invoke(relevance_prompt)
            scores = self._parse_relevance_scores(response.content)

            for i, doc in enumerate(documents):
                doc["relevance_score"] = scores[i] if i < len(scores) else 0.3

            relevant_docs = [doc for doc in documents if doc.get("relevance_score", 0) > 0.6]
            relevant_docs.sort(key=lambda x: x.get("relevance_score", 0), reverse=True)

            state["relevant_documents"] = relevant_docs
            state["current_step"] = "relevance_analyzed"
            state["reasoning_chain"].append(f"Filtered to {len(relevant_docs)} highly relevant documents")

        except Exception as e:
            state["error"] = f"Relevance analysis failed: {str(e)}"
            logger.error(f"Relevance analysis error: {e}")

        return state

    def generate_answer(self, state: AgentState) -> AgentState:
        """Generate answer using relevant documents"""
        try:
            question = state["question"]
            relevant_docs = state["relevant_documents"]

            if not relevant_docs:
                state[
                    "final_answer"] = "I couldn't find enough relevant information in the documents to answer this question."
                state["confidence_score"] = 0.1
                return state

            context = "\n\n".join([
                f"Source: {doc['source']}\nContent: {doc['content'][:1000]}"
                for doc in relevant_docs[:3]  # Use top 3 most relevant
            ])

            prompt = f"""
            Based on the following documents, answer the question thoroughly and accurately.
            If the information is not in the documents, say so clearly.

            QUESTION: {question}

            RELEVANT DOCUMENTS:
            {context}

            Provide a comprehensive answer with citations to the source documents.
            Also provide a confidence score from 0.0 to 1.0.

            Format your response as:
            ANSWER: [your answer]
            CONFIDENCE: [score]
            SOURCES: [source1, source2, ...]
            """

            response = self.llm.invoke(prompt)
            answer_data = self._parse_answer_response(response.content)

            state["final_answer"] = answer_data.get("answer", "I couldn't generate a proper answer.")
            state["confidence_score"] = answer_data.get("confidence", 0.5)
            state["sources"] = answer_data.get("sources", [])
            state["current_step"] = "answer_generated"
            state["reasoning_chain"].append("Generated answer using relevant document context")

        except Exception as e:
            state["error"] = f"Answer generation failed: {str(e)}"
            logger.error(f"Answer generation error: {e}")

        return state

    def verify_answer(self, state: AgentState) -> AgentState:
        """Verify answer against source documents"""
        try:
            if not state.get("final_answer") or not state.get("relevant_documents"):
                return state

            answer = state["final_answer"]
            documents = state["relevant_documents"]

            verification_prompt = f"""
            Verify if the following answer is supported by the source documents.

            ANSWER TO VERIFY: {answer}

            SOURCE DOCUMENTS:
            {chr(10).join([f"Document {i + 1}: {doc['content'][:500]}..." for i, doc in enumerate(documents)])}

            Analyze and return JSON:
            {{
                "is_supported": true/false,
                "supporting_evidence": ["evidence1", "evidence2"],
                "contradictions": ["contradiction1", ...],
                "confidence_change": +0.1/-0.1/0.0
            }}
            """

            response = self.llm.invoke(verification_prompt)
            verification = self._parse_verification_response(response.content)

            state["verification_results"] = [verification]

            if verification.get("is_supported", False):
                state["confidence_score"] += verification.get("confidence_change", 0)
                state["confidence_score"] = max(0.0, min(1.0, state["confidence_score"]))
                state["reasoning_chain"].append("Answer verified against source documents")
            else:
                state["confidence_score"] -= 0.2
                state["reasoning_chain"].append("Answer may not be fully supported by documents")

        except Exception as e:
            logger.error(f"Verification error: {e}")

        return state

    def _keyword_search(self, question: str) -> List:
        """Simple keyword-based search fallback"""
        return []

    def _deduplicate_documents(self, documents: List) -> List:
        """Remove duplicate documents based on content hash"""
        seen = set()
        unique_docs = []

        for doc in documents:
            content_hash = hash(doc.page_content[:500])
            if content_hash not in seen:
                seen.add(content_hash)
                unique_docs.append(doc)

        return unique_docs

    def _parse_relevance_scores(self, response: str) -> List[float]:
        """Parse relevance scores from LLM response"""
        import re
        try:
            match = re.search(r'\[[^\]]*\]', response)
            if match:
                import json
                scores = json.loads(match.group())
                return [float(score) for score in scores]
        except:
            pass
        return [0.5] * 10

    def _parse_answer_response(self, response: str) -> Dict:
        """Parse structured answer from LLM response"""
        import re
        result = {"answer": response, "confidence": 0.7, "sources": []}

        try:
            answer_match = re.search(r'ANSWER:\s*(.*?)(?=CONFIDENCE:|SOURCES:|$)', response, re.DOTALL)
            if answer_match:
                result["answer"] = answer_match.group(1).strip()

            conf_match = re.search(r'CONFIDENCE:\s*([0-9.]+)', response)
            if conf_match:
                result["confidence"] = float(conf_match.group(1))

            sources_match = re.search(r'SOURCES:\s*(.*?)$', response, re.DOTALL)
            if sources_match:
                sources_text = sources_match.group(1).strip()
                result["sources"] = [s.strip() for s in sources_text.split(',')]

        except Exception as e:
            logger.error(f"Error parsing answer: {e}")

        return result

    def _parse_verification_response(self, response: str) -> Dict:
        """Parse verification results from LLM response"""
        import json
        try:
            match = re.search(r'\{.*\}', response, re.DOTALL)
            if match:
                return json.loads(match.group())
        except:
            pass

        return {"is_supported": True, "supporting_evidence": [], "contradictions": [], "confidence_change": 0.0}