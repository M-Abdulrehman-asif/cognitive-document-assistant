import qdrant_client
from langchain_community.vectorstores import Qdrant
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings
from langchain_cohere import CohereEmbeddings
from qdrant_client.models import VectorParams, Distance
from core.config import settings, EmbeddingProvider
import logging

logger = logging.getLogger(__name__)


class VectorService:
    def __init__(self):
        self.client = self._initialize_qdrant()
        self.embedding_cache = {}
        self.current_embedding_provider = None

    def _initialize_qdrant(self):
        """Initialize Qdrant client"""
        try:
            if settings.QDRANT_API_KEY:
                client = qdrant_client.QdrantClient(
                    url=settings.QDRANT_URL,
                    api_key=settings.QDRANT_API_KEY
                )
            else:
                client = qdrant_client.QdrantClient(url=settings.QDRANT_URL)

            client.get_collections()
            return client
        except Exception as e:
            logger.error(f"Failed to initialize Qdrant: {e}")
            raise

    def get_embeddings(self, provider: EmbeddingProvider = None):
        """Get embedding model based on provider"""
        provider = provider or settings.EMBEDDING_PROVIDER

        if provider in self.embedding_cache:
            return self.embedding_cache[provider]

        try:
            if provider in [
                EmbeddingProvider.HUGGINGFACE_MINILM,
                EmbeddingProvider.HUGGINGFACE_E5,
                EmbeddingProvider.HUGGINGFACE_BGE,
                EmbeddingProvider.HUGGINGFACE_GIST,
                EmbeddingProvider.HUGGINGFACE_STSB,
                EmbeddingProvider.HUGGINGFACE_MPNET,
                EmbeddingProvider.HUGGINGFACE_DISTILBERT,
                EmbeddingProvider.HUGGINGFACE_PARAPHRASE
            ]:
                embeddings = HuggingFaceEmbeddings(
                    model_name=provider.value,
                    model_kwargs={'device': 'cpu'}
                )
            elif provider == EmbeddingProvider.OPENAI_ADA:
                embeddings = OpenAIEmbeddings(
                    model="text-embedding-ada-002",
                    api_key=settings.OPENAI_API_KEY
                )
            elif provider == EmbeddingProvider.OPENAI_3_SMALL:
                embeddings = OpenAIEmbeddings(
                    model="text-embedding-3-small",
                    api_key=settings.OPENAI_API_KEY
                )
            elif provider == EmbeddingProvider.OPENAI_3_LARGE:
                embeddings = OpenAIEmbeddings(
                    model="text-embedding-3-large",
                    api_key=settings.OPENAI_API_KEY
                )
            elif provider == EmbeddingProvider.COHERE_EMBED:
                embeddings = CohereEmbeddings(
                    model="embed-english-v3.0",
                    cohere_api_key=settings.COHERE_API_KEY
                )
            else:
                raise ValueError(f"Unsupported embedding provider: {provider}")

            self.embedding_cache[provider] = embeddings
            self.current_embedding_provider = provider
            return embeddings

        except Exception as e:
            logger.error(f"Error creating embeddings for {provider}: {e}")
            raise

    def create_collection(self, force_recreate: bool = False, embedding_provider: EmbeddingProvider = None):
        """Create or recreate Qdrant collection with appropriate vector size"""
        try:
            embeddings = self.get_embeddings(embedding_provider)

            # Get embedding dimension
            sample_embedding = embeddings.embed_query("sample text")
            vector_size = len(sample_embedding)

            if force_recreate:
                try:
                    self.client.delete_collection(settings.COLLECTION_NAME)
                except:
                    pass

            self.client.recreate_collection(
                collection_name=settings.COLLECTION_NAME,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
            )
            logger.info(f"Collection '{settings.COLLECTION_NAME}' created with vector size {vector_size}")
            return True
        except Exception as e:
            logger.error(f"Error creating collection: {e}")
            return False

    def add_documents(self, texts: list, metadatas: list, embedding_provider: EmbeddingProvider = None):
        """Add documents to vector store with specified embedding provider"""
        try:
            embeddings = self.get_embeddings(embedding_provider)

            vector_store = Qdrant.from_texts(
                texts=texts,
                embedding=embeddings,
                metadatas=metadatas,
                collection_name=settings.COLLECTION_NAME,
                url=settings.QDRANT_URL,
                api_key=settings.QDRANT_API_KEY
            )
            logger.info(f"Added {len(texts)} documents to vector store using {embedding_provider}")
            return vector_store
        except Exception as e:
            logger.error(f"Error adding documents: {e}")
            raise

    def get_retriever(self, k: int = 4, embedding_provider: EmbeddingProvider = None):
        """Get retriever for similarity search with specified embedding provider"""
        embeddings = self.get_embeddings(embedding_provider)

        vector_store = Qdrant(
            client=self.client,
            collection_name=settings.COLLECTION_NAME,
            embeddings=embeddings
        )
        return vector_store.as_retriever(search_kwargs={"k": k})

    def get_available_embedding_providers(self):
        """Get list of available embedding providers based on configuration"""
        available = []

        # HuggingFace models are always available (local)
        available.extend([
            EmbeddingProvider.HUGGINGFACE_MINILM,
            EmbeddingProvider.HUGGINGFACE_E5,
            EmbeddingProvider.HUGGINGFACE_BGE,
            EmbeddingProvider.HUGGINGFACE_GIST,
            EmbeddingProvider.HUGGINGFACE_STSB,
            EmbeddingProvider.HUGGINGFACE_MPNET,
            EmbeddingProvider.HUGGINGFACE_DISTILBERT,
            EmbeddingProvider.HUGGINGFACE_PARAPHRASE
        ])

        if settings.OPENAI_API_KEY:
            available.extend([
                EmbeddingProvider.OPENAI_ADA,
                EmbeddingProvider.OPENAI_3_SMALL,
                EmbeddingProvider.OPENAI_3_LARGE
            ])

        if settings.COHERE_API_KEY:
            available.append(EmbeddingProvider.COHERE_EMBED)

        return available


vector_service = VectorService()