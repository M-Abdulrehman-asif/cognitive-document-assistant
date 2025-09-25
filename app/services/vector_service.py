import qdrant_client
from langchain_community.vectorstores import Qdrant
from langchain_community.embeddings import HuggingFaceEmbeddings
from qdrant_client.models import VectorParams, Distance
from core.config import settings
import logging


logger = logging.getLogger(__name__)


class VectorService:
    def __init__(self):
        self.client = self._initialize_qdrant()
        self.embeddings = HuggingFaceEmbeddings(
            model_name=settings.HUGGING_FACE_MODEL
        )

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

    def create_collection(self, force_recreate: bool = False):
        """Create or recreate Qdrant collection"""
        try:
            if force_recreate:
                try:
                    self.client.delete_collection(settings.COLLECTION_NAME)
                except:
                    pass

            self.client.recreate_collection(
                collection_name=settings.COLLECTION_NAME,
                vectors_config=VectorParams(size=384, distance=Distance.COSINE)
            )
            logger.info(f"Collection '{settings.COLLECTION_NAME}' created")
            return True
        except Exception as e:
            logger.error(f"Error creating collection: {e}")
            return False

    def add_documents(self, texts: list, metadatas: list):
        """Add documents to vector store"""
        try:
            vector_store = Qdrant.from_texts(
                texts=texts,
                embedding=self.embeddings,
                metadatas=metadatas,
                collection_name=settings.COLLECTION_NAME,
                url=settings.QDRANT_URL,
                api_key=settings.QDRANT_API_KEY
            )
            logger.info(f"Added {len(texts)} documents to vector store")
            return vector_store
        except Exception as e:
            logger.error(f"Error adding documents: {e}")
            raise

    def get_retriever(self, k: int = 4):
        """Get retriever for similarity search"""
        vector_store = Qdrant(
            client=self.client,
            collection_name=settings.COLLECTION_NAME,
            embeddings=self.embeddings
        )
        return vector_store.as_retriever(search_kwargs={"k": k})


vector_service = VectorService()