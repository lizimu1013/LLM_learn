from langchain_community.embeddings.dashscope import DashScopeEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
import os
from dotenv import load_dotenv
load_dotenv()

# 初始化 Pinecone 客户端
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

index_name = "langchain-demo"
if not pc.has_index(index_name):
    pc.create_index(
        name=index_name,
        dimension=1536,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
index = pc.Index(index_name)


# 加载文档
loader = TextLoader(r"D:\vector_database\deepseek百度百科.txt", encoding='utf-8')
documents = loader.load()

# 初始化分块器并分割文档
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
texts = text_splitter.split_documents(documents)
print(len(texts))

# # 初始化嵌入模型
embeddings = DashScopeEmbeddings(
    model="text-embedding-v1",
    dashscope_api_key = os.getenv("DASHSCOPE_API_KEY"),
)

# 创建向量数据库
vector_store = PineconeVectorStore.from_documents(
    documents=texts,
    embedding=embeddings,
    index_name=index_name,
)


query = "DeepSeek对汽车行业有什么影响？"
similar_docs = vector_store.similarity_search_with_score(query, k=2)

for doc, score in similar_docs:
    print(f"Score: {score}")
    print(doc.page_content)
    print("-" * 20)
