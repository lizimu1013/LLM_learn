from langchain_community.embeddings.dashscope import DashScopeEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_milvus import Milvus, BM25BuiltInFunction
import os
from dotenv import load_dotenv
load_dotenv()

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

# 初始化
URI = "http://localhost:19530"
vector_store = Milvus.from_documents(
    documents=texts,
    embedding=embeddings,
    collection_name="langchain_demo",
    connection_args={"uri": URI},
)


query = "DeepSeek对汽车行业有什么影响？"
similar_docs = vector_store.similarity_search_with_score(query, k=2)

print("-----------相似性搜索------------")
for doc, score in similar_docs:
    print(f"Score: {score}")
    print(doc.page_content)
    print("-" * 20)

# 混合搜索
vector_store_new = Milvus.from_documents(
    documents=texts,
    embedding=embeddings,
    builtin_function=BM25BuiltInFunction(), # 全文搜索
    collection_name="langchain_hybrid_demo",
    connection_args={"uri": URI},
)
vector_store_new.similarity_search(
    query, k=2, ranker_type="weighted", ranker_params={"weights": [0.6, 0.4]}
)

print("-----------混合搜索------------")
for doc, score in similar_docs:
    print(f"Score: {score}")
    print(doc.page_content)
    print("-" * 20)