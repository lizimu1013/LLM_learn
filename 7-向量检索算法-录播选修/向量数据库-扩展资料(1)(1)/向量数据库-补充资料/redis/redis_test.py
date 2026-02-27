from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings.dashscope import DashScopeEmbeddings
from langchain_redis import RedisVectorStore
import redis
import os
from dotenv import load_dotenv
load_dotenv()

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
print(f"正在连接到 Redis: {REDIS_URL}")

try:
    # 创建 Redis 客户端
    redis_client = redis.from_url(REDIS_URL)
    # 发送一个 PING 命令，如果成功会返回 True
    is_connected = redis_client.ping()
    if is_connected:
        print("✅ Redis 连接成功！")
    else:
        print("❌ Redis 连接失败。")
except redis.exceptions.ConnectionError as e:
    print(f"❌ Redis 连接错误: {e}")


# 初始化嵌入模型
embeddings = DashScopeEmbeddings(
    model="text-embedding-v1",
    dashscope_api_key = os.getenv("DASHSCOPE_API_KEY"),
)


# 加载文档
loader = TextLoader(r'D:\vector_database\deepseek百度百科.txt', encoding='utf-8')
documents = loader.load()

# 初始化分块器并分割文档
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
texts = text_splitter.split_documents(documents)
print(len(texts))



vector_store = RedisVectorStore(
    index_name="deepseek_baidu",
    embeddings=embeddings, 
    redis_url=REDIS_URL,
)

ids = vector_store.add_documents(texts)
# print(ids[0:10])

query = "DeepSeek对汽车行业有什么影响？"
similar_docs = vector_store.similarity_search_with_score(query, k=2)

for doc, score in similar_docs:
    print(f"Score: {score}")
    print(doc.page_content)
    print("-" * 20)

print("MMR Search Results:")
mmr_results = vector_store.max_marginal_relevance_search(query, k=2, fetch_k=10)
for doc in mmr_results:
    print(doc.page_content)
    print("-" * 20)