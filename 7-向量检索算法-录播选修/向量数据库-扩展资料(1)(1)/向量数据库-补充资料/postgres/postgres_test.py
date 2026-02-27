from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings.dashscope import DashScopeEmbeddings
from langchain_community.vectorstores import PGVector
import os
from dotenv import load_dotenv
load_dotenv()


# 加载文档
loader = TextLoader('D:\\vector_database\PostgreSQL\deepseek百度百科.txt', encoding='utf-8')
documents = loader.load()

# 初始化分块器并分割文档
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
texts = text_splitter.split_documents(documents)

# 初始化嵌入模型
embeddings = DashScopeEmbeddings(
    model="text-embedding-v1",
    dashscope_api_key = os.getenv("DASHSCOPE_API_KEY"),
)

# 连接数据库并存储向量
CONNECTION_STRING = "postgresql+psycopg2://postgres:123456@localhost/vector_db"
COLLECTION_NAME = 'deepseek_baidu'

# 自动处理文本的向量化并存入数据库
db = PGVector.from_documents(
    embedding=embeddings,
    documents=texts,
    collection_name=COLLECTION_NAME,
    connection_string=CONNECTION_STRING,
)

# 方法一：使用LangChain进行相似度搜索
query = "DeepSeek对汽车行业有什么影响？"
similar_docs = db.similarity_search_with_score(query, k=2)

for doc, score in similar_docs:
    print(f"Score: {score}")
    print(doc.page_content)
    print("-" * 20)

# 方法二：使用原生SQL进行查询
query_vector = embeddings.embed_query(query)
print(query_vector)