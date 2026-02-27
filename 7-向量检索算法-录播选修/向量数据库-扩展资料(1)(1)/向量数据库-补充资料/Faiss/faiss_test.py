from langchain_community.embeddings.dashscope import DashScopeEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import faiss
from langchain_community.vectorstores import FAISS
from langchain_community.docstore.in_memory import InMemoryDocstore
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

index = faiss.IndexFlatL2(len(embeddings.embed_query("faiss_index")))


vector_store = FAISS(
    embedding_function=embeddings,
    index=index,
    docstore=InMemoryDocstore(),
    index_to_docstore_id={},
)

vector_store.add_documents(documents=texts)

query = "DeepSeek对汽车行业有什么影响？"
similar_docs = vector_store.similarity_search_with_score(query, k=2)

for doc, score in similar_docs:
    print(f"Score: {score}")
    print(doc.page_content)
    print("-" * 20)

# 保存索引
vector_store.save_local(folder_path="faiss_test",index_name="deepseek_baidu")

# 加载索引
new_vector_store = FAISS.load_local(
    folder_path=r"D:\vector_database\faiss_test",
    index_name="deepseek_baidu", 
    embeddings=embeddings,
    allow_dangerous_deserialization=True
)

# 输出faiss数据库中的原文档
print(new_vector_store.docstore._dict)

similar_docs = new_vector_store.similarity_search_with_score(query, k=2)

for doc, score in similar_docs:
    print(f"Score: {score}")
    print(doc.page_content)
    print("-" * 20)

# 合并
db1 = FAISS.from_texts(["foo"], embeddings)
db2 = FAISS.from_texts(["bar"], embeddings)

print(db1.docstore._dict)
print(db2.docstore._dict)
db1.merge_from(db2)
print(db1.docstore._dict)