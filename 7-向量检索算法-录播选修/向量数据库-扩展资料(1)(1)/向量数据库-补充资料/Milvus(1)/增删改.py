from pymilvus import MilvusClient, DataType
from pprint import pprint

client = MilvusClient(
    uri="http://localhost:19530"
)

if client.has_collection(collection_name="my_collection"):
    client.drop_collection(collection_name="my_collection")
client.create_collection(
    collection_name="my_collection",
    dimension=768,  
)

client.create_partition(
    collection_name="my_collection",
    partition_name="partition_1"
)


pprint(client.describe_collection(
    collection_name="my_collection"
))

# 准备数据
from pymilvus import model

# 如果连接到 https://huggingface.co/ 失败，请取消注释以下路径
# import os
# os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# 这将下载一个小的嵌入模型“paraphrase-albert-small-v2”（~50MB）。
embedding_fn = model.DefaultEmbeddingFunction()

# 要搜索的文本字符串。
docs = [
    "人工智能作为一门学科于 1956 年创立。",
    "阿兰·图灵是第一个对人工智能进行实质性研究的人。",
    "图灵出生于伦敦梅达维尔，在英格兰南部长大。",
]

vectors = embedding_fn.encode_documents(docs)
# 输出向量有 768 个维度，与我们刚刚创建的集合相匹配。
print("Dim:", embedding_fn.dim, vectors[0].shape)  # Dim: 768 (768,)

# 每个实体都有 ID、向量表示、原始文本和我们使用的主题标签
data = [
    {"id": i, "vector": vectors[i], "text": docs[i], "subject": "history"}
    for i in range(len(vectors))
]

print("数据有", len(data), "实体，每个实体都有字段： ", data[0].keys())
print("向量维度:", len(data[0]["vector"]))

# 插入实体
res = client.insert(
    collection_name="my_collection",
    partition_name="partition_1",
    data=data
)

print(res)

# 删除实体
res = client.delete(
    collection_name="my_collection",
    ids=[2],
    # 从分区中删除实体
    partition_name="partition_1"
)

print(res)
