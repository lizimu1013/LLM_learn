from pymilvus import MilvusClient, DataType

client = MilvusClient(
    uri="http://localhost:19530"
)

'''1. 创建 Schema'''
schema = MilvusClient.create_schema(
    auto_id=False,
    enable_dynamic_field=True,
)

# 添加主字段
schema.add_field(field_name="my_id", datatype=DataType.INT64, is_primary=True)
# 添加向量字段
schema.add_field(field_name="my_vector", datatype=DataType.FLOAT_VECTOR, dim=5)
# 添加标量字段
schema.add_field(field_name="my_varchar", datatype=DataType.VARCHAR, max_length=512)

'''2. (可选）设置索引参数'''
# 准备索引参数
index_params = client.prepare_index_params()

# 添加索引
index_params.add_index(
    field_name="my_id",
    index_type="AUTOINDEX"
)

index_params.add_index(
    field_name="my_vector", 
    index_type="AUTOINDEX",
    metric_type="COSINE"
)

'''3. 创建 Collections'''
# 创建同时加载索引的集合
client.create_collection(
    collection_name="customized_setup",
    schema=schema,
    index_params=index_params
)

# 检查其加载状态
res = client.get_load_state(
    collection_name="customized_setup"
)
print(res)

'''4. 查看 Collections'''
# 列出 Collections
res1 = client.list_collections()
print(res1)

# 描述 Collection
from pprint import pprint
res2 = client.describe_collection(
    collection_name="customized_setup"
)
pprint(res2)


'''5. 重命名 Collection'''
client.rename_collection(
    old_name="customized_setup",
    new_name="my_collection"
)

print(client.list_collections())

'''6. 加载和释放'''
client.release_collection(collection_name="my_collection")

# 加载 Collection
client.load_collection(
    collection_name="my_collection",
    # 加载特定字段
    load_fields=["my_id", "my_vector"], # 仅加载指定字段
    skip_load_dynamic_field=True # 跳过加载动态字段
)
print("释放前：",client.get_load_state(collection_name="my_collection"))

# 释放 Collection
client.release_collection(
    collection_name="my_collection"
)
print("释放后：",client.get_load_state(collection_name="my_collection"))

'''7. 管理分区'''
# 列出分区
print(client.list_partitions(collection_name="my_collection"))

# 创建分区
client.create_partition(
    collection_name="my_collection",
    partition_name="partition_1"
)
print(client.list_partitions(collection_name="my_collection"))

# 检查特定分区
res = client.has_partition(
    collection_name="my_collection",
    partition_name="partition_1"
)

print(res)

# 加载分区
client.load_partitions(
    collection_name="my_collection",
    partition_names=["partition_1"]
)

res = client.get_load_state(
    collection_name="my_collection",
    partition_name="partition_1"
)

print(res)

# 释放分区
client.release_partitions(
    collection_name="my_collection",
    partition_names=["partition_1"]
)

res = client.get_load_state(
    collection_name="my_collection",
    partition_name="partition_1"
)

print(res)

# 删除分区
client.drop_partition(
    collection_name="my_collection",
    partition_name="partition_1"
)

res = client.list_partitions(
    collection_name="my_collection"
)

print(res)


'''8. 删除 Collection'''
client.drop_collection(
    collection_name="my_collection"
)

