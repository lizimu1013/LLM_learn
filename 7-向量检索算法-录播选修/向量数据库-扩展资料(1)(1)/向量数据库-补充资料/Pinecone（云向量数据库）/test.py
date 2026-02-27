from pinecone import Pinecone
import os
from dotenv import load_dotenv
load_dotenv()

# 初始化 Pinecone 客户端
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
print("Pinecone 初始化成功！")

# 创建和管理 Index
index_name = "my-first-index"
# 在创建前，最好先检查一下这个index是否已经存在了
if not pc.has_index(index_name):
    pc.create_index_for_model(
        name=index_name,
        cloud="aws",
        region="us-east-1",
        embed={
            "model":"llama-text-embed-v2",
            "field_map":{"text": "chunk_text"}
        }
    )
    print("创建完成！")
else:
    print(f"Index '{index_name}' 已存在。")

# 连接到我们创建的Index
index = pc.Index(index_name)

# 让我们看看这个Index的当前状态
print("\nIndex 状态信息:")
print(index.describe_index_stats())

# 插入文本
records = [
    { "_id": "rec1", "chunk_text": "埃菲尔铁塔于1889年完工，位于法国巴黎。", "category": "history" },
    { "_id": "rec2", "chunk_text": "光合作用使植物能够将阳光转化为能量。", "category": "science" },
    { "_id": "rec3", "chunk_text": "阿尔伯特·爱因斯坦提出了相对论。", "category": "science" },
    { "_id": "rec4", "chunk_text": "线粒体通常被称为细胞的动力源。", "category": "biology" },
    { "_id": "rec5", "chunk_text": "莎士比亚创作了许多著名戏剧，包括《哈姆雷特》和《麦克白》。", "category": "literature" },
    { "_id": "rec6", "chunk_text": "水在标准大气压下于100°C沸腾。", "category": "physics" },
    { "_id": "rec7", "chunk_text": "中国长城是为抵御入侵而建造的。", "category": "history" },
    { "_id": "rec8", "chunk_text": "蜂蜜因其低水分含量和酸性而永不腐败。", "category": "food science" },
    { "_id": "rec9", "chunk_text": "真空中的光速约为每秒299,792公里。", "category": "physics" },
    { "_id": "rec10", "chunk_text": "牛顿定律描述了物体的运动。", "category": "physics" },
    { "_id": "rec11", "chunk_text": "人类大脑拥有约860亿个神经元。", "category": "biology" },
    { "_id": "rec12", "chunk_text": "亚马逊雨林是地球上生物多样性最丰富的地区之一。", "category": "geography" },
    { "_id": "rec13", "chunk_text": "黑洞的引力场极强，连光也无法逃脱。", "category": "astronomy" },
    { "_id": "rec14", "chunk_text": "元素周期表根据原子序数组织元素。", "category": "chemistry" },
    { "_id": "rec15", "chunk_text": "列奥纳多·达·芬奇创作了《蒙娜丽莎》。", "category": "art" },
    { "_id": "rec16", "chunk_text": "互联网彻底改变了通信和信息共享方式。", "category": "technology" },
    { "_id": "rec17", "chunk_text": "吉萨金字塔是古代世界七大奇迹之一。", "category": "history" },
    { "_id": "rec18", "chunk_text": "狗的嗅觉极其灵敏，远强于人类。", "category": "biology" },
    { "_id": "rec19", "chunk_text": "太平洋是地球上最大最深的海洋。", "category": "geography" },
    { "_id": "rec20", "chunk_text": "国际象棋是一种起源于印度的策略游戏。", "category": "games" },
    { "_id": "rec21", "chunk_text": "自由女神像是法国赠予美国的礼物。", "category": "history" },
    { "_id": "rec22", "chunk_text": "咖啡含有天然兴奋剂咖啡因。", "category": "food science" },
    { "_id": "rec23", "chunk_text": "托马斯·爱迪生发明了实用电灯泡。", "category": "inventions" },
    { "_id": "rec24", "chunk_text": "月球通过引力作用影响海洋潮汐。", "category": "astronomy" },
    { "_id": "rec25", "chunk_text": "DNA携带所有生物体的遗传信息。", "category": "biology" },
    { "_id": "rec26", "chunk_text": "罗马曾是一个庞大帝国的中心。", "category": "history" },
    { "_id": "rec27", "chunk_text": "莱特兄弟于1903年开创了人类飞行。", "category": "inventions" },
    { "_id": "rec28", "chunk_text": "香蕉是钾元素的良好来源。", "category": "nutrition" },
    { "_id": "rec29", "chunk_text": "股票市场根据供需关系波动。", "category": "economics" },
    { "_id": "rec30", "chunk_text": "指南针指向磁北极。", "category": "navigation" },
    { "_id": "rec31", "chunk_text": "根据大爆炸理论，宇宙正在膨胀。", "category": "astronomy" },
    { "_id": "rec32", "chunk_text": "大象记忆力极佳且具有强大的社会纽带。", "category": "biology" },
    { "_id": "rec33", "chunk_text": "小提琴是管弦乐队中常用的弦乐器。", "category": "music" },
    { "_id": "rec34", "chunk_text": "心脏负责将血液泵送至全身。", "category": "biology" },
    { "_id": "rec35", "chunk_text": "冰淇淋遇热会融化。", "category": "food science" },
    { "_id": "rec36", "chunk_text": "太阳能电池板将阳光转化为电能。", "category": "technology" },
    { "_id": "rec37", "chunk_text": "法国大革命始于1789年。", "category": "history" },
    { "_id": "rec38", "chunk_text": "泰姬陵是沙贾汗皇帝建造的陵墓。", "category": "history" },
    { "_id": "rec39", "chunk_text": "彩虹由光线穿过水滴折射形成。", "category": "physics" },
    { "_id": "rec40", "chunk_text": "珠穆朗玛峰是世界最高峰。", "category": "geography" },
    { "_id": "rec41", "chunk_text": "章鱼是高度智慧的海洋生物。", "category": "biology" },
    { "_id": "rec42", "chunk_text": "声音在空气中的速度约为每秒343米。", "category": "physics" },
    { "_id": "rec43", "chunk_text": "引力使行星围绕太阳运行。", "category": "astronomy" },
    { "_id": "rec44", "chunk_text": "地中海饮食被视为全球最健康的饮食方式之一。", "category": "nutrition" },
    { "_id": "rec45", "chunk_text": "俳句是一种遵循5-7-5音节结构的日本传统诗歌。", "category": "literature" },
    { "_id": "rec46", "chunk_text": "人体约60%由水构成。", "category": "biology" },
    { "_id": "rec47", "chunk_text": "工业革命彻底改变了制造业和交通运输业。", "category": "history" },
    { "_id": "rec48", "chunk_text": "文森特·梵高创作了《星夜》。", "category": "art" },
    { "_id": "rec49", "chunk_text": "飞机依靠升力和空气动力学原理飞行。", "category": "physics" },
    { "_id": "rec50", "chunk_text": "可再生能源包括风能、太阳能和水电。", "category": "energy" }
]

# 将数据集 Upsert 到索引中的新命名空间中。
index.upsert_records("example-namespace", records)

# 等待插入的向量被索引
import time
time.sleep(10)

# 再次查看状态，确认数据已写入
print("\nUpsert 后的 Index 状态信息:")
print(index.describe_index_stats())


query = "著名的历史建筑和纪念碑s"

# 执行基础查询
results = index.search(
    namespace="example-namespace",
    query={
        "top_k": 10,
        "inputs": {
            'text': query
        }
    }
)

print("基础查询结果:")
for hit in results['result']['hits']:
        print(f"id: {hit['_id']:<5} | score: {round(hit['_score'], 2):<5} | category: {hit['fields']['category']:<10} | text: {hit['fields']['chunk_text']:<50}")

results = index.search(
    namespace="example-namespace",
    query={
        "top_k": 10,
        "inputs": {
            'text': query
        }
    },
    # 对结果进行重新排序
    rerank={
        "model": "bge-reranker-v2-m3",
        "top_n": 10,
        "rank_fields": ["chunk_text"]
    } 
)

print("对结果进行重新排序后查询结果:")
for hit in results['result']['hits']:
        print(f"id: {hit['_id']:<5} | score: {round(hit['_score'], 2):<5} | category: {hit['fields']['category']:<10} | text: {hit['fields']['chunk_text']:<50}")

# 使用元数据筛选器进行搜索
filtered_results = index.search(
    namespace="example-namespace", 
    query={
        "inputs": {
            'text': query
        },
        "top_k": 3,
        "filter": {"category": "history"}, # 关键：只在 category 为 history 的记录中搜索
    },
    fields=["category", "chunk_text"]
)
print("元数据过滤查询结果：")
print(filtered_results)

print("\n获取记录 'rec1' 和 'rec2':")
fetched_vectors = index.fetch(ids=["rec1", "rec2"], namespace="example-namespace")
print(fetched_vectors)

print("\n删除记录 'rec2':")
index.delete(ids=["rec2"], namespace='example-namespace')
print("删除成功。")

# 再次查看状态，确认向量数量减少
print("\n删除后的 Index 状态信息:")
print(index.describe_index_stats())

print(index.fetch(ids=["rec2"], namespace="example-namespace"))

# print(f"\n清理资源，删除 Index '{index_name}'...")
# pc.delete_index(index_name)
# print("Index 删除成功。")