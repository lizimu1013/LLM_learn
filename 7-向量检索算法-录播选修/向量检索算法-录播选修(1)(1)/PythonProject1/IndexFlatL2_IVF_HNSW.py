import faiss
import numpy as np
import time


# --- 1. 精确近邻 (NN) / 暴力搜索 (作为基准) ---
def flat(d, xb, xq, k):
    """使用暴力搜索计算精确的最近邻"""
    print("--- 1. 精确近邻 (NN) 搜索 ---")
    t0 = time.monotonic()  # 测量时间间隔
    # IndexFlatL2 执行的是暴力L2距离搜索
    index = faiss.IndexFlatL2(d)
    
    # 构建时间：对于Flat索引，add操作本身就是构建过程，非常快
    index.add(xb)
    t1 = time.monotonic()

    # 搜索时间：计算查询向量与所有10000个基准向量的距离
    D, I = index.search(xq, k)  # D(距离); I (索引)
    t2 = time.monotonic()
    
    print(f"构建耗时: {(t1 - t0) * 1000:.4f} ms")
    print(f"搜索耗时: {(t2 - t1) * 1000:.4f} ms")
    # print(f"结果 (索引):\n{I}\n")
    # print(f"结果 (距离):\n{D}\n")
    return I   # 返回结果用于后续比较


# --- 2. IVF (倒排文件) ---
def ivf(d, xb, xq, k):
    """使用IVF进行近似搜索"""
    print("--- 2. IVF ---")
    t0 = time.monotonic()

    # 步骤 1: 创建IVF索引，这里定义了10个聚类中心 (桶)
    nlist = 20
    quantizer = faiss.IndexFlatL2(d) # 基索引，用于聚类
    index_ivf = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_L2)

    # 步骤 2: 训练索引 (这是IVF特有的步骤，用于找到聚类中心)
    index_ivf.train(xb)
    # 步骤 3: 添加向量 (向量被分配到最近的桶中)
    index_ivf.add(xb)
    t1 = time.monotonic()

    # 步骤 4: 设置 nprobe，决定搜索时探查多少个桶
    index_ivf.nprobe = 15

    # 步骤 5: 搜索
    D, I = index_ivf.search(xq, k)
    t2 = time.monotonic()

    print(f"训练+构建耗时: {(t1 - t0) * 1000:.4f} ms")
    print(f"搜索耗时 (nprobe={index_ivf.nprobe}): {(t2 - t1) * 1000:.4f} ms")
    # print(f"结果 (索引):\n{I}\n")
    return I


# --- 3. HNSW (分层可导航小世界) ---
def hnsw(d, xb, xq, k):
    """使用HNSW进行近似搜索"""
    print("--- 3. HNSW ---")
    t0 = time.monotonic()

    # 步骤 1: 构建HNSW索引。
    #   32是每个节点连接的邻居数(M)，M越大，图构建越密，精度可能更高，但内存占用和构建时间也随之增加
    index_hnsw = faiss.IndexHNSWFlat(d, 32)
    #  efConstruction构建索引时维护的动态列表大小。控制图的构建质量，越高图质量越好，构建越慢
    index_hnsw.hnsw.efConstruction = 96

    # 步骤 2: 添加数据 (这是HNSW最耗时的部分，因为它在动态构建图)
    index_hnsw.add(xb)
    t1 = time.monotonic()
    
    # efSearch查询时维护的动态列表大小。控制搜索的精度和速度，越高越准，越慢
    index_hnsw.hnsw.efSearch = 256

    # 步骤 3: 搜索
    D_hnsw, I_hnsw = index_hnsw.search(xq, k)
    t2 = time.monotonic()
    
    print(f"构建耗时: {(t1 - t0) * 1000:.4f} ms")
    print(f"搜索耗时 (efSearch={index_hnsw.hnsw.efSearch}): {(t2 - t1) * 1000:.4f} ms")
    # print(f"结果 (索引):\n{I_hnsw}\n")
    return I_hnsw


# --- 主程序 ---
if __name__ == '__main__':

    # 创建模拟数据: 10000个128维向量
    d = 128
    nb = 100000
    np.random.seed(12)
    xb = np.random.random((nb, d)).astype('float32')
    # print(xb)

    # 创建5个随机查询向量
    nq = 5
    xq = np.random.random((nq, d)).astype('float32')
    k = 6 # 查找最近的6个邻居

    # 运行并比较三种方法
    flat_results = flat(d, xb, xq, k)  # 精确近邻 (NN) / 暴力搜索 (作为基准)
    ivf_results = ivf(d, xb, xq, k)  # IVF (倒排文件)
    hnsw_results = hnsw(d, xb, xq, k)  # HNSW (分层可导航小世界)

    # 计算近似算法的召回率 (与精确结果对比)
    def recall(flat_results, ann_results):
        assert flat_results.shape == ann_results.shape
        # 计算每个查询的交集大小
        common_elements = (np.isin(ann_results, flat_results).sum(axis=1))
        return np.mean(common_elements) / k

    print("--- 性能对比 ---")
    print(f"IVF 召回率 (与精确结果相比): {recall(flat_results, ivf_results):.2%}")
    print(f"HNSW 召回率 (与精确结果相比): {recall(flat_results, hnsw_results):.2%}")