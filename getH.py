import numpy as np
import torch
from itertools import combinations


def count_short_cycles(H):
    """精确统计Tanner图中的简单4环与简单6环（不重复计数）。

    以校验节点三元组 a<b<c 为单位统计6环：
    q_ab*q_ac*q_bc - t_abc*(q_ab+q_ac+q_bc) + 2*t_abc，
    其中 q_ab 为两行公共变量节点数，t_abc 为三行公共变量节点数。
    修正项排除三个位置重复使用同一变量节点的闭合路径。
    """
    H = np.asarray(H)
    if H.ndim != 2:
        raise ValueError("H必须是二维矩阵")

    m, n = H.shape
    # 每种校验节点对共同连接的变量节点数；同时记录三行共用的变量节点数。
    pair_counts = {}
    triple_counts = {}
    neighbors = [set() for _ in range(m)]

    for col in range(n):
        rows = np.flatnonzero(H[:, col]).tolist()
        for a, b in combinations(rows, 2):
            pair_counts[a, b] = pair_counts.get((a, b), 0) + 1
            neighbors[a].add(b)
            neighbors[b].add(a)
        for a, b, c in combinations(rows, 3):
            triple_counts[a, b, c] = triple_counts.get((a, b, c), 0) + 1

    n4 = sum(q * (q - 1) // 2 for q in pair_counts.values())

    n6 = 0
    for a in range(m):
        for b in neighbors[a]:
            if b <= a:
                continue
            for c in neighbors[a].intersection(neighbors[b]):
                if c <= b:
                    continue
                qab = pair_counts[a, b]
                qac = pair_counts[a, c]
                qbc = pair_counts[b, c]
                t = triple_counts.get((a, b, c), 0)
                n6 += qab * qac * qbc - t * (qab + qac + qbc) + 2 * t

    return int(n4), int(n6)


def count_4cycles(H):
    return count_short_cycles(H)[0]


def count_6cycles(H):
    return count_short_cycles(H)[1]


def get_H(m, n, bits_per_col=3, seed=42):
    """
    随机生成满足LDPC条件的校验矩阵 H (m x n)，每列固定1的个数为 bits_per_col。
    通过调整保证每行至少两个1，并尝试消除短4环。

    Parameters:
    -----------
    m: 行数（校验方程数）
    n: 列数（变量节点数）
    bits_per_col: 每列的1的个数
    seed: 随机种子，确保H矩阵可重现
    """
    # 设置固定种子
    np.random.seed(seed)

    row_flag = np.zeros(m, dtype=int)
    h = np.zeros((m, n), dtype=int)
    for i in range(n):
        a = np.random.permutation(m)
        for j in range(bits_per_col):
            h[a[j], i] = 1
            row_flag[a[j]] += 1
    max_row = np.ceil(n * bits_per_col / m).astype(int)
    for i in range(m):
        # 保证每行至少有2个1
        if row_flag[i] == 0:
            for _ in range(2):
                j = np.random.randint(n)
                while h[i, j] == 1:
                    j = np.random.randint(n)
                h[i, j] = 1
                row_flag[i] += 1
        elif row_flag[i] == 1:
            j = np.random.randint(n)
            while h[i, j] == 1:
                j = np.random.randint(n)
            h[i, j] = 1
            row_flag[i] += 1
    # 调整行1的个数不超过 max_row
    for i in range(m):
        a = np.random.permutation(n)
        j = 0
        while row_flag[i] > max_row and j < n:
            if h[i, a[j]] == 1:
                newr = np.random.randint(m)
                k = 0
                while (row_flag[newr] >= max_row or h[newr, a[j]] == 1) and k < m:
                    newr = np.random.randint(m)
                    k += 1
                if h[newr, a[j]] == 0:
                    h[newr, a[j]] = 1
                    row_flag[newr] += 1
                    h[i, a[j]] = 0
                    row_flag[i] -= 1
            j += 1
    # 尝试消除短环
    for _ in range(100):
        success = True
        for r in range(m):
            ones = np.where(h[r] == 1)[0]
            for i in range(m):
                if i == r: continue
                common = np.intersect1d(ones, np.where(h[i] == 1)[0])
                if len(common) >= 2:
                    success = False
                    b = common[0]
                    # 在 i 行将列 b 的1移动到新行，打破4环
                    h[i, b] = 0
                    newr = np.random.randint(m)
                    it = 0
                    while (h[newr, b] == 1) and it < 5:
                        newr = np.random.randint(m)
                        it += 1
                    if h[newr, b] == 0:
                        h[newr, b] = 1
        if success:
            break
    H = (h == 1).astype(int)
    n4, n6 = count_short_cycles(H)
    print(f"生成的H矩阵尺寸：{m} × {n}")
    print(f"全图精确4环数量：{n4}")
    print(f"全图精确6环数量：{n6}")
    return H


def get_edges(H):
    row, col = np.where(H == 1)
    return torch.tensor(row, dtype=torch.long), torch.tensor(col, dtype=torch.long)


def build_edge_dict(H):
    m, n = H.shape
    row_idx, col_idx = np.nonzero(H)
    edges_f2v_r = torch.tensor(row_idx + n, dtype=torch.long)
    edges_f2v_c = torch.tensor(col_idx, dtype=torch.long)
    edges_v2f_r = torch.tensor(col_idx, dtype=torch.long)
    edges_v2f_c = torch.tensor(row_idx + n, dtype=torch.long)
    return {
        "f2v": [edges_f2v_r, edges_f2v_c],
        "v2f": [edges_v2f_r, edges_v2f_c]
    }