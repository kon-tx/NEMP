from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


# ============================================================
# 默认参数
# ============================================================

# 固定列重。本构造专门针对列重为3。
COLUMN_WEIGHT = 3

# 每个局部校验节点对连接的变量节点数量。
#
# g=2：
#   每簇12个变量节点
#   每簇至少含6个4环、32个6环、48个8环
#
# g=3：
#   每簇18个变量节点
#   每簇至少含18个4环、108个6环、243个8环
#
# 推荐先使用3。
PAIR_MULTIPLICITY = 3

# 参与有害短环簇的变量节点比例。
# 例如0.85表示约85%的变量节点参与4/6/8环耦合结构。
HARMFUL_VARIABLE_RATIO = 0.85

# 行重软上限。
# 不是严格约束，但在选择外部校验节点和随机连接时会优先避免超过它。
ROW_WEIGHT_SOFT_LIMIT = 24

# 随机候选行数量。每次从这些随机行中选择当前行重最低者。
BALANCE_CANDIDATES = 64

# 随机种子
RANDOM_SEED = 2026

# 默认设备
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# 数据结构
# ============================================================

@dataclass
class ClusterInfo:
    """
    单个有害环路簇的信息。
    """

    cluster_id: int

    # 该簇使用的4个局部校验节点
    local_checks: Tuple[int, int, int, int]

    # 该簇中的变量节点索引
    variable_indices: List[int]

    # 校验节点对与对应变量节点
    pair_variables: Dict[Tuple[int, int], List[int]]

    # 每种校验节点对的变量节点数量
    pair_multiplicity: int

    # 设计阶段可保证的最少4、6、8环数量
    designed_n4: int
    designed_n6: int
    designed_n8: int


# ============================================================
# 基础组合公式
# ============================================================

def _comb2(value: int) -> int:
    """
    计算C(value, 2)。
    """
    if value < 2:
        return 0

    return value * (value - 1) // 2


def designed_cycles_per_cluster(
    pair_multiplicity: int,
) -> Tuple[int, int, int]:
    """
    计算单个K4型局部环耦合簇中保证存在的4、6、8环数量。

    局部结构：
        4个校验节点构成完全图K4的6种节点对；
        每种节点对对应g个变量节点；
        每个变量节点连接该校验节点对和1个外部校验节点。

    对应Tanner图中：

        4环：
            同一校验节点对之间选择两个变量节点。

        6环：
            K4中选择一个三角形，并在三条边上各选择一个变量节点。

        8环：
            K4中选择一个四边形，并在四条边上各选择一个变量节点。
    """
    g = int(pair_multiplicity)

    if g <= 0:
        raise ValueError(
            "pair_multiplicity必须为正整数。"
        )

    n4 = 6 * _comb2(g)
    n6 = 4 * (g ** 3)
    n8 = 3 * (g ** 4)

    return n4, n6, n8


# ============================================================
# 行选择函数
# ============================================================

def _choose_balanced_row(
    row_degrees: torch.Tensor,
    forbidden_rows: Sequence[int],
    generator: torch.Generator,
    balance_candidates: int,
    row_weight_soft_limit: int,
) -> int:
    """
    从非禁止行中选择当前行重较低的校验节点。

    策略：
        1. 随机抽取若干候选行；
        2. 排除禁止行；
        3. 优先选择未达到行重软上限且行重最低的行；
        4. 如果候选均超过软上限，则选择行重最低者。
    """
    device = row_degrees.device
    m = int(row_degrees.numel())

    forbidden_set = {
        int(row)
        for row in forbidden_rows
    }

    num_candidates = min(
        max(int(balance_candidates), 8),
        m,
    )

    # 多抽取一些候选，便于排除禁止行。
    sampled = torch.randint(
        low=0,
        high=m,
        size=(num_candidates * 2,),
        generator=generator,
        device=device,
    )

    sampled_list = sampled.detach().cpu().tolist()

    valid_rows: List[int] = []

    for row in sampled_list:
        row = int(row)

        if row in forbidden_set:
            continue

        if row in valid_rows:
            continue

        valid_rows.append(row)

        if len(valid_rows) >= num_candidates:
            break

    # 随机候选不足时，采用全局补充。
    if not valid_rows:
        all_rows = torch.arange(
            m,
            device=device,
            dtype=torch.long,
        )

        allowed_mask = torch.ones(
            m,
            device=device,
            dtype=torch.bool,
        )

        if forbidden_set:
            forbidden_tensor = torch.tensor(
                sorted(forbidden_set),
                dtype=torch.long,
                device=device,
            )

            allowed_mask[forbidden_tensor] = False

        allowed_rows = all_rows[allowed_mask]

        if allowed_rows.numel() == 0:
            raise RuntimeError(
                "不存在可用的外部校验节点。"
            )

        valid_rows = (
            allowed_rows.detach().cpu().tolist()
        )

    valid_tensor = torch.tensor(
        valid_rows,
        dtype=torch.long,
        device=device,
    )

    valid_degrees = row_degrees[valid_tensor]

    below_limit_mask = (
        valid_degrees < row_weight_soft_limit
    )

    if bool(below_limit_mask.any().item()):
        candidate_rows = valid_tensor[
            below_limit_mask
        ]

        candidate_degrees = row_degrees[
            candidate_rows
        ]
    else:
        candidate_rows = valid_tensor
        candidate_degrees = valid_degrees

    minimum_degree = candidate_degrees.min()

    minimum_rows = candidate_rows[
        candidate_degrees == minimum_degree
    ]

    # 行重相同时随机选择，避免固定偏置。
    selected_position = torch.randint(
        low=0,
        high=int(minimum_rows.numel()),
        size=(1,),
        generator=generator,
        device=device,
    )

    selected_row = int(
        minimum_rows[selected_position].item()
    )

    return selected_row


def _choose_balanced_rows(
    row_degrees: torch.Tensor,
    number_of_rows: int,
    forbidden_rows: Sequence[int],
    generator: torch.Generator,
    balance_candidates: int,
    row_weight_soft_limit: int,
) -> List[int]:
    """
    选择多个互不相同的低行重校验节点。
    """
    selected: List[int] = []
    forbidden = list(forbidden_rows)

    for _ in range(number_of_rows):
        row = _choose_balanced_row(
            row_degrees=row_degrees,
            forbidden_rows=forbidden + selected,
            generator=generator,
            balance_candidates=balance_candidates,
            row_weight_soft_limit=row_weight_soft_limit,
        )

        selected.append(row)

    return selected


# ============================================================
# H矩阵写入函数
# ============================================================

def _set_column(
    H: torch.Tensor,
    column_rows: torch.Tensor,
    row_degrees: torch.Tensor,
    column_index: int,
    rows: Sequence[int],
) -> None:
    """
    设置H中某一列的三个非零位置。

    要求：
        1. 行索引数量等于3；
        2. 三个行索引互不相同；
        3. 该列此前尚未设置。
    """
    rows_list = [
        int(row)
        for row in rows
    ]

    if len(rows_list) != COLUMN_WEIGHT:
        raise ValueError(
            f"每列必须包含{COLUMN_WEIGHT}个行索引。"
        )

    if len(set(rows_list)) != COLUMN_WEIGHT:
        raise ValueError(
            "同一列的校验节点索引不能重复。"
        )

    if bool(H[:, column_index].any().item()):
        raise RuntimeError(
            f"第{column_index}列已被设置。"
        )

    row_tensor = torch.tensor(
        rows_list,
        dtype=torch.long,
        device=H.device,
    )

    H[row_tensor, column_index] = 1

    column_rows[column_index] = row_tensor

    row_degrees[row_tensor] += 1


# ============================================================
# 重复列检查
# ============================================================

def _column_signature(
    rows: Sequence[int],
) -> Tuple[int, int, int]:
    """
    将某列的三个校验节点转换为排序后的唯一签名。
    """
    sorted_rows = sorted(
        int(row)
        for row in rows
    )

    return (
        sorted_rows[0],
        sorted_rows[1],
        sorted_rows[2],
    )


# ============================================================
# 构造有害局部环耦合簇
# ============================================================

def _build_harmful_cluster(
    H: torch.Tensor,
    column_rows: torch.Tensor,
    row_degrees: torch.Tensor,
    start_variable: int,
    cluster_id: int,
    local_checks: Sequence[int],
    pair_multiplicity: int,
    generator: torch.Generator,
    existing_signatures: set,
    balance_candidates: int,
    row_weight_soft_limit: int,
) -> ClusterInfo:
    """
    构造一个K4型有害环路簇。

    设局部校验节点为：
        c0, c1, c2, c3

    它们有6种节点对：
        (c0,c1), (c0,c2), (c0,c3),
        (c1,c2), (c1,c3), (c2,c3)

    每种节点对配置g个变量节点，每个变量节点连接：

        两个局部校验节点 + 一个外部校验节点

    因而列重始终为3。

    由于同一节点对存在多个变量节点，产生4环；
    不同节点对沿K4三角形组合，产生6环；
    不同节点对沿K4四边形组合，产生8环。
    """
    if len(local_checks) != 4:
        raise ValueError(
            "每个有害簇必须包含4个局部校验节点。"
        )

    local_checks = tuple(
        int(row)
        for row in local_checks
    )

    if len(set(local_checks)) != 4:
        raise ValueError(
            "有害簇中的4个局部校验节点必须互不相同。"
        )

    local_pairs = list(
        combinations(local_checks, 2)
    )

    variable_indices: List[int] = []

    pair_variables: Dict[
        Tuple[int, int],
        List[int],
    ] = {}

    variable_index = int(start_variable)

    for local_pair in local_pairs:
        check_a, check_b = local_pair

        pair_variables[local_pair] = []

        # 同一局部校验节点对的变量列必须使用不同外部校验节点，
        # 从而避免完整重复列。
        used_external_rows: set[int] = set()

        for _ in range(pair_multiplicity):
            forbidden_rows = (
                list(local_checks)
                + list(used_external_rows)
            )

            # 如果偶然产生重复列，则重新选择外部校验节点。
            maximum_attempts = 100

            for _attempt in range(maximum_attempts):
                external_check = _choose_balanced_row(
                    row_degrees=row_degrees,
                    forbidden_rows=forbidden_rows,
                    generator=generator,
                    balance_candidates=balance_candidates,
                    row_weight_soft_limit=row_weight_soft_limit,
                )

                rows = [
                    check_a,
                    check_b,
                    external_check,
                ]

                signature = _column_signature(rows)

                if signature not in existing_signatures:
                    break

                forbidden_rows.append(
                    external_check
                )
            else:
                raise RuntimeError(
                    "无法为有害簇生成非重复列。"
                )

            _set_column(
                H=H,
                column_rows=column_rows,
                row_degrees=row_degrees,
                column_index=variable_index,
                rows=rows,
            )

            existing_signatures.add(
                signature
            )

            used_external_rows.add(
                external_check
            )

            pair_variables[local_pair].append(
                variable_index
            )

            variable_indices.append(
                variable_index
            )

            variable_index += 1

    n4, n6, n8 = designed_cycles_per_cluster(
        pair_multiplicity
    )

    return ClusterInfo(
        cluster_id=cluster_id,
        local_checks=local_checks,
        variable_indices=variable_indices,
        pair_variables=pair_variables,
        pair_multiplicity=pair_multiplicity,
        designed_n4=n4,
        designed_n6=n6,
        designed_n8=n8,
    )


# ============================================================
# 构造普通变量节点
# ============================================================

def _build_regular_column(
    H: torch.Tensor,
    column_rows: torch.Tensor,
    row_degrees: torch.Tensor,
    column_index: int,
    generator: torch.Generator,
    existing_signatures: set,
    balance_candidates: int,
    row_weight_soft_limit: int,
) -> None:
    """
    为非有害簇变量节点生成固定列重为3的负载均衡随机连接。
    """
    maximum_attempts = 200

    forbidden_rows: List[int] = []

    for _ in range(maximum_attempts):
        rows = _choose_balanced_rows(
            row_degrees=row_degrees,
            number_of_rows=COLUMN_WEIGHT,
            forbidden_rows=forbidden_rows,
            generator=generator,
            balance_candidates=balance_candidates,
            row_weight_soft_limit=row_weight_soft_limit,
        )

        signature = _column_signature(rows)

        if signature not in existing_signatures:
            _set_column(
                H=H,
                column_rows=column_rows,
                row_degrees=row_degrees,
                column_index=column_index,
                rows=rows,
            )

            existing_signatures.add(
                signature
            )

            return

        # 偶然重复时，不固定禁止全部旧行，而是重新抽样。
        forbidden_rows = []

    raise RuntimeError(
        f"无法为第{column_index}列生成非重复连接。"
    )


# ============================================================
# 4环精确统计
# ============================================================

@torch.no_grad()
def build_check_pair_count(
    H: torch.Tensor,
) -> torch.Tensor:
    """
    计算任意两个校验节点的公共变量节点数量。

    pair_count[i,j]表示校验节点i和j共同连接多少个变量节点。
    """
    H_float = H.to(
        dtype=torch.float32
    )

    pair_count = (
        H_float @ H_float.transpose(0, 1)
    )

    pair_count.fill_diagonal_(0.0)

    return pair_count


@torch.no_grad()
def count_4cycles_tensor(
    H: torch.Tensor,
) -> int:
    """
    精确统计Tanner图中的4环数量。
    """
    pair_count = build_check_pair_count(H)

    upper = torch.triu(
        pair_count,
        diagonal=1,
    ).to(dtype=torch.int64)

    n4 = (
        upper
        * (upper - 1)
        // 2
    ).sum(dtype=torch.int64)

    return int(n4.item())


def count_4cycles(
    H: np.ndarray,
) -> int:
    """
    NumPy版本的4环精确统计。
    """
    H_int = H.astype(
        np.int64,
        copy=False,
    )

    pair_count = H_int @ H_int.T

    upper = np.triu(
        pair_count,
        k=1,
    )

    n4 = np.sum(
        upper * (upper - 1) // 2,
        dtype=np.int64,
    )

    return int(n4)


# ============================================================
# 6环精确统计（全图简单环，不是人工设计下界）
# ============================================================

def _count_6cycles_from_column_rows(column_rows: np.ndarray) -> int:
    """精确计算列重为3的Tanner图中长度为6的简单环数量。

    每个6环包含3个互异校验节点(a,b,c)和3个互异变量节点。
    令 q_ab 表示a、b共同连接的变量节点数，t_abc表示同时连接
    a、b、c的变量节点数。对于每个校验节点三角形，简单6环数为：

      q_ab*q_bc*q_ac - t_abc*(q_ab+q_bc+q_ac) + 2*t_abc

    修正项排除了三条边重复使用同一个变量节点的非简单闭合游走。
    每组三个校验节点仅遍历一次，因此每个6环只计数一次。
    """
    if column_rows.ndim != 2 or column_rows.shape[1] != COLUMN_WEIGHT:
        raise ValueError("6环精确统计要求column_rows形状为[N,3]。")

    pair_counts: Dict[Tuple[int, int], int] = {}
    triple_counts: Dict[Tuple[int, int, int], int] = {}
    neighbors: Dict[int, set] = {}

    for row_triplet in column_rows:
        a, b, c = sorted(int(x) for x in row_triplet)
        if a < 0 or a == b or b == c:
            raise ValueError("6环统计发现无效列：三个校验节点必须非负且互异。")
        triple = (a, b, c)
        triple_counts[triple] = triple_counts.get(triple, 0) + 1
        for u, v in ((a, b), (a, c), (b, c)):
            key = (u, v)
            pair_counts[key] = pair_counts.get(key, 0) + 1
            neighbors.setdefault(u, set()).add(v)
            neighbors.setdefault(v, set()).add(u)

    n6 = 0
    for a in sorted(neighbors):
        for b in (node for node in neighbors[a] if node > a):
            for c in (node for node in neighbors[a].intersection(neighbors[b]) if node > b):
                q_ab = pair_counts[(a, b)]
                q_ac = pair_counts[(a, c)]
                q_bc = pair_counts[(b, c)]
                t_abc = triple_counts.get((a, b, c), 0)
                n6 += (
                    q_ab * q_ac * q_bc
                    - t_abc * (q_ab + q_ac + q_bc)
                    + 2 * t_abc
                )
    return int(n6)


@torch.no_grad()
def count_6cycles_tensor(
    H: torch.Tensor,
    column_rows: Optional[torch.Tensor] = None,
) -> int:
    """PyTorch矩阵对应的全图精确6环数；复用生成阶段列索引。"""
    if column_rows is None:
        if H.ndim != 2:
            raise ValueError("H必须是二维校验矩阵。")
        weights = H.sum(dim=0)
        if not bool(torch.all(weights == COLUMN_WEIGHT).item()):
            raise ValueError("当前6环计数实现仅支持列重为3的H。")
        # 未提供生成阶段列索引时，转到NumPy入口构建[N,3]。
        return count_6cycles(H.detach().cpu().numpy())
    return _count_6cycles_from_column_rows(
        column_rows.detach().cpu().numpy()
    )


def count_6cycles(H: np.ndarray) -> int:
    """NumPy接口：精确统计列重为3的H对应Tanner图的全部6环。"""
    H_array = np.asarray(H)
    if H_array.ndim != 2:
        raise ValueError("H必须为二维矩阵。")
    if not np.all(np.sum(H_array != 0, axis=0) == COLUMN_WEIGHT):
        raise ValueError("当前6环计数实现仅支持列重为3的H。")
    row_idx, col_idx = np.nonzero(H_array)
    order = np.argsort(col_idx, kind="stable")
    rows_by_column = row_idx[order].reshape(H_array.shape[1], COLUMN_WEIGHT)
    return _count_6cycles_from_column_rows(rows_by_column)


# ============================================================
# 变量节点4环参与度
# ============================================================

@torch.no_grad()
def variable_4cycle_participation(
    H: torch.Tensor,
    column_rows: torch.Tensor,
) -> torch.Tensor:
    """
    统计每个变量节点参与的4环数量。

    对变量节点v连接的任意校验节点对(i,j)，
    若该校验对共有q个变量节点，
    则v通过该校验对参与q-1个4环。
    """
    pair_count = build_check_pair_count(H)

    n = int(column_rows.shape[0])

    participation = torch.zeros(
        n,
        dtype=torch.int64,
        device=H.device,
    )

    pair_positions = list(
        combinations(
            range(COLUMN_WEIGHT),
            2,
        )
    )

    for position_a, position_b in pair_positions:
        check_a = column_rows[:, position_a]
        check_b = column_rows[:, position_b]

        shared_count = pair_count[
            check_a,
            check_b,
        ].to(dtype=torch.int64)

        participation += torch.clamp(
            shared_count - 1,
            min=0,
        )

    return participation


# ============================================================
# 校验节点对重叠统计
# ============================================================

@torch.no_grad()
def check_pair_overlap_statistics(
    H: torch.Tensor,
) -> Dict[str, float]:
    """
    统计校验节点对的公共变量节点分布。

    q_ij：
        校验节点i和j的公共变量节点数。

    q_ij >= 2时，该校验节点对产生4环。

    q_ij越大，说明多个变量节点在同一局部位置高度重叠。
    """
    pair_count = build_check_pair_count(H)

    upper_mask = torch.triu(
        torch.ones_like(
            pair_count,
            dtype=torch.bool,
        ),
        diagonal=1,
    )

    overlap_values = pair_count[
        upper_mask
    ].to(dtype=torch.int64)

    positive_values = overlap_values[
        overlap_values > 0
    ]

    repeated_values = overlap_values[
        overlap_values >= 2
    ]

    if positive_values.numel() == 0:
        mean_positive = 0.0
        maximum_overlap = 0
    else:
        mean_positive = float(
            positive_values.float().mean().item()
        )

        maximum_overlap = int(
            positive_values.max().item()
        )

    return {
        "num_positive_check_pairs": int(
            positive_values.numel()
        ),
        "num_repeated_check_pairs": int(
            repeated_values.numel()
        ),
        "mean_positive_overlap": mean_positive,
        "maximum_check_pair_overlap": maximum_overlap,
    }


# ============================================================
# Tanner图围长
# ============================================================

def estimate_girth(
    H: np.ndarray,
    maximum_start_nodes: Optional[int] = None,
) -> Optional[int]:
    """
    使用BFS估计或计算Tanner图围长。

    对当前512×2048规模，遍历全部节点通常仍可接受。
    如果maximum_start_nodes不是None，则只从部分节点开始，
    得到的是围长上界估计。

    返回：
        最短环长度；
        如果没有发现环，则返回None。
    """
    if H.ndim != 2:
        raise ValueError(
            "H必须是二维数组。"
        )

    m, n = H.shape
    total_nodes = n + m

    row_indices, col_indices = np.nonzero(H)

    adjacency: List[List[int]] = [
        []
        for _ in range(total_nodes)
    ]

    for check_index, variable_index in zip(
        row_indices.tolist(),
        col_indices.tolist(),
    ):
        check_node = n + int(check_index)
        variable_node = int(variable_index)

        adjacency[variable_node].append(
            check_node
        )

        adjacency[check_node].append(
            variable_node
        )

    if maximum_start_nodes is None:
        start_nodes = range(total_nodes)
    else:
        start_nodes = range(
            min(
                int(maximum_start_nodes),
                total_nodes,
            )
        )

    best_cycle: Optional[int] = None

    for start in start_nodes:
        distance = [-1] * total_nodes
        parent = [-1] * total_nodes

        queue = [start]
        distance[start] = 0

        head = 0

        while head < len(queue):
            current = queue[head]
            head += 1

            if (
                best_cycle is not None
                and 2 * distance[current] + 2
                >= best_cycle
            ):
                continue

            for neighbour in adjacency[current]:
                if distance[neighbour] == -1:
                    distance[neighbour] = (
                        distance[current] + 1
                    )

                    parent[neighbour] = current
                    queue.append(neighbour)

                elif parent[current] != neighbour:
                    cycle_length = (
                        distance[current]
                        + distance[neighbour]
                        + 1
                    )

                    # Tanner图是二部图，环长度必须为偶数。
                    if cycle_length % 2 != 0:
                        continue

                    if (
                        best_cycle is None
                        or cycle_length < best_cycle
                    ):
                        best_cycle = cycle_length

                        if best_cycle == 4:
                            return 4

    return best_cycle


# ============================================================
# 矩阵综合统计
# ============================================================

@torch.no_grad()
def calculate_matrix_metrics(
    H: torch.Tensor,
    column_rows: torch.Tensor,
    clusters: Sequence[ClusterInfo],
) -> Dict[str, float]:
    """
    计算生成矩阵的环路与结构指标。

    指标说明
    --------
    exact_n4:
        整个Tanner图精确4环总数。

    exact_n6:
        整个Tanner图精确6环总数（包含随机连接产生的6环）。

    designed_n6_lower_bound:
        由人工簇结构明确保证存在的6环数量下界。
        不包含随机外部连接产生的额外6环。

    designed_n8_lower_bound:
        由人工簇结构明确保证存在的8环数量下界。
        不包含随机外部连接产生的额外8环。

    harmful_variable_coverage:
        参与人工有害簇的变量节点比例。

    variable_n4_mean:
        每个变量节点参与4环数量的平均值。

    variable_n4_max:
        单个变量节点参与4环数量的最大值。

    variable_n4_coverage:
        至少参与一个4环的变量节点比例。

    variable_n4_variance:
        变量节点4环参与次数的方差。
        方差过大说明4环过度集中。

    cycle_coupling_score:
        基于设计环数量和变量覆盖度构造的压力测试指标。
        只作为同尺寸、同列重矩阵之间的相对比较指标。
    """
    n = int(H.shape[1])

    exact_n4 = count_4cycles_tensor(H)
    exact_n6 = count_6cycles_tensor(H, column_rows)

    designed_n4 = sum(
        cluster.designed_n4
        for cluster in clusters
    )

    designed_n6 = sum(
        cluster.designed_n6
        for cluster in clusters
    )

    designed_n8 = sum(
        cluster.designed_n8
        for cluster in clusters
    )

    harmful_variables = sum(
        len(cluster.variable_indices)
        for cluster in clusters
    )

    harmful_variable_coverage = (
        harmful_variables / n
        if n > 0
        else 0.0
    )

    participation = (
        variable_4cycle_participation(
            H=H,
            column_rows=column_rows,
        )
    )

    participation_float = (
        participation.float()
    )

    variable_n4_mean = float(
        participation_float.mean().item()
    )

    variable_n4_max = int(
        participation.max().item()
    )

    variable_n4_coverage = float(
        (
            participation > 0
        ).float().mean().item()
    )

    variable_n4_variance = float(
        participation_float.var(
            unbiased=False
        ).item()
    )

    overlap_stats = (
        check_pair_overlap_statistics(H)
    )

    # 环耦合压力指标：
    #
    # 4环权重最高；
    # 6环次之；
    # 8环再次之；
    # 再乘以有害变量覆盖度。
    #
    # 该指标不作为通用编码理论标准，
    # 只用于相同尺寸、相同列重的矩阵之间进行结构压力比较。
    weighted_cycle_count = (
        float(exact_n4)
        + 0.5 * float(designed_n6)
        + 0.25 * float(designed_n8)
    )

    cycle_coupling_score = (
        weighted_cycle_count
        * harmful_variable_coverage
        / max(n, 1)
    )

    return {
        "exact_n4": exact_n4,
        "exact_n6": exact_n6,
        "designed_n4_lower_bound": designed_n4,
        "designed_n6_lower_bound": designed_n6,
        "designed_n8_lower_bound": designed_n8,
        "num_clusters": len(clusters),
        "harmful_variables": harmful_variables,
        "harmful_variable_coverage": harmful_variable_coverage,
        "variable_n4_mean": variable_n4_mean,
        "variable_n4_max": variable_n4_max,
        "variable_n4_coverage": variable_n4_coverage,
        "variable_n4_variance": variable_n4_variance,
        "cycle_coupling_score": cycle_coupling_score,
        **overlap_stats,
    }


# ============================================================
# 最终H生成接口
# ============================================================

@torch.no_grad()
def get_H(
    m: int,
    n: int,
    bits_per_col: int = COLUMN_WEIGHT,
    pair_multiplicity: int = PAIR_MULTIPLICITY,
    harmful_variable_ratio: float = HARMFUL_VARIABLE_RATIO,
    row_weight_soft_limit: int = ROW_WEIGHT_SOFT_LIMIT,
    balance_candidates: int = BALANCE_CANDIDATES,
    seed: Optional[int] = RANDOM_SEED,
    device: Optional[str] = None,
    return_metrics: bool = False,
) -> np.ndarray | Tuple[np.ndarray, Dict[str, float]]:
    """
    生成具有高局部4/6/8环耦合的LDPC校验矩阵。

    主要约束
    --------
    1. 矩阵尺寸固定为m×n；
    2. 每列列重严格固定为3；
    3. 不生成完全相同的列；
    4. 人工嵌入大量重叠4、6、8环；
    5. 每个有害变量节点保留一个簇外连接；
    6. 外部连接采用行重负载均衡策略；
    7. 最终返回NumPy数组，兼容原有LDPC代码。

    Parameters
    ----------
    m:
        校验节点数量，即H的行数。

    n:
        变量节点数量，即H的列数。

    bits_per_col:
        固定列重。当前算法仅支持3。

    pair_multiplicity:
        每个局部校验节点对对应的变量节点数量g。
        推荐2或3。

    harmful_variable_ratio:
        参与有害短环簇的变量节点比例。
        推荐0.60～0.90。

    row_weight_soft_limit:
        行重软上限。

    balance_candidates:
        负载均衡选择时抽取的候选行数量。

    seed:
        随机种子。

    device:
        "cuda"或"cpu"。

    return_metrics:
        False时只返回H；
        True时返回(H, metrics)。

    Returns
    -------
    H_numpy:
        NumPy格式的二进制校验矩阵，dtype=np.int64。

    metrics:
        当return_metrics=True时返回结构统计指标。
    """
    # --------------------------------------------------------
    # 参数检查
    # --------------------------------------------------------
    if not isinstance(m, int) or not isinstance(n, int):
        raise TypeError(
            "m和n必须是整数。"
        )

    if m <= 4:
        raise ValueError(
            "m必须大于4。"
        )

    if n <= 0:
        raise ValueError(
            "n必须为正整数。"
        )

    if bits_per_col != COLUMN_WEIGHT:
        raise ValueError(
            "当前高局部环耦合构造仅支持列重为3。"
        )

    if pair_multiplicity < 2:
        raise ValueError(
            "pair_multiplicity至少应为2，"
            "否则无法稳定产生4环。"
        )

    if not 0.0 <= harmful_variable_ratio <= 1.0:
        raise ValueError(
            "harmful_variable_ratio必须在[0,1]范围内。"
        )

    if row_weight_soft_limit <= 0:
        raise ValueError(
            "row_weight_soft_limit必须为正整数。"
        )

    # --------------------------------------------------------
    # 设备与随机数生成器
    # --------------------------------------------------------
    if device is None:
        device = DEVICE

    device_obj = torch.device(device)

    if (
        device_obj.type == "cuda"
        and not torch.cuda.is_available()
    ):
        raise RuntimeError(
            "当前环境无法使用CUDA。"
        )

    base_seed = (
        RANDOM_SEED
        if seed is None
        else int(seed)
    )

    generator = torch.Generator(
        device=device_obj
    )

    generator.manual_seed(
        base_seed
    )

    # --------------------------------------------------------
    # 初始化矩阵
    # --------------------------------------------------------
    H = torch.zeros(
        (m, n),
        dtype=torch.uint8,
        device=device_obj,
    )

    column_rows = torch.full(
        (n, COLUMN_WEIGHT),
        fill_value=-1,
        dtype=torch.long,
        device=device_obj,
    )

    row_degrees = torch.zeros(
        m,
        dtype=torch.int64,
        device=device_obj,
    )

    existing_signatures: set = set()

    # --------------------------------------------------------
    # 计算有害簇数量
    # --------------------------------------------------------
    variables_per_cluster = (
        6 * pair_multiplicity
    )

    requested_harmful_variables = int(
        n * harmful_variable_ratio
    )

    requested_clusters = (
        requested_harmful_variables
        // variables_per_cluster
    )

    # 为避免局部校验节点被多个簇重复使用，
    # 每个簇使用4个不同的局部校验节点。
    maximum_disjoint_clusters = m // 4

    number_of_clusters = min(
        requested_clusters,
        maximum_disjoint_clusters,
        n // variables_per_cluster,
    )

    if (
        harmful_variable_ratio > 0
        and number_of_clusters == 0
    ):
        raise ValueError(
            "当前m、n和pair_multiplicity无法构造一个完整有害簇。"
        )

    harmful_variable_count = (
        number_of_clusters
        * variables_per_cluster
    )

    # --------------------------------------------------------
    # 为所有簇随机分配互不重复的局部校验节点
    # --------------------------------------------------------
    check_permutation = torch.randperm(
        m,
        generator=generator,
        device=device_obj,
    )

    local_check_pool = (
        check_permutation[
            : number_of_clusters * 4
        ]
        .reshape(number_of_clusters, 4)
    )

    clusters: List[ClusterInfo] = []

    next_variable = 0

    # --------------------------------------------------------
    # 构造有害短环簇
    # --------------------------------------------------------
    for cluster_id in range(
        number_of_clusters
    ):
        local_checks = (
            local_check_pool[cluster_id]
            .detach()
            .cpu()
            .tolist()
        )

        cluster = _build_harmful_cluster(
            H=H,
            column_rows=column_rows,
            row_degrees=row_degrees,
            start_variable=next_variable,
            cluster_id=cluster_id,
            local_checks=local_checks,
            pair_multiplicity=pair_multiplicity,
            generator=generator,
            existing_signatures=existing_signatures,
            balance_candidates=balance_candidates,
            row_weight_soft_limit=row_weight_soft_limit,
        )

        clusters.append(cluster)

        next_variable += (
            variables_per_cluster
        )

    # --------------------------------------------------------
    # 构造剩余普通变量节点
    # --------------------------------------------------------
    for variable_index in range(
        next_variable,
        n,
    ):
        _build_regular_column(
            H=H,
            column_rows=column_rows,
            row_degrees=row_degrees,
            column_index=variable_index,
            generator=generator,
            existing_signatures=existing_signatures,
            balance_candidates=balance_candidates,
            row_weight_soft_limit=row_weight_soft_limit,
        )

    # --------------------------------------------------------
    # 完整性检查
    # --------------------------------------------------------
    column_degrees = H.sum(
        dim=0,
        dtype=torch.int64,
    )

    if not bool(
        torch.all(
            column_degrees == COLUMN_WEIGHT
        ).item()
    ):
        invalid_columns = torch.nonzero(
            column_degrees
            != COLUMN_WEIGHT,
            as_tuple=False,
        ).flatten()

        raise RuntimeError(
            "生成结果中存在列重不为3的列："
            f"{invalid_columns[:20].tolist()}"
        )

    if bool(
        torch.any(
            column_rows < 0
        ).item()
    ):
        raise RuntimeError(
            "column_rows中存在尚未设置的元素。"
        )

    # 检查是否有完全相同的列
    if len(existing_signatures) != n:
        raise RuntimeError(
            "生成结果中存在完全相同的列。"
        )

    # --------------------------------------------------------
    # 计算结构指标
    # --------------------------------------------------------
    metrics = calculate_matrix_metrics(
        H=H,
        column_rows=column_rows,
        clusters=clusters,
    )

    row_degrees_final = H.sum(
        dim=1,
        dtype=torch.int64,
    )

    # --------------------------------------------------------
    # 转换为NumPy
    # --------------------------------------------------------
    if device_obj.type == "cuda":
        torch.cuda.synchronize(
            device_obj
        )

    H_numpy = (
        H.detach()
        .to(
            device="cpu",
            dtype=torch.int64,
        )
        .contiguous()
        .numpy()
    )

    # 围长检测
    metrics["girth"] = estimate_girth(
        H_numpy,
        maximum_start_nodes=None,
    )

    # --------------------------------------------------------
    # 输出生成报告
    # --------------------------------------------------------
    print("=" * 72)
    print("高局部环耦合LDPC校验矩阵生成完成")
    print("=" * 72)

    print(
        f"H尺寸：{m} × {n}"
    )

    print(
        f"总连接数："
        f"{int(H.sum(dtype=torch.int64).item())}"
    )

    print(
        f"固定列重："
        f"{int(column_degrees.min().item())}"
        f"~{int(column_degrees.max().item())}"
    )

    print(
        f"行重范围："
        f"{int(row_degrees_final.min().item())}"
        f"~{int(row_degrees_final.max().item())}"
    )

    print(
        f"有害簇数量："
        f"{metrics['num_clusters']}"
    )

    print(
        f"每簇变量节点数："
        f"{variables_per_cluster}"
    )

    print(
        f"有害变量节点数量："
        f"{metrics['harmful_variables']}"
        f"/{n}"
    )

    print(
        f"有害变量覆盖率："
        f"{metrics['harmful_variable_coverage']:.4f}"
    )

    print("-" * 72)

    print(
        f"全图精确4环数："
        f"{metrics['exact_n4']}"
    )

    print(
        f"全图精确6环数："
        f"{metrics['exact_n6']}"
    )


    print(
        f"设计簇保证的4环下界："
        f"{metrics['designed_n4_lower_bound']}"
    )

    print(
        f"设计簇保证的6环下界："
        f"{metrics['designed_n6_lower_bound']}"
    )

    print(
        f"设计簇保证的8环下界："
        f"{metrics['designed_n8_lower_bound']}"
    )

    print(
        f"Tanner图围长："
        f"{metrics['girth']}"
    )

    print("-" * 72)

    print(
        f"4环变量节点覆盖率："
        f"{metrics['variable_n4_coverage']:.4f}"
    )

    print(
        f"变量节点平均4环参与数："
        f"{metrics['variable_n4_mean']:.4f}"
    )

    print(
        f"变量节点最大4环参与数："
        f"{metrics['variable_n4_max']}"
    )

    print(
        f"变量节点4环参与数方差："
        f"{metrics['variable_n4_variance']:.4f}"
    )

    print(
        f"存在公共邻居的校验节点对数："
        f"{metrics['num_positive_check_pairs']}"
    )

    print(
        f"产生4环的重复校验节点对数："
        f"{metrics['num_repeated_check_pairs']}"
    )

    print(
        f"最大校验节点对重叠数："
        f"{metrics['maximum_check_pair_overlap']}"
    )

    print(
        f"环耦合压力指标："
        f"{metrics['cycle_coupling_score']:.6f}"
    )

    print("=" * 72)

    if return_metrics:
        return H_numpy, metrics

    return H_numpy


# ============================================================
# 因子图边索引
# ============================================================

def get_edges(
    H: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    返回H中所有非零元素的行索引和列索引。
    """
    if not isinstance(H, np.ndarray):
        raise TypeError(
            "get_edges要求输入NumPy数组。"
        )

    row_indices, column_indices = np.nonzero(H)

    return (
        row_indices.astype(
            np.int64,
            copy=False,
        ),
        column_indices.astype(
            np.int64,
            copy=False,
        ),
    )


def build_edge_dict(
    H: np.ndarray,
) -> Dict[str, List[torch.Tensor]]:
    """
    根据H构建因子图变量节点到校验节点及反向边索引。

    节点编号：
        变量节点：0～n-1
        校验节点：n～n+m-1
    """
    if not isinstance(H, np.ndarray):
        raise TypeError(
            "build_edge_dict要求输入NumPy数组。"
        )

    if H.ndim != 2:
        raise ValueError(
            "H必须是二维数组。"
        )

    _, n = H.shape

    row_indices, column_indices = np.nonzero(H)

    check_indices = torch.from_numpy(
        row_indices.astype(
            np.int64,
            copy=False,
        )
    )

    variable_indices = torch.from_numpy(
        column_indices.astype(
            np.int64,
            copy=False,
        )
    )

    return {
        "f2v": [
            check_indices + n,
            variable_indices,
        ],
        "v2f": [
            variable_indices,
            check_indices + n,
        ],
    }


# ============================================================
# 独立运行测试
# ============================================================

if __name__ == "__main__":
    H, metrics = get_H(
        m=512,
        n=2048,

        # 推荐初始使用3
        pair_multiplicity=3,

        # 约85%的变量节点参与有害短环簇
        harmful_variable_ratio=0.85,

        # 行重软限制
        row_weight_soft_limit=24,

        # GPU可用时自动使用GPU
        device=DEVICE,

        return_metrics=True,
    )

    print()
    print("NumPy端独立检查：")

    print(
        f"H类型：{type(H)}"
    )

    print(
        f"H数据类型：{H.dtype}"
    )

    print(
        f"H形状：{H.shape}"
    )

    print(
        f"连接总数：{np.sum(H)}"
    )

    print(
        f"列重范围："
        f"{np.sum(H, axis=0).min()}"
        f"~"
        f"{np.sum(H, axis=0).max()}"
    )

    print(
        f"行重范围："
        f"{np.sum(H, axis=1).min()}"
        f"~"
        f"{np.sum(H, axis=1).max()}"
    )

    print(
        f"NumPy精确4环数："
        f"{count_4cycles(H)}"
    )

    print(
        f"NumPy精确6环数："
        f"{count_6cycles(H)}"
    )

    np.save(
        "H_512_2048_harmful_cycles.npy",
        H,
    )

    np.savez(
        "H_512_2048_harmful_cycles_metrics.npz",
        **{
            key: value
            for key, value in metrics.items()
            if value is not None
        },
    )

    print()
    print(
        "矩阵已保存为："
        "H_512_2048_harmful_cycles.npy"
    )

    print(
        "指标已保存为："
        "H_512_2048_harmful_cycles_metrics.npz"
    )