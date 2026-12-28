# -*- coding: utf-8 -*-
"""
权重转换工具：将48x96小矩阵的预训练权重加载到1536x4096大矩阵模型中
支持智能维度匹配和权重缩放
"""
import torch
import torch.nn as nn
import numpy as np
from collections import OrderedDict


def smart_load_pretrained_weights(model, pretrained_path, small_H_shape=(48, 96), large_H_shape=(1536, 4096), 
                                   verbose=True, skip_mismatch=True):
    """
    智能加载预训练权重，只加载维度匹配的权重，不匹配的保持模型初始化
    
    策略：不进行权重缩放，只加载维度完全匹配的权重（主要是hidden_dim相关的层）
    维度不匹配的层保持模型初始化，通过后续训练来适应
    
    Args:
        model: 目标模型（大矩阵模型）
        pretrained_path: 预训练权重路径（小矩阵模型）
        small_H_shape: 小矩阵H的形状 (m, n) - 仅用于信息显示
        large_H_shape: 大矩阵H的形状 (m, n) - 仅用于信息显示
        verbose: 是否打印详细信息
        skip_mismatch: 是否跳过维度不匹配的权重（默认True，不进行缩放）
    
    Returns:
        loaded_count: 成功加载的权重数量
        skipped_count: 跳过的权重数量
        resized_count: 需要调整大小的权重数量（如果skip_mismatch=True，始终为0）
    """
    # 加载预训练权重
    pretrained_state = torch.load(pretrained_path, map_location='cpu')
    
    model_state = model.state_dict()
    loaded_count = 0
    skipped_count = 0
    resized_count = 0
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"加载预训练权重：{small_H_shape} → {large_H_shape}")
        print(f"策略：只加载维度匹配的权重，不匹配的保持模型初始化")
        print(f"{'='*60}\n")
    
    # 创建新的状态字典
    new_state_dict = OrderedDict()
    
    for name, param in model_state.items():
        if name not in pretrained_state:
            # 如果预训练权重中没有该层，使用模型初始化的权重
            new_state_dict[name] = param
            if verbose:
                print(f"⚠️  跳过（预训练中不存在）: {name} {param.shape}")
            skipped_count += 1
            continue
        
        pretrained_param = pretrained_state[name]
        
        # 如果维度完全匹配，直接加载
        if param.shape == pretrained_param.shape:
            new_state_dict[name] = pretrained_param
            loaded_count += 1
            if verbose:
                print(f"✅ 直接加载: {name} {param.shape}")
        
        # 如果维度不匹配
        else:
            if skip_mismatch:
                # 不进行缩放，使用模型初始化的权重
                new_state_dict[name] = param
                skipped_count += 1
                if verbose:
                    print(f"⚠️  跳过（维度不匹配）: {name} {pretrained_param.shape} → {param.shape} (保持模型初始化)")
            else:
                # 尝试智能转换（如果用户需要）
                if len(param.shape) == len(pretrained_param.shape):
                    resized_param = resize_weight(pretrained_param, param.shape, name, 
                                                 small_H_shape[1], large_H_shape[1], 
                                                 small_H_shape[0], large_H_shape[0], verbose)
                    if resized_param is not None:
                        new_state_dict[name] = resized_param
                        resized_count += 1
                    else:
                        new_state_dict[name] = param
                        skipped_count += 1
                else:
                    new_state_dict[name] = param
                    skipped_count += 1
                    if verbose:
                        print(f"⚠️  跳过（维度数量不匹配）: {name} {pretrained_param.shape} → {param.shape}")
    
    # 加载转换后的权重
    model.load_state_dict(new_state_dict, strict=False)
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"权重加载完成:")
        print(f"  ✅ 直接加载（维度匹配）: {loaded_count}")
        if not skip_mismatch:
            print(f"  🔄 调整大小: {resized_count}")
        print(f"  ⚠️  跳过（维度不匹配，保持模型初始化）: {skipped_count}")
        print(f"\n  💡 提示：维度不匹配的层将保持模型初始化，通过训练来适应大矩阵")
        print(f"{'='*60}\n")
    
    return loaded_count, skipped_count, resized_count


def resize_weight(pretrained_weight, target_shape, weight_name, 
                  small_n, large_n, small_m, large_m, verbose=True):
    """
    调整权重大小以适应新的矩阵尺寸
    
    Args:
        pretrained_weight: 预训练权重
        target_shape: 目标形状
        weight_name: 权重名称（用于判断权重类型）
        small_n, large_n: 小/大矩阵的变量节点数
        small_m, large_m: 小/大矩阵的校验节点数
        verbose: 是否打印详细信息
    
    Returns:
        调整后的权重，如果无法调整则返回None
    """
    pretrained_shape = pretrained_weight.shape
    
    # 判断权重类型
    is_node_related = False
    is_edge_related = False
    
    # 检查是否与节点数相关
    if any(dim in [small_n, small_m, small_n + small_m] for dim in pretrained_shape):
        is_node_related = True
    # 检查是否与边数相关（通常边数会随矩阵尺寸变化）
    # 这里我们主要关注与n或m相关的维度
    
    # 1. 2D权重（Linear层）：(out_features, in_features)
    if len(pretrained_shape) == 2 and len(target_shape) == 2:
        out_small, in_small = pretrained_shape
        out_large, in_large = target_shape
        
        # 情况1：输入维度与n相关（变量节点数）
        if in_small == small_n and in_large == large_n:
            # 输出维度也可能与n相关
            if out_small == small_n and out_large == large_n:
                # 使用重复插值
                resized = interpolate_2d_weight(pretrained_weight, target_shape, 'nearest')
            elif out_small == small_m and out_large == large_m:
                # 输入是n，输出是m
                resized = interpolate_2d_weight(pretrained_weight, target_shape, 'nearest')
            else:
                # 输出维度不相关，可能是hidden_dim，直接复制并扩展
                resized = expand_weight_2d(pretrained_weight, target_shape, dim=1)
        # 情况2：输入维度与m相关（校验节点数）
        elif in_small == small_m and in_large == large_m:
            if out_small == small_m and out_large == large_m:
                resized = interpolate_2d_weight(pretrained_weight, target_shape, 'nearest')
            else:
                resized = expand_weight_2d(pretrained_weight, target_shape, dim=1)
        # 情况3：输入维度是hidden_dim（通常不需要缩放）
        elif in_small == in_large:
            # 输入维度相同，只扩展输出维度
            if out_small == small_n and out_large == large_n:
                resized = expand_weight_2d(pretrained_weight, target_shape, dim=0)
            elif out_small == small_m and out_large == large_m:
                resized = expand_weight_2d(pretrained_weight, target_shape, dim=0)
            else:
                # 都不匹配，尝试直接插值
                resized = interpolate_2d_weight(pretrained_weight, target_shape, 'bilinear')
        # 情况4：输出维度是hidden_dim，输入维度需要扩展
        elif out_small == out_large:
            if in_small == small_n and in_large == large_n:
                resized = expand_weight_2d(pretrained_weight, target_shape, dim=1)
            elif in_small == small_m and in_large == large_m:
                resized = expand_weight_2d(pretrained_weight, target_shape, dim=1)
            else:
                resized = interpolate_2d_weight(pretrained_weight, target_shape, 'bilinear')
        else:
            # 其他情况，使用插值
            resized = interpolate_2d_weight(pretrained_weight, target_shape, 'bilinear')
        
        if verbose:
            print(f"🔄 调整2D权重: {weight_name} {pretrained_shape} → {target_shape}")
        return resized
    
    # 2. 1D权重（Bias）：(features,)
    elif len(pretrained_shape) == 1 and len(target_shape) == 1:
        if pretrained_shape[0] == small_n and target_shape[0] == large_n:
            # 与变量节点数相关
            resized = expand_weight_1d(pretrained_weight, target_shape[0])
        elif pretrained_shape[0] == small_m and target_shape[0] == large_m:
            # 与校验节点数相关
            resized = expand_weight_1d(pretrained_weight, target_shape[0])
        elif pretrained_shape[0] == target_shape[0]:
            # 维度相同（如hidden_dim），直接复制
            resized = pretrained_weight.clone()
        else:
            # 其他情况，使用插值
            resized = interpolate_1d_weight(pretrained_weight, target_shape[0])
        
        if verbose:
            print(f"🔄 调整1D权重: {weight_name} {pretrained_shape} → {target_shape}")
        return resized
    
    # 3. 其他维度，尝试直接插值
    else:
        if verbose:
            print(f"⚠️  无法自动调整: {weight_name} {pretrained_shape} → {target_shape}")
        return None


def expand_weight_2d(weight, target_shape, dim=0):
    """
    通过重复扩展2D权重
    dim=0: 扩展行（输出维度）
    dim=1: 扩展列（输入维度）
    """
    if dim == 0:
        # 扩展输出维度
        scale = target_shape[0] // weight.shape[0]
        remainder = target_shape[0] % weight.shape[0]
        expanded = torch.repeat_interleave(weight, scale, dim=0)
        if remainder > 0:
            # 如果无法整除，用最后一行填充
            expanded = torch.cat([expanded, expanded[-remainder:]], dim=0)
        # 如果列维度也需要调整
        if expanded.shape[1] != target_shape[1]:
            if expanded.shape[1] < target_shape[1]:
                scale_col = target_shape[1] // expanded.shape[1]
                remainder_col = target_shape[1] % expanded.shape[1]
                expanded = torch.repeat_interleave(expanded, scale_col, dim=1)
                if remainder_col > 0:
                    expanded = torch.cat([expanded, expanded[:, -remainder_col:]], dim=1)
            else:
                expanded = expanded[:, :target_shape[1]]
    else:
        # 扩展输入维度
        scale = target_shape[1] // weight.shape[1]
        remainder = target_shape[1] % weight.shape[1]
        expanded = torch.repeat_interleave(weight, scale, dim=1)
        if remainder > 0:
            expanded = torch.cat([expanded, expanded[:, -remainder:]], dim=1)
        # 如果行维度也需要调整
        if expanded.shape[0] != target_shape[0]:
            if expanded.shape[0] < target_shape[0]:
                scale_row = target_shape[0] // expanded.shape[0]
                remainder_row = target_shape[0] % expanded.shape[0]
                expanded = torch.repeat_interleave(expanded, scale_row, dim=0)
                if remainder_row > 0:
                    expanded = torch.cat([expanded, expanded[-remainder_row:]], dim=0)
            else:
                expanded = expanded[:target_shape[0], :]
    
    return expanded


def expand_weight_1d(weight, target_size):
    """通过重复扩展1D权重"""
    scale = target_size // weight.shape[0]
    remainder = target_size % weight.shape[0]
    expanded = torch.repeat_interleave(weight, scale)
    if remainder > 0:
        expanded = torch.cat([expanded, weight[-remainder:]])
    return expanded


def interpolate_2d_weight(weight, target_shape, mode='bilinear'):
    """
    使用插值调整2D权重大小
    """
    # 将权重转换为4D张量 (1, 1, H, W) 用于插值
    weight_4d = weight.unsqueeze(0).unsqueeze(0)
    
    if mode == 'nearest':
        resized = nn.functional.interpolate(weight_4d, size=target_shape, mode='nearest', align_corners=False)
    else:  # bilinear
        resized = nn.functional.interpolate(weight_4d, size=target_shape, mode='bilinear', align_corners=False)
    
    return resized.squeeze(0).squeeze(0)


def interpolate_1d_weight(weight, target_size):
    """使用插值调整1D权重大小"""
    weight_2d = weight.unsqueeze(0).unsqueeze(0)  # (1, 1, L)
    resized = nn.functional.interpolate(weight_2d, size=(1, target_size), mode='bilinear', align_corners=False)
    return resized.squeeze(0).squeeze(0).squeeze(0)

