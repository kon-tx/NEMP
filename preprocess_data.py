#!/usr/bin/env python3
"""
数据预处理脚本
生成H矩阵和滑窗概率数据，避免每次运行时重复计算
"""

import os
import numpy as np
import torch
import argparse
# from getH import get_H
from getHcu import get_H
from decoder import compute_initial_probs_with_context
from encoder import bsc_channel
from PIL import Image
import time

def save_preprocessed_data(dataset_dir="dataset", preprocessed_dir="dataset/preprocessed"):
    """
    预处理并保存H矩阵和滑窗数据

    Parameters:
    -----------
    dataset_dir: 数据集根目录
    preprocessed_dir: 预处理数据保存目录
    """

    print("开始数据预处理...")
    os.makedirs(preprocessed_dir, exist_ok=True)

    # 1. 生成并保存H矩阵
    print("生成H矩阵...")
    start_time = time.time()
    n = 4096
    m = 1536
    H = get_H(m, n)
    h_save_time = time.time() - start_time
    print(".2f")
    np.save(os.path.join(preprocessed_dir, "H2_matrix.npy"), H)

    # 2. 为训练和验证数据生成完整的数据包
    partitions = ["train", "val"]  # 只处理训练和验证，不处理测试

    # 导入LDPC类（注意：这里需要避免循环导入）
    import sys
    sys.path.append(os.path.dirname(__file__))
    from ldpc_dataset import LDPC

    for partition in partitions:
        print(f"\n处理 {partition} 数据...")

        # 获取flip_prob列表（从settings.py复制）
        flip_prob_list = [0.04, 0.08, 0.12, 0.16, 0.2, 0.24, 0.28]

        # 设置种子确保数据一致性
        np.random.seed(42)

        start_time = time.time()
        # 创建LDPC数据集对象（不使用预处理模式）
        ldpc_dataset = LDPC(
            partition=partition,
            n_samples=1,  # 每个flip_prob生成一个样本批次
            flip_prob=flip_prob_list,
            H=H,  # 使用预生成的H矩阵
            soft_labels=False,
            dataset_dir=dataset_dir,
            use_preprocessed=False  # 不使用预处理，生成完整数据
        )

        processing_time = time.time() - start_time
        print(f"  {partition} 数据处理完成，耗时: {processing_time:.2f}秒")
        print(f"  {partition} 数据包大小: {len(ldpc_dataset.data)}")

        # 保存完整的数据包
        save_path = os.path.join(preprocessed_dir, f"{partition}_data_package.pkl")
        import pickle
        with open(save_path, 'wb') as f:
            pickle.dump(ldpc_dataset.data, f)
        print(f"  {partition} 数据包已保存到: {save_path}")

    print("\n预处理完成!")
    print(f"H矩阵保存位置: {os.path.join(preprocessed_dir, 'H_matrix.npy')}")
    print(f"训练数据包保存位置: {os.path.join(preprocessed_dir, 'train_data_package.pkl')}")
    print(f"验证数据包保存位置: {os.path.join(preprocessed_dir, 'val_data_package.pkl')}")

def load_preprocessed_H(preprocessed_dir="dataset/preprocessed"):
    """加载预处理的H矩阵"""
    h_path = os.path.join(preprocessed_dir, "H_matrix.npy")
    if os.path.exists(h_path):
        H = np.load(h_path)
        print(f"从 {h_path} 加载H矩阵")
        return H
    else:
        raise FileNotFoundError(f"预处理文件不存在: {h_path}")

def load_preprocessed_data_package(partition, preprocessed_dir="dataset/preprocessed"):
    """加载预处理的数据包"""
    package_path = os.path.join(preprocessed_dir, f"{partition}_data_package.pkl")
    if os.path.exists(package_path):
        import pickle
        with open(package_path, 'rb') as f:
            data = pickle.load(f)
        print(f"从 {package_path} 加载{partition}数据包")
        return data
    else:
        raise FileNotFoundError(f"预处理文件不存在: {package_path}")

def check_image_exists(image_path):
    """
    检查图片文件是否存在
    参数：
        image_path: 图片路径
    返回：
        bool: 文件是否存在
    """
    if not os.path.exists(image_path):
        print(f"警告: 图片文件不存在: {image_path}")
        return False
    return True

def extract_bit_plane_from_image(image_path, k):
    """
    从图片中提取第k个比特平面（Python实现，k从0开始，0为最低位，7为最高位）
    参数：
        image_path: 图片路径
        k: 比特平面索引（0~7，0为最低位）
    返回：
        bit_plane: shape=(height, width)，0/1数组
        bit_plane_flat: shape=(height*width, )，0/1一维数组
    """
    # 检查文件是否存在
    if not check_image_exists(image_path):
        raise FileNotFoundError(f"图片文件不存在: {image_path}")

    try:
        img = Image.open(image_path)
        img = img.convert('L')  # 转为灰度
        img_np = np.array(img)
        height, width = img_np.shape
        # 提取第k个比特平面
        bit_plane = ((img_np >> k) & 1).astype(np.uint8)
        bit_plane_flat = bit_plane.flatten()
        return bit_plane, bit_plane_flat
    except Exception as e:
        print(f"错误: 无法处理图片 {image_path}: {e}")
        raise

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='预处理LDPC数据集')
    parser.add_argument('--dataset_dir', type=str, default='dataset',
                        help='数据集根目录 (default: dataset)')
    parser.add_argument('--preprocessed_dir', type=str, default='dataset/preprocessed',
                        help='预处理数据保存目录 (default: dataset/preprocessed)')

    args = parser.parse_args()

    save_preprocessed_data(args.dataset_dir, args.preprocessed_dir)
