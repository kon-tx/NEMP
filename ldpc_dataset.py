"""
ldpc_dataset.py

图片统一 512×512，样本改为 5 元素（移除 meta）：
    (info_bits, syndrome, received, flip_prob, probs_slice)
"""
from __future__ import print_function
import warnings
import os
from pyldpc import (make_ldpc, binaryproduct, code)
import decoder
from decoder import get_message
import torch.utils.data as data
import numpy as np
import torch
from scipy.stats import norm
import encoder
from getH import get_H
# from getHcu import get_H
from preprocess_data import load_preprocessed_H, load_preprocessed_data_package
from PIL import Image


seeds = {"train": 0, "val": 1, "test": 2}


class LDPC(data.Dataset):
    def __init__(self, partition="train", n_samples=9, flip_prob=None, H=None,
                 soft_labels=False, infinite_stream=False, bursty_s=[0], bursty_p=0.05,
                 device=None, dataset_dir="dataset", use_preprocessed=False):
        """
        Parameters:
        -----------
        partition        : train / val / test
        n_samples        : number of samples per flip_prob (int or list)
        flip_prob        : BSC channel flip probability (list or scalar)
        H                : parity check matrix（可选，None 时自动生成/加载）
        soft_labels      : 标签是连续值还是离散 {0,1}
        infinite_stream  : 耗尽时自动重新生成数据集
        bursty_s         : 突发噪声参数列表
        bursty_p         : 突发噪声概率
        device           : 保留参数，数据集本身不做 GPU 迁移
        dataset_dir      : 数据集根目录（包含 train/val/test 子文件夹）
        use_preprocessed : 是否使用预处理文件
        """
        self.partition  = partition
        self.flip_prob  = flip_prob if isinstance(flip_prob, list) else [flip_prob]
        self.soft_labels = soft_labels
        self.bursty_p   = bursty_p
        self.bursty_s   = bursty_s
        self.device     = device if device is not None else torch.device('cpu')
        self.dataset_dir      = dataset_dir
        self.use_preprocessed = use_preprocessed
        self.preprocessed_dir = os.path.join(dataset_dir, "preprocessed_40")

        self.n_samples = n_samples if isinstance(n_samples, list) \
            else [n_samples] * len(self.flip_prob)

        self.infinite_stream = infinite_stream
        self.seed = None if infinite_stream else seeds[self.partition]
        self.matrices_seed = 41

        # 滑窗半径（供 train_test.py 读取）
        self.context_k = 2

        self.generate_dataset(H)

        # edges 在 CPU 上；HYBRID_MODEL 负责 .to(device)
        self.edges = H2edges(self.H, device=torch.device('cpu'))

    # ------------------------------------------------------------------ #
    #  数据生成（5元素，无 meta）
    # ------------------------------------------------------------------ #
    def generate_data_from_images(self, bit_plane_segments):
        """
        从图片数据生成数据包。
        所有图片固定 512×512，二维上下文概率按整张图统计后按帧切片。
        每个样本为 5 元素：
            (info_bits, syndrome, r_slice, flip_prob_arr, probs_slice)
        """
        self.data = []
        print("使用二维上下左右4邻域上下文统计 p(y_i|u)，图片固定 512×512")

        for flip_p in self.flip_prob:
            flip_p = round(float(flip_p), 5)

            for seg in bit_plane_segments:
                # 兼容两种输入：
                #   1) (bit_plane_2d, bit_plane_flat)
                #   2) (bit_plane_2d, bit_plane_flat, image_stem, bit_idx)
                if len(seg) >= 4:
                    bit_plane_2d, bit_plane_flat, image_stem, bit_idx = seg[:4]
                else:
                    bit_plane_2d, bit_plane_flat = seg[:2]
                    image_stem = getattr(self, 'image_stem', 'unknown')
                    bit_idx = getattr(self, 'bit_plane', None)

                h, w        = bit_plane_2d.shape   # 应为 (512, 512)
                total_bits  = int(bit_plane_flat.shape[0])
                n_frames_img = total_bits // self.n
                if n_frames_img <= 0:
                    continue

                usable        = n_frames_img * self.n
                v_flat        = bit_plane_flat[:usable].astype(int)
                info_bits_arr = v_flat.reshape(n_frames_img, self.n)
                syndromes     = np.mod(info_bits_arr @ self.H.T, 2).astype(np.uint8)

                # 整张图加噪 → 二维上下文统计（按整图）
                r_flat_full  = encoder.bsc_channel(
                    bit_plane_flat.astype(int), flip_p, np.random).astype(int)
                r2d_full     = r_flat_full.reshape((h, w))
                probs2d_full = decoder.compute_initial_probs_with_cross_context_2d(
                    r2d_full, flip_p).reshape(-1)

                for fi in range(n_frames_img):
                    start = fi * self.n
                    end   = start + self.n

                    info_bits   = np.clip(info_bits_arr[fi].astype(np.float32), 0.0, 1.0)
                    syndrome    = np.clip(syndromes[fi].astype(np.float32),      0.0, 1.0)
                    r_slice     = np.clip(r_flat_full[start:end].astype(np.float32), 0.0, 1.0)
                    probs_slice = probs2d_full[start:end].astype(np.float32)

                    # 保留 NaN（边界标记），clip 非 NaN 部分
                    nan_mask    = np.isnan(probs_slice)
                    probs_slice = np.where(
                        nan_mask, probs_slice,
                        np.clip(probs_slice, 1e-6, 1 - 1e-6),
                    )

                    # 6 元素（第6个为meta）；__getitem__ 兼容并会丢弃 meta
                    sample = (info_bits, syndrome, r_slice,
                              np.array([flip_p], dtype=np.float32),
                              probs_slice,
                              {
                                  'image_stem': image_stem,
                                  'bit_plane': bit_idx,
                              })
                    self.data.append(sample)

    def generate_dataset(self, H=None, debug=True):
        if self.use_preprocessed:
            try:
                os.makedirs(self.preprocessed_dir, exist_ok=True)
            except Exception:
                pass

        # ---- H 矩阵 ----
        if H is not None:
            self.H = H
        elif self.use_preprocessed:
            try:
                self.H = load_preprocessed_H(self.preprocessed_dir)
            except FileNotFoundError:
                print("预处理H矩阵不存在，重新生成...")
                self.H = get_H(1536, 4096)
                try:
                    h_path = os.path.join(self.preprocessed_dir, "H_matrix.npy")
                    if not os.path.exists(h_path):
                        np.save(h_path, self.H)
                        print(f"H矩阵已保存: {h_path}")
                except Exception as e:
                    print(f"保存H矩阵失败: {e}")
        else:
            self.H = get_H(1536, 4096)
            # self.H = get_H(1984, 4096)

        self.n = self.H.shape[1]
        partition_dir = os.path.join(self.dataset_dir, self.partition)

        if debug:
            print("\nPartition: %s" % self.partition)
            print("Number of connections: %d" % np.sum(self.H))
            print("H_shape:", str(self.H.shape))

        # ---- 尝试加载预处理数据包（仅 train / val）----
        if self.use_preprocessed and self.partition in ["train", "val"]:
            try:
                self.data = load_preprocessed_data_package(
                    self.partition, self.preprocessed_dir)
                if debug:
                    print("N_samples: \t %d" % len(self.data))
                return
            except FileNotFoundError:
                print("预处理数据包不存在，重新生成...")

        # ---- 从图片实时生成 ----
        if self.partition == "train":
            image_bitplane_list = [
                ('test_023.png', 7), ('test_245.png', 7), ('test_273.png', 7), ('test_296.png', 7), ('4.1.06.tiff', 7),
                ('test_098.png', 7), ('mount.jpg', 6),    ('39.gif', 6),       ('test_251.png', 6), ('test_041.png', 6),
                ('test_022.png', 6), ('test_284.png', 6), ('test_066.png', 6), ('test_361.png', 6), ('test_352.png', 6),
                ('test_347.png', 6), ('test_167.png', 6), ('test_166.png', 6), ('test_348.png', 6), ('test_282.png', 6),
                ('test_077.png', 6), ('30.gif', 6),       ('test_345.png', 6), ('test_063.png', 5), ('test_270.png', 5),
                ('test_355.png', 5), ('test_260.png', 5), ('test_163.png', 5), ('test_146.png', 5), ('9.gif', 5),
                ('test_051.png', 5), ('test_015.png', 5), ('woman_darkhair.tiff', 5), ('35.gif', 5), ('Baboon.tiff', 5),
                ('test_152.png', 5), ('test_065.png', 5), ('test_148.png', 5), ('test_193.png', 5), ('test_011.png', 5),


                # ('test_266.png', 7), ('test_023.png', 7), ('test_373.png', 7), ('test_345.png', 7), ('test_382.png', 7),
                # ('test_304.png', 7), ('test_040.png', 7), ('test_100.png', 7), ('test_352.png', 7), ('9.gif', 7),
                # ('test_348.png', 6), ('test_355.png', 6), ('test_188.png', 6), ('test_148.png', 6), ('test_041.png', 6),
                # ('test_171.png', 6), ('test_005.png', 6), ('test_295.png', 6), ('test_389.png', 6), ('test_378.png', 6),
                # ('test_129.png', 6), ('test_364.png', 6), ('test_065.png', 6), ('test_066.png', 6), ('test_191.png', 6),
                # ('test_142.png', 6), ('test_055.png', 6), ('test_051.png', 6), ('test_204.png', 6), ('test_284.png', 6),
                # ('test_309.png', 6), ('test_099.png', 6), ('30.gif', 6),       ('test_151.png', 6), ('test_303.png', 6),
                # ('test_245.png', 6), ('test_372.png', 6), ('test_018.png', 6), ('test_077.png', 6), ('test_398.png', 6),
                # ('test_022.png', 6), ('test_015.png', 6), ('test_361.png', 6), ('test_296.png', 6), ('test_249.png', 6),
                # ('test_190.png', 5), ('mount.jpg', 5),    ('test_273.png', 5), ('test_381.png', 5), ('test_396.png', 5),
                # ('test_282.png', 5), ('39.gif', 5),       ('test_252.png', 5), ('test_163.png', 5), ('test_260.png', 5),
                # ('test_214.png', 5), ('test_004.png', 5), ('test_238.png', 5), ('test_298.png', 5), ('test_146.png', 5),
                # ('test_166.png', 5), ('test_215.png', 5), ('test_167.png', 5), ('test_095.png', 5), ('test_390.png', 5),
                # ('test_347.png', 5), ('test_176.png', 5), ('test_125.png', 5), ('test_180.png', 5), ('test_270.png', 5),
                # ('test_101.png', 5), ('test_251.png', 5), ('test_221.png', 5), ('test_193.png', 5), ('test_236.png', 5),
                # ('test_063.png', 5), ('test_011.png', 5), ('test_098.png', 5), ('test_152.png', 5), ('35.gif', 5),

            ]
        elif self.partition == "val":
            image_bitplane_list = [
                ('woman_darkhair.tiff', 5), ('test_163.png', 6), ('test_352.png', 5), ('mount.jpg', 6),   ('30.gif', 5),
                ('test_245.png', 7), ('test_015.png', 6), ('test_103.png',6), ('test_126.png',5),  ('test_187.png',7),


                # ('test_318.png', 7), ('test_163.png', 7), ('test_079.png', 7), ('test_333.png', 7), ('mount.jpg', 6),
                # ('30.gif', 6),       ('test_303.png', 6), ('test_015.png', 6), ('test_237.png', 6), ('test_103.png', 6),
                # ('test_312.png', 6), ('test_215.png', 6), ('test_220.png', 5), ('test_282.png', 5), ('test_126.png', 5),
                # ('test_187.png', 5), ('test_106.png', 5), ('test_245.png', 5), ('test_352.png', 5), ('test_323.png', 5),


            ]
        elif self.partition == "test":
            image_bitplane_list = [
                # ('parrot.png', 5),
                # ('monarch.png', 6),
                ('house.png', 6),
                # ('cameraman.png', 7),
                # ('pepper.png', 5),
                # ('fishstar.png', 5),
                # ('barbara.png', 5),
                # ('airplane.png', 5),
                # ('couple.png', 6),
                # ('lena.png', 7),
                # ('man.png', 6),
                # ('ship.png', 5),
                # ('lake.jpg', 6),

            ]
        else:
            image_bitplane_list = []

        bit_plane_segments = []
        _bit_indices = []
        _img_stems = []
        for img_path, bit_idx in image_bitplane_list:
            print(f"[TEST] 当前测试图片: {img_path} \t 比特平面: {bit_idx}")
            full_img_path = os.path.join(partition_dir, img_path)
            try:
                bit_plane_2d, bit_plane_flat = extract_bit_plane_from_image(
                    full_img_path, bit_idx)
                image_stem = os.path.splitext(os.path.basename(img_path))[0]
                bit_plane_segments.append((bit_plane_2d, bit_plane_flat, image_stem, bit_idx))
                _bit_indices.append(bit_idx)
                _img_stems.append(image_stem)
            except FileNotFoundError:
                print(f"警告: 图片不存在: {full_img_path}")
        # 记录当前 partition 使用的比特平面编号
        # 测试时通常只有一张图（一个平面），取众数兜底
        self.bit_plane = int(max(set(_bit_indices), key=_bit_indices.count))             if _bit_indices else None
        self.image_stems = _img_stems
        self.image_stem = _img_stems[0] if len(_img_stems) > 0 else "unknown"

        if len(bit_plane_segments) == 0:
            print(f"警告: {self.partition} 没有找到任何图片，数据集为空！")
            self.data = []
        else:
            self.generate_data_from_images(bit_plane_segments)

        # ---- 保存预处理数据包 ----
        if self.use_preprocessed and self.partition in ["train", "val"]:
            try:
                package_path = os.path.join(
                    self.preprocessed_dir, f"{self.partition}_data_package.pkl")
                if not os.path.exists(package_path):
                    print(f"保存预处理数据包: {self.partition}")
                    import pickle
                    with open(package_path, 'wb') as f:
                        pickle.dump(self.data, f)
                    print(f"已保存: {package_path}")
            except Exception as e:
                print(f"保存数据包失败: {e}")

        if debug:
            print("N_samples: \t %d" % len(self.data))

    def get_bit_ratio(self):
        m, n = self.H.shape
        return float(m) / float(n)

    def __getitem__(self, index):
        sample = self.data[index]

        # 兼容旧版6元素预处理包（丢弃 meta）
        if isinstance(sample, (list, tuple)) and len(sample) == 6:
            info_bits, syndrome, received, flip_prob, probs_slice, _meta = sample
        else:
            info_bits, syndrome, received, flip_prob, probs_slice = sample

        # 返回 CPU tensor；.to(device) 由 train_test.py 统一处理
        info_bits   = torch.from_numpy(info_bits)
        syndrome    = torch.from_numpy(syndrome)
        received    = torch.from_numpy(received)
        flip_prob   = torch.from_numpy(flip_prob)
        probs_slice = torch.from_numpy(probs_slice)

        if index == len(self.data) - 1 and self.infinite_stream:
            self.generate_dataset(self.H, debug=False)

        # 5 元素
        return info_bits, syndrome, received, flip_prob, probs_slice

    def __len__(self):
        return len(self.data)

    def get_message(self, x):
        return get_message(self.H, x)


# ======================================================================== #
#  辅助函数
# ======================================================================== #

def make_G(H, seed=None, systematic=True, sparse=True):
    if systematic:
        H, G = code.coding_matrix_systematic(H, sparse=sparse)
    else:
        H, G = code.coding_matrix(H, sparse=sparse)
    return H, G


def get_H_from_file(path="mckay96.3.963_n96_k48.txt"):
    f      = open(path, "r")
    header = f.readline().split(" ")
    n, k   = int(header[0]), int(header[1])
    fl     = f.readlines()
    H      = np.zeros((n - k, n))
    for i, line in enumerate(fl):
        for c_index in line.split("\t"):
            j = int(c_index) - 1
            H[i, j] = 1
    return H


def H2edges(H, device=None):
    """
    构建因子图边索引，默认 CPU tensor。
    HYBRID_MODEL.__init__ 负责 .to(actual_device)。
    """
    if device is None:
        device = torch.device('cpu')

    m, n = H.shape
    edges_f2v_r, edges_f2v_c = [], []
    edges_v2f_r, edges_v2f_c = [], []

    for j in range(n):
        for i in range(m):
            if H[i, j] == 1:
                edges_f2v_r.append(i + n)
                edges_f2v_c.append(j)
                edges_v2f_r.append(j)
                edges_v2f_c.append(i + n)

    return {
        "f2v": [torch.LongTensor(edges_f2v_r).to(device),
                torch.LongTensor(edges_f2v_c).to(device)],
        "v2f": [torch.LongTensor(edges_v2f_r).to(device),
                torch.LongTensor(edges_v2f_c).to(device)],
    }


def check_image_exists(image_path):
    if not os.path.exists(image_path):
        print(f"警告: 图片不存在: {image_path}")
        return False
    return True


def extract_bit_plane_from_image(image_path, k):
    if not check_image_exists(image_path):
        raise FileNotFoundError(f"图片不存在: {image_path}")
    try:
        img    = Image.open(image_path).convert('L')
        img_np = np.array(img)
        bit_plane      = ((img_np >> k) & 1).astype(np.uint8)
        bit_plane_flat = bit_plane.flatten()
        return bit_plane, bit_plane_flat
    except Exception as e:
        print(f"错误: 无法处理图片 {image_path}: {e}")
        raise


def batch_collate_fn(batch):
    """
    5 元素 collate（无 meta）。
    返回 CPU tensor，device 迁移由 train_test.py 处理。
    """
    info_bits_batch   = torch.stack([item[0] for item in batch])
    syndrome_batch    = torch.stack([item[1] for item in batch])
    received_batch    = torch.stack([item[2] for item in batch])
    flip_prob_batch   = torch.stack([item[3] for item in batch])
    probs_slice_batch = torch.stack([item[4] for item in batch])

    return (info_bits_batch, syndrome_batch, received_batch,
            flip_prob_batch, probs_slice_batch)


if __name__ == '__main__':
    H = get_H_from_file(path="mckay96.3.963_n96_k48.txt")