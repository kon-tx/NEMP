import numpy as np
#from pyldpc import utils


def encode_random_message_bsc(H, flip_prob, seed=None):
    """
    IMPORTANT: tG can be transposed coding matrix scipy.sparse.csr_matrix
    object to speed up calculations. Randomly computes a k-bits message v,
    where G's shape is (k,n). And sends it through the canal.

    Message v is passed to G: d = v,G. d is a n-vector turned into a BPSK
    modulated vector x. Then Additive White Gaussian Noise (AWGN) is added.

    SNR is the Signal-Noise Ratio: SNR = 10log(1/variance) in decibels, where
    variance is the variance of the AWGN.
    Remember:
        1. d = v.G => tG.tv = td
        2. x = BPSK(d) (or if you prefer the math: x = pow(-1,d) )
        3. y = x + AWGN(0, snr)

    ----------------------------

    Parameters:
    -----------
    H: 校验矩阵，shape (m, n)
    flip_prob: BSC信道翻转概率
    seed: 随机种子
    
    Returns:
    --------
    info_bits: 原始信息比特
    syndrome: 伴随式
    received: 接收到的码字
    """
    rnd = np.random.RandomState(seed)
    m, n = H.shape
    
    # 生成随机信息比特（长度为n）
    info_bits = rnd.randint(0, 2, n)
    
    # 计算伴随式
    syndrome = np.mod(H @ info_bits.T, 2)
    
    # 通过BSC信道
    received = bsc_channel(info_bits, flip_prob, rnd)
    
    return info_bits, syndrome, received


def encode(H, info_bits, seed=None):
    """
    使用校验矩阵H对信息比特进行编码，计算伴随式
    
    Parameters:
    -----------
    H: 校验矩阵，形状为(m, n)
    info_bits: 信息比特，长度为n
    seed: 随机种子
    
    Returns:
    --------
    syndrome: 伴随式，长度为m
    """
    syndrome = np.mod(H @ info_bits.T, 2)
    return syndrome


def bsc_channel(codeword, flip_prob, rnd):
    """
    BSC信道：以翻转概率flip_prob对每个位进行独立翻转
    
    Parameters:
    -----------
    codeword: 输入码字
    flip_prob: 翻转概率
    rnd: 随机数生成器
    
    Returns:
    --------
    received: 经过BSC信道后的接收码字
    """
    flip = rnd.rand(*codeword.shape) < flip_prob
    return np.mod(codeword + flip, 2)


def bursty_channel(codeword, p, flip_prob_range, rnd):
    """
    突发BSC信道：以概率p在flip_prob_range范围内随机选择翻转概率
    
    Parameters:
    -----------
    codeword: 输入码字
    p: 突发概率
    flip_prob_range: 翻转概率范围，如[0.02, 0.06]
    rnd: 随机数生成器
    
    Returns:
    --------
    received: 经过突发BSC信道后的接收码字
    """
    n = codeword.shape[0]
    burst_mask = (rnd.rand(n) < p).astype(np.float32)
    
    if len(flip_prob_range) < 2:
        flip_prob_burst = flip_prob_range[0]
    else:
        flip_prob_burst = rnd.rand(1) * (flip_prob_range[1] - flip_prob_range[0]) + flip_prob_range[0]
    
    # 对突发位置使用不同的翻转概率
    flip_burst = rnd.rand(n) < flip_prob_burst
    flip_normal = rnd.rand(n) < 0.001  # 正常位置的翻转概率很小
    
    flip = burst_mask * flip_burst + (1 - burst_mask) * flip_normal
    return np.mod(codeword + flip, 2)


def get_message_from_encoder(H, received_bits):
    """
    从接收比特中提取信息（这里直接返回接收比特，因为BSC信道下直接解码）
    
    Parameters:
    -----------
    H: 校验矩阵
    received_bits: 接收到的比特
    
    Returns:
    --------
    message: 解码后的信息比特
    """
    # 在BSC信道下，我们直接返回接收比特
    # 实际的解码工作由LDPC解码器完成
    return received_bits


def encode_with_syndrome(H, info_bits):
    """
    使用校验矩阵H计算伴随式
    
    Parameters:
    -----------
    H: 校验矩阵，形状为(m, n)
    info_bits: 信息比特，长度为n
    
    Returns:
    --------
    syndrome: 伴随式，长度为m
    """
    return np.mod(H @ info_bits.T, 2)


def check_syndrome(H, received_bits):
    """
    检查接收比特的伴随式是否为零（无错误）
    
    Parameters:
    -----------
    H: 校验矩阵
    received_bits: 接收到的比特
    
    Returns:
    --------
    is_valid: 布尔值，表示是否无错误
    syndrome: 伴随式
    """
    syndrome = np.mod(H @ received_bits.T, 2)
    is_valid = np.all(syndrome == 0)
    return is_valid, syndrome

