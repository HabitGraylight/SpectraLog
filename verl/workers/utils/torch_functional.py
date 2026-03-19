def calculate_spectral_efficiency(h, eps=1e-8):
    """
    h: (seq_len, hidden_dim) 
    数学原理：计算隐空间流形的谱熵，衡量流形的扩张程度。
    """
    # 1. 归一化，移除均值（聚焦于流形的形状而非位置）
    h_centered = h - h.mean(dim=0)
    
    # 2. 计算协方差矩阵 C = H^T * H / (L-1)
    # 维度变为 [D, D]，0.6B 模型 D=1024，计算量极小
    cov = torch.matmul(h_centered.t(), h_centered) / (h.size(0) - 1)
    
    # 3. 计算特征值 (eigh 专门用于对称矩阵，梯度更稳定)
    # 选最大的 k 个特征值即可，或者全算
    eigvals = torch.linalg.eigvalsh(cov)
    eigvals = torch.clamp(eigvals, min=eps) # 防止 log(0)
    
    # 4. 计算谱分布的 Shannon Entropy
    probs = eigvals / eigvals.sum()
    spectral_entropy = -torch.sum(probs * torch.log(probs))
    
    # 5. 返回有效秩 (Effective Rank)
    return torch.exp(spectral_entropy)