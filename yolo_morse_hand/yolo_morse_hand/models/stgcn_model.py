"""
Kiến trúc mạng ST-GCN (Spatial-Temporal Graph Convolutional Network) cho cử chỉ bàn tay.

Biểu diễn bàn tay dưới dạng đồ thị không gian - thời gian G = (V, E):
- V = 21 đỉnh (node), tương ứng 21 khớp xương bàn tay từ MediaPipe Hands:
    0: Cổ tay (WRIST)
    1-4: Ngón cái (THUMB)
    5-8: Ngón trỏ (INDEX)
    9-12: Ngón giữa (MIDDLE)
    13-16: Ngón áp út (RING)
    17-20: Ngón út (PINKY)
- E_spatial: Các cạnh nối xương tự nhiên của bàn tay (20 cạnh khung xương + cạnh lòng bàn tay).
- E_temporal: Nối cùng một khớp xương giữa frame t và frame t+1 thông qua tích chập thời gian.

Ma trận kề A có dạng (K=3, V=21, V=21) theo phân hoạch không gian của Yan et al. (ST-GCN):
- A[0]: Tự nối (self-link, ma trận đơn vị I).
- A[1]: Cạnh hướng vào tâm (cổ tay / khớp gốc gần cổ tay hơn).
- A[2]: Cạnh hướng ra ngoài (đầu ngón tay / khớp xa cổ tay hơn).
Mỗi nhánh có trọng số riêng trong S-GCN và được nhân với mặt nạ trọng số học được
`edge_importance` để mạng tự ưu tiên những khớp/cạnh quan trọng (ví dụ đầu ngón cái & trỏ
khi phân biệt OK vs FIST vs PALM).
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_HAND_NODES = 21

# Danh sách các cạnh nối vật lý của bàn tay MediaPipe (cha -> con, gốc ở cổ tay = 0)
HAND_EDGES: List[Tuple[int, int]] = [
    # Ngón cái (Thumb)
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Ngón trỏ (Index)
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Ngón giữa (Middle)
    (0, 9), (9, 10), (10, 11), (11, 12),
    # Ngón áp út (Ring)
    (0, 13), (13, 14), (14, 15), (15, 16),
    # Ngón út (Pinky)
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Các cạnh ngang ở khớp gốc lòng bàn tay để tăng trao đổi thông tin giữa các ngón
    (5, 9), (9, 13), (13, 17),
]


def _normalize_digraph(adj: np.ndarray) -> np.ndarray:
    """
    Chuẩn hóa ma trận kề theo bậc cột: A_norm = A * D^(-1).
    Giúp tổng trọng số đi vào mỗi nút ổn định, tránh bùng nổ hoặc triệt tiêu gradient.
    """
    deg = adj.sum(axis=0)
    deg_inv = np.zeros_like(deg, dtype=np.float32)
    nonzero = deg > 0
    deg_inv[nonzero] = 1.0 / deg[nonzero]
    return (adj * deg_inv[np.newaxis, :]).astype(np.float32)


def build_hand_adjacency_matrix(num_nodes: int = NUM_HAND_NODES) -> np.ndarray:
    """
    Xây dựng tensor ma trận kề 3 nhánh không gian A ∈ R^(3 × 21 × 21):
    - A[0]: Self-connection (mỗi khớp tự nhìn chính nó).
    - A[1]: Inward edges (con -> cha, hướng về cổ tay).
    - A[2]: Outward edges (cha -> con, hướng ra đầu ngón tay).
    """
    a_self = np.eye(num_nodes, dtype=np.float32)
    a_in = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    a_out = np.zeros((num_nodes, num_nodes), dtype=np.float32)

    for parent, child in HAND_EDGES:
        a_in[parent, child] = 1.0
        a_out[child, parent] = 1.0

    a_in = _normalize_digraph(a_in)
    a_out = _normalize_digraph(a_out)
    return np.stack([a_self, a_in, a_out], axis=0)  # (3, 21, 21)


class SpatialGraphConv(nn.Module):
    """
    Lớp tích chập đồ thị không gian (S-GCN).

    Đầu vào: x có shape (N, C_in, T, V)
    - N: batch size
    - C_in: số kênh đặc trưng mỗi khớp (ban đầu là 3: x, y, z)
    - T: độ dài chuỗi frame
    - V: 21 khớp bàn tay

    Thực hiện Conv2d 1×1 để chiếu lên (K * C_out) kênh rồi nhân tổng hợp theo ma trận kề A.
    """

    def __init__(self, in_channels: int, out_channels: int, num_subsets: int = 3) -> None:
        super().__init__()
        self.num_subsets = num_subsets
        self.conv = nn.Conv2d(in_channels, out_channels * num_subsets, kernel_size=1)

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        # x: (N, C_in, T, V) -> (N, K * C_out, T, V)
        n, _, t, v = x.shape
        x = self.conv(x)
        x = x.view(n, self.num_subsets, -1, t, v)
        # Nhân tổng hợp theo đồ thị: sum_{k, v} x[n, k, c, t, v] * a[k, v, w]
        out = torch.einsum("nkctv,kvw->nctw", x, a)
        return out.contiguous()


class STGCNBlock(nn.Module):
    """
    Một khối ST-GCN hoàn chỉnh gồm:
    1. Spatial Graph Convolution (S-GCN): học quan hệ giữa 21 khớp trong từng frame.
    2. BatchNorm + ReLU.
    3. Temporal Convolution (T-GCN): Conv2d kernel=(temporal_kernel, 1) học chuyển động qua thời gian.
    4. BatchNorm + Dropout + Residual Connection + ReLU.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        temporal_kernel: int = 5,
        stride: int = 1,
        dropout: float = 0.25,
        residual: bool = True,
    ) -> None:
        super().__init__()
        assert temporal_kernel % 2 == 1, "temporal_kernel nên là số lẻ để giữ padding đối xứng."
        pad = (temporal_kernel - 1) // 2

        self.gcn = SpatialGraphConv(in_channels, out_channels, num_subsets=3)
        self.bn_s = nn.BatchNorm2d(out_channels)
        self.tcn = nn.Sequential(
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=(temporal_kernel, 1),
                stride=(stride, 1),
                padding=(pad, 0),
            ),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout, inplace=True),
        )
        self.relu = nn.ReLU(inplace=True)

        if not residual:
            self.residual: nn.Module = lambda _: 0
        elif in_channels == out_channels and stride == 1:
            self.residual = nn.Identity()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        res = self.residual(x)
        x = self.gcn(x, a)
        x = self.relu(self.bn_s(x))
        x = self.tcn(x)
        return self.relu(x + res)


class HandSTGCN(nn.Module):
    """
    Mạng ST-GCN phân loại 3 cử chỉ bàn tay ('fist', 'palm', 'ok') từ chuỗi 21 landmark 3D.

    Đầu vào chuẩn: tensor shape (N, C=3, T, V=21)
    - N: batch size
    - C=3: tọa độ (x, y, z) đã chuẩn hóa theo gốc cổ tay & tỷ lệ bàn tay
    - T: độ dài chuỗi frame (16, 24 hoặc 32)
    - V=21: 21 khớp tay

    Cấu trúc kênh mặc định với base_channels=64:
    3 -> 64 -> 64 -> 128 (stride=2) -> 256 (stride=2) -> GlobalAvgPool -> FC -> 3 classes.
    Đủ sâu để học đặc trưng hình học & động học nhưng vẫn rất nhẹ (~0.6M params),
    chạy real-time nhanh ngay cả trên CPU.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 3,
        base_channels: int = 64,
        temporal_kernel: int = 5,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.base_channels = base_channels
        self.temporal_kernel = temporal_kernel
        self.dropout = dropout

        # Đăng ký ma trận kề A dưới dạng buffer (đi theo model khi chuyển CPU/CUDA)
        adj_np = build_hand_adjacency_matrix(NUM_HAND_NODES)
        self.register_buffer("adj", torch.tensor(adj_np, dtype=torch.float32))

        # BatchNorm đầu vào theo (V * C) để ổn định phân phối tọa độ giữa các người dùng khác nhau
        self.data_bn = nn.BatchNorm1d(in_channels * NUM_HAND_NODES)

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4

        self.blocks = nn.ModuleList(
            [
                STGCNBlock(in_channels, c1, temporal_kernel=temporal_kernel, stride=1, dropout=dropout, residual=False),
                STGCNBlock(c1, c1, temporal_kernel=temporal_kernel, stride=1, dropout=dropout),
                STGCNBlock(c1, c2, temporal_kernel=temporal_kernel, stride=2, dropout=dropout),
                STGCNBlock(c2, c3, temporal_kernel=temporal_kernel, stride=2, dropout=dropout),
            ]
        )

        # Trọng số học được cho từng cạnh ở mỗi block (edge importance weighting)
        self.edge_importance = nn.ParameterList(
            [nn.Parameter(torch.ones_like(self.adj)) for _ in self.blocks]
        )

        # Classification head: Global Average Pooling -> Dropout -> Linear
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(c3, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass trả về logits (chưa softmax) shape (N, num_classes).
        Khi dùng CrossEntropyLoss trong huấn luyện, PyTorch tự tính LogSoftmax bên trong.
        """
        n, c, t, v = x.shape

        # Data normalization: (N, C, T, V) -> (N, V*C, T) -> BN -> (N, C, T, V)
        x = x.permute(0, 3, 1, 2).contiguous().view(n, v * c, t)
        x = self.data_bn(x)
        x = x.view(n, v, c, t).permute(0, 2, 3, 1).contiguous()

        for block, importance in zip(self.blocks, self.edge_importance):
            x = block(x, self.adj * importance)

        # Global Average Pooling trên cả chiều thời gian T và không gian V -> (N, C_out)
        x = F.adaptive_avg_pool2d(x, (1, 1)).view(n, -1)
        return self.head(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Trả về xác suất Softmax shape (N, num_classes) dùng trong suy luận."""
        logits = self.forward(x)
        return F.softmax(logits, dim=-1)


def count_parameters(model: nn.Module) -> int:
    """Đếm tổng số tham số có thể huấn luyện của mạng ST-GCN."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
