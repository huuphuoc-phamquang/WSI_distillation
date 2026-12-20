"""Mô hình thầy (Gated ABMIL trên WSI), mô hình trò (MLP trên CT) và các hàm mất mát chưng cất."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedABMIL(nn.Module):
    """Thầy: gộp một túi patch UNI2-h (N, D) thành một đặc trưng bệnh nhân rồi phân loại hai lớp."""

    def __init__(self, in_dim=1536, hidden_dim=256, attn_dim=128, dropout=0.30):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout))
        self.attn_V = nn.Sequential(nn.Linear(hidden_dim, attn_dim), nn.Tanh())
        self.attn_U = nn.Sequential(nn.Linear(hidden_dim, attn_dim), nn.Sigmoid())
        self.attn_drop = nn.Dropout(0.25)
        self.attn_w = nn.Linear(attn_dim, 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, 2))

    def forward(self, x):
        h = self.proj(x)
        w = torch.softmax(self.attn_w(self.attn_drop(self.attn_V(h) * self.attn_U(h))), dim=0)
        feat = torch.sum(w * h, dim=0)
        return self.head(feat), feat, w.squeeze(-1)


class Student(nn.Module):
    """Trò: chỉ nhận đặc trưng CT. Nhánh map chỉ dùng cho L_feat khi huấn luyện, không dùng khi suy luận."""

    def __init__(self, d_in, d_target, hidden_dim=128, dropout=0.3, in_dropout=0.2):
        super().__init__()
        layers = [nn.Dropout(in_dropout)] if in_dropout > 0 else []
        self.enc = nn.Sequential(*layers, nn.Linear(d_in, hidden_dim), nn.GELU(), nn.Dropout(dropout))
        self.head = nn.Linear(hidden_dim, 2)
        self.map = nn.Linear(hidden_dim, d_target)

    def forward(self, x):
        f = self.enc(x)
        return self.head(f), self.map(f)


def kd_loss(student_logits, teacher_logits, temperature):
    """T^2 * KL(p_t^(T) || p_s^(T)) cho từng mẫu (chưa lấy trung bình)."""
    return F.kl_div(F.log_softmax(student_logits / temperature, -1), F.softmax(teacher_logits / temperature, -1),
                    reduction="none").sum(-1) * temperature ** 2


def info_nce(a, b, tau):
    a, b = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
    logits = a @ b.t() / tau
    target = torch.arange(len(a), device=a.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))


def feat_loss(kind, mapped, target, tau=0.1):
    """L_feat: căn chỉnh đặc trưng của trò với đích UNI2-h trung bình của tiêu bản."""
    if kind == "cosine":
        return (1.0 - F.cosine_similarity(mapped, target, dim=-1)).mean()
    if kind == "infonce":
        return info_nce(mapped, target, tau)
    if kind == "mse":
        return F.mse_loss(F.normalize(mapped, dim=-1), target) * target.shape[1]
    raise ValueError(f"feat_loss không hợp lệ: {kind}")
