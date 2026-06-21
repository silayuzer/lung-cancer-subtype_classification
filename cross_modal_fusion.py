import torch
import torch.nn as nn
import torch.nn.functional as F


class ABMILAttention(nn.Module):
    def __init__(self, input_dim=1536, hidden_dim=256, dropout=0.25):
        super().__init__()
        self.attention_V = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
        )
        self.attention_U = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Sigmoid(),
            nn.Dropout(dropout),
        )
        self.attention_w = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        A_V = self.attention_V(x)
        A_U = self.attention_U(x)
        A = self.attention_w(A_V * A_U)
        A = torch.softmax(A, dim=0)
        z = (A * x).sum(dim=0, keepdim=True)
        return z, A.squeeze(-1)


class CrossAttentionBlock(nn.Module):
    def __init__(self, dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, query, key_value):
        B = query.size(0)
        residual = query
        Q = self.q(query).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k(key_value).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v(key_value).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        attn = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn_weights = attn.clone()
        attn = self.dropout(attn)
        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).contiguous().view(B, -1, self.num_heads * self.head_dim)
        out = self.out_proj(out)
        out = self.norm(out + residual)
        return out, attn_weights


class SelfAttentionBlock(nn.Module):
    def __init__(self, dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        attn_out, _ = self.attn(x, x, x)
        return self.norm(x + self.dropout(attn_out))


class CrossModalFusion(nn.Module):
    def __init__(
        self,
        wsi_dim=1536,
        ct_dim=768,
        fusion_dim=512,
        abmil_hidden=256,
        num_heads=8,
        num_fusion_layers=2,
        num_classes=2,
        dropout=0.1,
        abmil_dropout=0.25,
    ):
        super().__init__()

        self.abmil = ABMILAttention(wsi_dim, abmil_hidden, abmil_dropout)

        self.wsi_proj = nn.Sequential(
            nn.Linear(wsi_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.ct_proj = nn.Sequential(
            nn.Linear(ct_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.wsi_self_attn = nn.ModuleList(
            [SelfAttentionBlock(fusion_dim, num_heads, dropout) for _ in range(num_fusion_layers)]
        )
        self.ct_self_attn = nn.ModuleList(
            [SelfAttentionBlock(fusion_dim, num_heads, dropout) for _ in range(num_fusion_layers)]
        )

        self.wsi_to_ct_attn = CrossAttentionBlock(fusion_dim, num_heads, dropout)
        self.ct_to_wsi_attn = CrossAttentionBlock(fusion_dim, num_heads, dropout)

        self.ffn = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim // 2, num_classes),
        )

        self.contrastive_proj = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim),
            nn.GELU(),
            nn.Linear(fusion_dim, 128),
        )

    def forward(self, wsi_patches, ct_feat, return_attn=False):
        wsi_slide, attn_weights = self.abmil(wsi_patches)

        wsi = self.wsi_proj(wsi_slide)
        ct = self.ct_proj(ct_feat).unsqueeze(1)
        wsi = wsi.unsqueeze(1)

        for layer in self.wsi_self_attn:
            wsi = layer(wsi)
        for layer in self.ct_self_attn:
            ct = layer(ct)

        wsi_from_ct, cross_attn_wsi = self.wsi_to_ct_attn(wsi, ct)
        ct_from_wsi, cross_attn_ct = self.ct_to_wsi_attn(ct, wsi)

        wsi_out = wsi_from_ct.squeeze(1)
        ct_out = ct_from_wsi.squeeze(1)

        fused = self.ffn(torch.cat([wsi_out, ct_out], dim=-1))
        logits = self.classifier(fused)

        wsi_z = F.normalize(self.contrastive_proj(wsi_out), dim=-1)
        ct_z = F.normalize(self.contrastive_proj(ct_out), dim=-1)

        if return_attn:
            return logits, wsi_z, ct_z, attn_weights
        return logits, wsi_z, ct_z


class SupConLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, z1, z2, labels):
        B = z1.size(0)
        z = torch.cat([z1, z2], dim=0)
        labels_repeated = torch.cat([labels, labels], dim=0)
        sim = torch.matmul(z, z.T) / self.temperature
        mask_pos = (labels_repeated.unsqueeze(0) == labels_repeated.unsqueeze(1)).float()
        mask_self = torch.eye(2 * B, device=z.device)
        mask_pos = mask_pos - mask_self
        exp_sim = torch.exp(sim) * (1 - mask_self)
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)
        loss = -(mask_pos * log_prob).sum(dim=1) / (mask_pos.sum(dim=1) + 1e-8)
        return loss.mean()