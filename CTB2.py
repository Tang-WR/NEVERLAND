import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ==========================================
# 1. 基础组件 (Basic Components)
# ==========================================

class Mish(nn.Module):
    """
    论文 4.2.1: 改进激活函数 Mish
    f(x) = x * tanh(ln(1 + e^x))
    """

    def forward(self, x):
        return x * torch.tanh(F.softplus(x))


class GatedFusion(nn.Module):
    """
    论文 4.2.3: 自适应门控融合 (Adaptive Gated Fusion)
    P_out = Conv(P_in) * Sigmoid(Gate(P_context))
    """

    def __init__(self, channels):
        super().__init__()
        self.gate_conv = nn.Conv1d(channels, channels, kernel_size=1)
        self.feat_conv = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.norm = nn.LayerNorm(channels)  # Channel-wise norm requires permute later

    def forward(self, x):
        # x: [Batch, Channels, Length]
        gate = torch.sigmoid(self.gate_conv(x))
        feat = self.feat_conv(x)
        return feat * gate


# ==========================================
# 2. 混合骨干网络 (Hybrid Backbone)
# ==========================================

class DetailBranch_CNN(nn.Module):
    """
    论文 3.2.1 P1层: 1D-CNN 提取局部细节
    """

    def __init__(self, embed_dim, out_channels=256):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, out_channels, kernel_size=k, padding='same')
            for k in [2, 3, 5]  # 对应论文表格中的 Kernel Sizes
        ])
        self.activation = Mish()
        # 将不同核的输出融合
        self.fusion = nn.Conv1d(out_channels * 3, out_channels, kernel_size=1)

    def forward(self, x):
        # x: [Batch, Length, Dim] -> [Batch, Dim, Length] for Conv1d
        x = x.transpose(1, 2)
        outputs = [self.activation(conv(x)) for conv in self.convs]
        # Concat along channel dimension
        out = torch.cat(outputs, dim=1)
        out = self.fusion(out)
        return out  # [Batch, 256, Length]


class SemanticBranch_Transformer(nn.Module):
    """
    论文 3.2.1 P2/P3层: Transformer Encoder
    """

    def __init__(self, input_dim, hidden_dim, layers, heads, downsample_factor=1):
        super().__init__()
        self.embedding_project = nn.Linear(input_dim, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=hidden_dim * 4,
            activation='gelu',  # Transformer内部保持GELU或改为Mish
            batch_first=True,
            dropout=0.2
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.downsample_factor = downsample_factor
        self.pool = nn.AvgPool1d(kernel_size=downsample_factor,
                                 stride=downsample_factor) if downsample_factor > 1 else None

    def forward(self, x):
        # x: [Batch, Length, Dim]
        x = self.embedding_project(x)
        x = self.transformer(x)

        # 下采样以构建金字塔层级
        if self.pool:
            # [Batch, Length, Dim] -> [Batch, Dim, Length] -> Pool -> [Batch, Length, Dim]
            x = x.transpose(1, 2)
            x = self.pool(x)
            x = x.transpose(1, 2)
        return x  # [Batch, Length/Factor, Hidden_Dim]


# ==========================================
# 3. Bi-FPN 核心模块 (The Core)
# ==========================================

class BiFPN_Block(nn.Module):
    """
    论文 3.2.2: 双向加权特征金字塔
    包含 Top-Down 和 Bottom-Up 路径，以及加权融合
    """

    def __init__(self, feature_dim=256):
        super().__init__()
        self.epsilon = 1e-4

        # 可学习权重 (Learnable Weights) for 3 levels
        # 假设每个节点的输入来源为 2-3 个，简化为每个层级一组权重
        self.w1 = nn.Parameter(torch.ones(3, dtype=torch.float32))
        self.w2 = nn.Parameter(torch.ones(3, dtype=torch.float32))
        self.w3 = nn.Parameter(torch.ones(3, dtype=torch.float32))

        # 门控融合单元
        self.p1_gate = GatedFusion(feature_dim)
        self.p2_gate = GatedFusion(feature_dim)
        self.p3_gate = GatedFusion(feature_dim)

        self.mish = Mish()

    def forward(self, p1, p2, p3):
        """
        p1: [B, C, L]   (底层)
        p2: [B, C, L/2] (中层)
        p3: [B, C, L/4] (高层)
        """
        # --- 1. Top-Down Path (自顶向下) ---
        # P3 不变
        p3_td = p3

        # P2_td = Conv(w1*P2 + w2*Resize(P3))
        w_p2 = F.relu(self.w1)
        w_p2 = w_p2 / (torch.sum(w_p2) + self.epsilon)

        p3_up = F.interpolate(p3_td, size=p2.shape[-1], mode='nearest')
        p2_td = self.mish(w_p2[0] * p2 + w_p2[1] * p3_up)

        # P1_td = Conv(w1*P1 + w2*Resize(P2_td))
        w_p1 = F.relu(self.w2)
        w_p1 = w_p1 / (torch.sum(w_p1) + self.epsilon)

        p2_up = F.interpolate(p2_td, size=p1.shape[-1], mode='nearest')
        p1_td = self.mish(w_p1[0] * p1 + w_p1[1] * p2_up)

        # --- 2. Bottom-Up Path (自底向上) & Gated Fusion ---
        # P1_out
        p1_out = self.p1_gate(p1_td)

        # P2_out = Conv(w1*P2 + w2*P2_td + w3*Resize(P1_out))
        w_bu2 = F.relu(self.w3)
        w_bu2 = w_bu2 / (torch.sum(w_bu2) + self.epsilon)

        p1_down = F.interpolate(p1_out, size=p2.shape[-1], mode='nearest')
        p2_out = self.p2_gate(self.mish(w_bu2[0] * p2 + w_bu2[1] * p2_td + w_bu2[2] * p1_down))

        # P3_out
        p2_down = F.interpolate(p2_out, size=p3.shape[-1], mode='nearest')
        # 这里简化为 P3 + P3_td + P2_down
        p3_out = self.p3_gate(self.mish(p3 + p3_td + p2_down))  # 简化权重

        return p1_out, p2_out, p3_out


# ==========================================
# 4. CTB (HRI-Net v2) 主模型
# ==========================================

class CTB_Net(nn.Module):
    def __init__(self, vocab_size=30000, embed_dim=768, fpn_dim=256):
        super().__init__()

        # 1. Word Embedding
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_encoder = nn.Parameter(torch.randn(1, 512, embed_dim))  # 简化的位置编码

        # 2. Backbone Branches (混合架构)
        # P1: CNN (Detail)
        self.backbone_p1 = DetailBranch_CNN(embed_dim, out_channels=fpn_dim)

        # P2: Shallow Transformer (Phrase) - Downsample x2
        self.backbone_p2 = SemanticBranch_Transformer(embed_dim, fpn_dim, layers=2, heads=4, downsample_factor=2)

        # P3: Deep Transformer (Intent) - Downsample x4
        self.backbone_p3 = SemanticBranch_Transformer(embed_dim, fpn_dim, layers=6, heads=8, downsample_factor=4)

        # 3. Bi-FPN Neck
        self.bi_fpn = BiFPN_Block(feature_dim=fpn_dim)

        # 4. Reconstruction Head
        self.alpha = nn.Parameter(torch.tensor(0.1))  # 门控系数
        self.final_proj = nn.Linear(fpn_dim, embed_dim)  # 投影回原始维度
        self.layer_norm = nn.LayerNorm(embed_dim)

        # 意图分类头 (用于对比学习训练或分类任务)
        self.intent_classifier = nn.Linear(embed_dim, 1024)  # 假设有1024类意图

    def forward(self, x):
        """
        x: [Batch, Length] (Token Indices)
        """
        # Embedding
        emb = self.embedding(x)  # [B, L, 768]
        emb = emb + self.pos_encoder[:, :emb.size(1), :]

        # --- Step 1: Feature Extraction ---
        # P1: CNN [B, 256, L]
        p1 = self.backbone_p1(emb)

        # P2: Trans [B, L/2, 256] -> Permute to [B, 256, L/2]
        p2 = self.backbone_p2(emb).transpose(1, 2)

        # P3: Trans [B, L/4, 256] -> Permute to [B, 256, L/4]
        p3 = self.backbone_p3(emb).transpose(1, 2)

        # --- Step 2: Bi-FPN Interaction ---
        p1_out, p2_out, p3_out = self.bi_fpn(p1, p2, p3)

        # --- Step 3: Reconstruction ---
        # 我们主要利用 P1_out (高分辨率增强特征) 或将所有层级 Upsample 后融合
        # 这里为了对齐原始输入，取 P1_out
        enhanced_feat = p1_out.transpose(1, 2)  # [B, L, 256]
        enhanced_feat = self.final_proj(enhanced_feat)  # [B, L, 768]

        # Residual Connection (ResNet思想)
        # X_final = Norm(X_raw + alpha * FPN_out)
        out = self.layer_norm(emb + self.alpha * enhanced_feat)

        return out

    def predict_uncertainty(self, x, num_samples=5):
        """
        论文 4.3.1: 基于熵值的意图不确定性量化
        使用 MC Dropout (训练时开启 Dropout，推理时多次前向)
        """
        self.train()  # 开启 Dropout
        outputs = []
        with torch.no_grad():
            for _ in range(num_samples):
                feat = self.forward(x)
                # 取句向量 (Mean Pooling)
                sent_emb = feat.mean(dim=1)
                logits = self.intent_classifier(sent_emb)
                probs = F.softmax(logits, dim=-1)
                outputs.append(probs.unsqueeze(0))

        # 计算方差 [Num_samples, B, Classes] -> Variance
        outputs = torch.cat(outputs, dim=0)
        variance = torch.var(outputs, dim=0).mean(dim=-1)  # [Batch]

        return variance  # 返回每个样本的不确定性分数


# ==========================================
# 5. 测试代码 (Usage Example)
# ==========================================

if __name__ == "__main__":
    # 模拟输入：Batch=2, Length=64
    input_ids = torch.randint(0, 30000, (2, 64))

    # 初始化模型
    model = CTB_Net(vocab_size=30000, embed_dim=768, fpn_dim=256)

    # 1. 前向传播
    enhanced_embedding = model(input_ids)
    print(f"Output Shape: {enhanced_embedding.shape}")  # Should be [2, 64, 768]

    # 2. 不确定性检测
    uncertainty = model.predict_uncertainty(input_ids)
    print(f"Uncertainty Scores: {uncertainty}")

    # 3. 检查梯度 (验证可学习权重)
    # loss = enhanced_embedding.sum()
    # loss.backward()
    # print(f"BiFPN w1 grad: {model.bi_fpn.w1.grad}")

    import torch


    # ==========================================
    # 补充组件：简易分词器 (模拟真实场景)
    # ==========================================
    class SimpleTokenizer:
        def __init__(self):
            # 这里模拟一个词表，真实场景通常有 30000+ 个字
            # 我们把这句话里的字手动加进去，防止报错
            self.char2id = {
                '<PAD>': 0, '<UNK>': 1,
                '被': 2, '蛇': 3, '毒': 4, '咬': 5, '了': 6,
                '啷': 7, '个': 8, '搞': 9
            }
            self.id2char = {v: k for k, v in self.char2id.items()}

        def encode(self, text, max_length=64):
            """把中文变成数字列表"""
            ids = []
            for char in text:
                # 如果字在词表里就转ID，不在就用 1 (<UNK>)
                ids.append(self.char2id.get(char, 1))

            # 填充或截断到固定长度 (Padding)
            if len(ids) < max_length:
                ids = ids + [0] * (max_length - len(ids))  # 补0
            else:
                ids = ids[:max_length]  # 截断

            return torch.tensor([ids], dtype=torch.long)  # 变成 Tensor [1, 64]


    # ==========================================
    # 实战：处理“被蛇毒蛇咬了啷个搞”
    # ==========================================

    def run_inference():
        # 1. 准备文本
        input_text = "被蛇毒蛇咬了啷个搞"
        print(f"原始输入: {input_text}")

        # 2. 初始化分词器
        tokenizer = SimpleTokenizer()
        input_ids = tokenizer.encode(input_text)
        print(f"模型输入 (Token IDs): {input_ids[0, :10]}...")  # 只打印前10个看一眼

        # 3. 初始化模型 (注意：这里是随机初始化的，没经过训练)
        # 假设我们要分类出 3 种意图：[0: 医疗急救, 1: 闲聊, 2: 投诉]
        model = CTB_Net(vocab_size=100, embed_dim=768, fpn_dim=256)
        model.eval()  # 切换到预测模式

        # 4. 模型计算
        with torch.no_grad():
            # 获取特征向量 [Batch, Length, Dim]
            features = model(input_ids)

            # 获取整句向量 (通常取平均值 Mean Pooling)
            sentence_embedding = features.mean(dim=1)  # [1, 768]

            # 预测意图 (过分类器)
            logits = model.intent_classifier(sentence_embedding)  # [1, 1024]

            # 算出概率
            probs = torch.nn.functional.softmax(logits, dim=-1)

            # 拿到概率最大的那个类别的ID
            pred_class_id = torch.argmax(probs, dim=-1).item()

        # 5. 输出结果
        print("-" * 30)
        print("处理结果：")
        print(f"1. 提取到的句向量形状: {sentence_embedding.shape} (可用于语义搜索)")
        # 注意：因为模型没训练，这里的预测是瞎猜的
        print(f"2. 预测意图类别ID: {pred_class_id}")
        print(f"3. 意图不确定性分数: {model.predict_uncertainty(input_ids).item():.5f}")


    if __name__ == "__main__":
        run_inference()