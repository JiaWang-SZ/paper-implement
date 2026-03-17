from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _get_activation_fn(name: str):
    """根据字符串名称返回对应的激活函数实现。"""
    if name == "gelu":
        return F.gelu
    if name == "relu":
        return F.relu
    raise ValueError(f"Unsupported activation: {name}")


def _init_token_specific_weight(weight: torch.Tensor) -> None:
    """逐个 token 地初始化专属权重矩阵，保持与线性层常见的 Xavier 初始化一致。"""
    with torch.no_grad():
        for i in range(weight.size(0)):
            nn.init.xavier_uniform_(weight[i])


class SequenceTokenizer(nn.Module):
    """
    输入特征 [x1, x2, ..., xn] 表示一个行为的多路属性，最终映射到统一 d_model。
    """

    def __init__(self, d_model: int) -> None:
        """构造序列特征 tokenizer，将拼接后的行为特征投影到统一的 d_model 维度。"""
        super().__init__()
        self.proj = nn.LazyLinear(d_model)

    def forward(self, x: Sequence[torch.Tensor]) -> torch.Tensor:
        """
        将一个行为的多路特征在最后一维拼接，再映射成统一的 token 表示。

        参数:
            x: 一个张量序列，通常每个元素形状都是 [B, T, Din_i]。

        返回:
            形状为 [B, T, d_model] 的序列 token。
        """
        x = torch.cat(list(x), dim=-1)
        return self.proj(x)


class MultiBehaviorTokenizer(nn.Module):
    def __init__(self, d_model: int, n_behaviors: int) -> None:
        """构造多行为序列拼接器，并为不同行为之间准备可学习的分隔 token。"""
        super().__init__()
        if n_behaviors < 1:
            raise ValueError("n_behaviors must be at least 1")
        self.n_behaviors = n_behaviors
        self.seq = nn.Parameter(torch.empty(max(n_behaviors - 1, 0), d_model))
        if n_behaviors > 1:
            nn.init.xavier_uniform_(self.seq)

    def forward(self, x: Sequence[torch.Tensor]) -> torch.Tensor:
        """
        将多路行为序列按顺序拼接，并在相邻行为之间插入可学习的分隔符。

        参数:
            x: 长度为 n_behaviors 的张量序列，每个元素一般为 [B, T_i, d_model]。

        返回:
            拼接后的统一行为序列，形状为 [B, T_total, d_model]。
        """
        if len(x) != self.n_behaviors:
            raise ValueError(f"Expected {self.n_behaviors} behavior tensors, got {len(x)}")

        batch_size = x[0].size(0)
        out = x[0]
        for i in range(1, self.n_behaviors):
            sep = self.seq[i - 1].view(1, 1, -1).expand(batch_size, 1, -1)
            out = torch.cat([out, sep, x[i]], dim=1)
        return out


class AutoSplitTokenizer(nn.Module):
    def __init__(self, num_T: int, d_model: int) -> None:
        """构造 Auto-Split tokenizer，把非序列特征一次性投影后再切成多个 token。"""
        super().__init__()
        self.num_T = num_T
        self.d_model = d_model
        self.proj = nn.LazyLinear(num_T * d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        将输入特征投影到 num_T * d_model，再 reshape 成多个 token。

        参数:
            x: 形状为 [B, Din] 的非序列特征。

        返回:
            形状为 [B, num_T, d_model] 的 token 序列。
        """
        x = self.proj(x)
        return x.view(x.size(0), self.num_T, self.d_model)


class GroupWiseTokenizer(nn.Module):
    def __init__(self, num_T: int, d_model: int) -> None:
        """构造 Group-Wise tokenizer，为每个特征分组准备一个独立的投影层。"""
        super().__init__()
        self.num_T = num_T
        self.proj = nn.ModuleList([nn.LazyLinear(d_model) for _ in range(num_T)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        把输入特征按组切分，每组分别映射为一个 token，最后沿 token 维堆叠。

        参数:
            x: 形状为 [B, Din] 的输入特征，且 Din 必须能被 num_T 整除。

        返回:
            形状为 [B, num_T, d_model] 的分组 token。
        """
        if x.size(-1) % self.num_T != 0:
            raise ValueError("Input feature dimension must be divisible by num_T")
        parts = torch.chunk(x, self.num_T, dim=-1)
        tokens = [proj(part) for proj, part in zip(self.proj, parts)]
        return torch.stack(tokens, dim=1)


class RMSLayerNorm(nn.Module):
    def __init__(self, dim: int | None = None, epsilon: float = 1e-5) -> None:
        """构造 RMSNorm；如果 dim 未指定，则在首次前向时按输入最后一维懒初始化缩放参数。"""
        super().__init__()
        self.eps = epsilon
        if dim is None:
            self.register_parameter("scale", None)
        else:
            self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        对输入最后一维做 RMS 归一化，并乘上可学习的缩放参数。

        参数:
            x: 任意形状张量，默认对最后一维做归一化。

        返回:
            与输入同形状的归一化结果。
        """
        if self.scale is None:
            self.scale = nn.Parameter(torch.ones(x.size(-1), device=x.device, dtype=x.dtype))
        rms = torch.sqrt(torch.mean(x.pow(2), dim=-1, keepdim=True) + self.eps)
        return x / rms * self.scale


class MixedFFN(nn.Module):
    """
    尾部 min(LNS, T) 个 token 使用 token-specific FFN，其余 token 共享参数。
    """

    def __init__(self, d_model: int, d_ff: int, LNS: int, activation: str = "gelu") -> None:
        """构造混合 FFN，前部 token 共享参数，尾部最多 LNS 个 token 使用各自独立参数。"""
        super().__init__()
        self.LNS = LNS
        self.W1S = nn.Linear(d_model, d_ff)
        self.W2S = nn.Linear(d_ff, d_model)
        self.W1NS = nn.Parameter(torch.empty(LNS, d_model, d_ff))
        self.W2NS = nn.Parameter(torch.empty(LNS, d_ff, d_model))
        _init_token_specific_weight(self.W1NS)
        _init_token_specific_weight(self.W2NS)
        self.act = _get_activation_fn(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        对序列执行混合 FFN 变换。

        逻辑:
            1. 前面的共享部分走同一组两层前馈网络；
            2. 尾部 min(T, LNS) 个 token 走 token-specific 权重；
            3. 最后在 token 维拼回完整输出。

        参数:
            x: 形状为 [B, T, D] 的输入序列。

        返回:
            形状为 [B, T, D] 的输出序列。
        """
        T = x.size(1)
        t = min(T, self.LNS)
        s = T - t

        outputs = []
        if s > 0:
            yS = self.W2S(self.act(self.W1S(x[:, :s])))
            outputs.append(yS)

        if t > 0:
            xT = x[:, s:]
            W1 = self.W1NS[-t:]
            W2 = self.W2NS[-t:]
            h = self.act(torch.einsum("btd,tde->bte", xT, W1))
            yT = torch.einsum("btd,tde->bte", h, W2)
            outputs.append(yT)

        if not outputs:
            raise ValueError("Input sequence length must be positive")
        if len(outputs) == 1:
            return outputs[0]
        return torch.cat(outputs, dim=1)


class PyramidMixedCausalAttention(nn.Module):
    """
    Query 只来自尾部长度为 Lq 的 token，Key/Value 来自完整序列。
    尾部 min(L, LNS) 个 token 使用 token-specific Q/K/V，其余 token 共享参数。
    """

    def __init__(self, d_model: int, num_heads: int, LNS: int) -> None:
        """构造金字塔式混合因果注意力模块。"""
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")

        self.D = d_model
        self.H = num_heads
        self.dh = d_model // num_heads
        self.LNS = LNS

        self.WqS = nn.Linear(d_model, d_model, bias=False)
        self.WkS = nn.Linear(d_model, d_model, bias=False)
        self.WvS = nn.Linear(d_model, d_model, bias=False)

        self.WqNS = nn.Parameter(torch.empty(LNS, d_model, d_model))
        self.WkNS = nn.Parameter(torch.empty(LNS, d_model, d_model))
        self.WvNS = nn.Parameter(torch.empty(LNS, d_model, d_model))
        _init_token_specific_weight(self.WqNS)
        _init_token_specific_weight(self.WkNS)
        _init_token_specific_weight(self.WvNS)

        self.Wo = nn.Linear(d_model, d_model, bias=False)

    def _mh(self, x: torch.Tensor) -> torch.Tensor:
        """把 [B, T, D] 的张量切成多头形式 [B, H, T, Dh]，便于做注意力计算。"""
        b, t, _ = x.shape
        return x.view(b, t, self.H, self.dh).transpose(1, 2)

    def _unmh(self, x: torch.Tensor) -> torch.Tensor:
        """把多头输出 [B, H, T, Dh] 还原回 [B, T, D]。"""
        x = x.transpose(1, 2).contiguous()
        return x.view(x.size(0), x.size(1), self.D)

    def _project_tokens(
        self,
        xS: torch.Tensor,
        xT: torch.Tensor,
        shared_proj: nn.Linear,
        specific_weight: torch.Tensor,
    ) -> torch.Tensor:
        """
        对共享部分和 token-specific 部分分别做线性映射，再在 token 维拼接。

        参数:
            xS: 前部共享参数区域，形状 [B, S, D]。
            xT: 尾部专属参数区域，形状 [B, T_tail, D]。
            shared_proj: 共享线性层，用于前部 token。
            specific_weight: 专属权重表，形状 [LNS, D, D_out]。

        返回:
            拼接后的投影结果，形状 [B, S + T_tail, D_out]。
        """
        outputs = []
        if xS.size(1) > 0:
            outputs.append(shared_proj(xS))
        if xT.size(1) > 0:
            outputs.append(torch.einsum("btd,tde->bte", xT, specific_weight[-xT.size(1) :]))
        if len(outputs) == 1:
            return outputs[0]
        return torch.cat(outputs, dim=1)

    def forward(self, x: torch.Tensor, Lq: int) -> torch.Tensor:
        """
        执行金字塔式因果注意力。

        逻辑:
            1. 整个序列都参与 K/V；
            2. 只有尾部长度为 Lq 的 token 参与 Q，并得到更新；
            3. 注意力使用严格因果 mask，保证 query 只能看见自己以及过去位置。

        参数:
            x: 形状为 [B, L, D] 的输入序列。
            Lq: 当前层需要保留并更新的尾部 token 数量。

        返回:
            只包含尾部 query 输出的张量，形状为 [B, Lq, D]。
        """
        L = x.size(1)
        if Lq <= 0 or Lq > L:
            raise ValueError(f"Lq must be in [1, {L}], got {Lq}")

        t = min(L, self.LNS)
        s = L - t

        xS = x[:, :s]
        xT = x[:, s:]

        Q = self._project_tokens(xS, xT, self.WqS, self.WqNS)
        K = self._project_tokens(xS, xT, self.WkS, self.WkNS)
        V = self._project_tokens(xS, xT, self.WvS, self.WvNS)

        Q = Q[:, -Lq:]

        Qh = self._mh(Q)
        Kh = self._mh(K)
        Vh = self._mh(V)

        logits = torch.matmul(Qh, Kh.transpose(-2, -1)) * (self.dh ** -0.5)

        q_idx = torch.arange(L - Lq, L, device=x.device).unsqueeze(1)
        k_idx = torch.arange(L, device=x.device).unsqueeze(0)
        causal_mask = k_idx > q_idx
        logits = logits.masked_fill(
            causal_mask.unsqueeze(0).unsqueeze(0),
            torch.finfo(logits.dtype).min,
        )

        attn = torch.softmax(logits, dim=-1)
        out = torch.matmul(attn, Vh)
        return self.Wo(self._unmh(out))


class OneTransBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, LNS: int, ln_eps: float = 1e-5) -> None:
        """构造一个 OneTrans 基础块，内部为 pre-norm + mixed attention + mixed FFN。"""
        super().__init__()
        self.ln1 = RMSLayerNorm(d_model, ln_eps)
        self.ln2 = RMSLayerNorm(d_model, ln_eps)
        self.mha = PyramidMixedCausalAttention(d_model, num_heads, LNS)
        self.ffn = MixedFFN(d_model, d_ff, LNS)

    def forward(self, x: torch.Tensor, Lq: int) -> torch.Tensor:
        """
        执行一个 OneTrans block。

        参数:
            x: 形状为 [B, L, D] 的输入。
            Lq: 当前 block 保留的尾部 token 数量。

        返回:
            形状为 [B, Lq, D] 的压缩后序列表示。
        """
        z = self.mha(self.ln1(x), Lq) + x[:, -Lq:]
        return self.ffn(self.ln2(z)) + z


class OneTrans(nn.Module):
    def __init__(
        self,
        LS: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        LNS: int,
        n_task: int,
    ) -> None:
        """
        构造 OneTrans 主模型。

        参数:
            LS: 序列侧 token 长度。
            d_model: 隐藏维度。
            num_heads: 注意力头数。
            d_ff: FFN 中间层维度。
            LNS: 非序列 token 数，同时也是最终保留的尾部长度。
            n_task: 任务数量，最终输出对应多个任务 head。
        """
        super().__init__()
        self.Lq_list = list(range(LS + LNS, LNS, -4))
        self.Lq_list.append(LNS)
        self.blocks = nn.ModuleList(
            [OneTransBlock(d_model, num_heads, d_ff, LNS=LNS) for _ in range(len(self.Lq_list))]
        )
        self.task_tower = nn.Linear(LNS, n_task)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        执行 OneTrans 主干网络。

        逻辑:
            1. 按照预先定义的 Lq_list 逐层压缩序列；
            2. 最终只保留 LNS 个尾部 token；
            3. 把 token 维映射到任务维，得到每个任务对应的表示。

        参数:
            x: 形状为 [B, LS + LNS, d_model] 的输入 token 序列。

        返回:
            形状为 [B, n_task, d_model] 的多任务输出表示。
        """
        h = x
        for block, Lq in zip(self.blocks, self.Lq_list):
            h = block(h, Lq)
        h = h.transpose(1, 2)
        h = self.task_tower(h)
        h = h.transpose(1, 2)
        return h


def test_onetrans() -> None:
    """构造一个最小可运行样例，验证模型前向传播的输出形状和参数规模。"""
    torch.manual_seed(0)

    B = 2
    LS, LNS = 4, 2
    D_MODEL = 32
    NUM_HEAD = 4
    D_FF = 64
    N_TASK = 2

    model = OneTrans(
        LS=LS,
        d_model=D_MODEL,
        num_heads=NUM_HEAD,
        d_ff=D_FF,
        LNS=LNS,
        n_task=N_TASK,
    )
    inputs = torch.randn(B, LS + LNS, D_MODEL)
    outputs = model(inputs)

    assert outputs.shape == (B, N_TASK, D_MODEL)
    print(model)
    print(f"Output shape: {tuple(outputs.shape)}")
    print(f"Parameter count: {sum(p.numel() for p in model.parameters())}")


if __name__ == "__main__":
    test_onetrans()
