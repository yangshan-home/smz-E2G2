import torch.nn as nn
import torch.nn.functional as F
from dgl.nn import GraphConv
import torch.nn as nn
import torch, math


class LayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-12):
        """Construct a layernorm module in the TF style (epsilon inside the square root).
        """
        super(LayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.weight * x + self.bias


class MultiHead_SelfAttention2(nn.Module):
    def __init__(self, input_size, hidden_size, num_attention_heads, hidden_dropout_prob):
        '''
        Args:
            dim: dimension for each time step
            num_head:num head for multi-head self-attention
        '''
        super().__init__()
        self.num_attention_heads = num_attention_heads
        self.attention_head_size = int(hidden_size / num_attention_heads)
        self.all_head_size = hidden_size

        self.query = nn.Linear(input_size, self.all_head_size)
        self.key = nn.Linear(input_size, self.all_head_size)
        self.value = nn.Linear(input_size, self.all_head_size)

        self.attn_dropout = nn.Dropout(hidden_dropout_prob)

        # Feed-forward projection and LayerNorm after self-attention.
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.LayerNorm = LayerNorm(hidden_size, eps=1e-12)
        self.out_dropout = nn.Dropout(hidden_dropout_prob)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, input_tensor):
        input_tensor = torch.unsqueeze(input_tensor, 0)
        mixed_query_layer = self.query(input_tensor)
        mixed_key_layer = self.key(input_tensor)
        mixed_value_layer = self.value(input_tensor)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        # Take the dot product between "query" and "key" to get the raw attention scores.
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))

        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        # Apply the attention mask is (precomputed for all layers in BertModel forward() function)
        # [batch_size heads seq_len seq_len] scores
        # [batch_size 1 1 seq_len]

        # attention_scores = attention_scores + attention_mask

        # Normalize the attention scores to probabilities.
        attention_probs = nn.Softmax(dim=-1)(attention_scores)

        # Fixme
        attention_probs = self.attn_dropout(attention_probs)
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        hidden_states = self.dense(context_layer)
        hidden_states = self.out_dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        hidden_states = torch.squeeze(hidden_states, 0)
        return hidden_states


class CRD(torch.nn.Module):
    def __init__(self, in_feats, out_feats, p):  # out_feats:64
        super(CRD, self).__init__()
        self.conv = GraphConv(in_feats, out_feats)
        self.p = p
        # Multi-head self-attention.
        self.attention = MultiHead_SelfAttention2(out_feats, out_feats, 4, 0.1)

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.conv.weight, gain=1.0)

    def forward(self, g, x):
        x = self.conv(g, x)
        x = self.attention(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.p, training=self.training)
        return x

    def get_weights(self):
        return [w for n, w in self.named_parameters() if 'bias' not in n]


class CLS(torch.nn.Module):
    def __init__(self, in_feat, out_feat):
        super(CLS, self).__init__()
        self.conv = GraphConv(in_feat, out_feat)
        self.attention = MultiHead_SelfAttention2(out_feat, out_feat, 1, 0.1)

    def reset_parameters(self):
        # self.conv.reset_parameters()
        nn.init.xavier_uniform_(self.conv.weight, gain=1.0)

    def forward(self, g, x):
        x = self.conv(g, x)
        x = self.attention(x)
        x = F.softmax(x, dim=1)
        return x

    def get_weights(self):
        return [w for n, w in self.named_parameters() if 'bias' not in n]


class ImprovGCN(torch.nn.Module):
    def __init__(self, in_feat, n_hid, n_out, drop_out):
        super(ImprovGCN, self).__init__()
        self.crd = CRD(in_feat, n_hid, drop_out)
        self.cls = CLS(n_hid, n_out)
        self.in_feat = in_feat

    def reset_parameters(self):
        self.crd.reset_parameters()
        self.cls.reset_parameters()

    def forward(self, g, x):
        x = self.crd(g, x)
        x = self.cls(g, x)
        return x

    def get_weights(self):
        return [w for n, w in self.named_parameters() if 'bias' not in n]
