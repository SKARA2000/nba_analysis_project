import torch
from torch import nn

class TemporalEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, layers=1, dropout=.2):
        super().__init__()
        self.input_proj = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.)
        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x, mask):
        n,t,f = x.shape
        lengths = mask.sum(1)
        steps = torch.arange(t, device=x.device)[None,:]
        positions = (steps + t - lengths[:,None]).clamp(max=t-1)
        x = x.gather(1, positions[...,None].expand(-1,-1,f))
        x = x.masked_fill(~(steps < lengths[:,None])[...,None], 0.)
        out,_ = self.gru(self.input_proj(x))
        z = self.output_norm(out[torch.arange(n,device=x.device),(lengths-1).clamp(min=0)])
        return z.masked_fill((lengths==0)[:,None],0.)

class PlayerInteraction(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.candidate_proj = nn.Sequential(nn.Linear(d+1,d),nn.LayerNorm(d),nn.GELU())
        self.attention = nn.MultiheadAttention(d,4,batch_first=True)

    def forward(self, target, candidates, mask, recency):
        h = self.candidate_proj(torch.cat([candidates,recency[...,None]],-1)).masked_fill(~mask[...,None],0.)
        empty = ~mask.any(1)
        safe = mask.clone(); safe[empty,0] = True
        out,_ = self.attention(target[:,None],h,h,key_padding_mask=~safe,need_weights=False)
        return out[:,0].masked_fill(empty[:,None],0.)

class ShallowAttention(nn.Module):
    def __init__(self, seq_dim, static_dim, dropout=.2):
        super().__init__()
        d=32
        self.encoder=TemporalEncoder(seq_dim,d)
        self.own_interaction=PlayerInteraction(d)
        self.opp_interaction=PlayerInteraction(d)
        self.head=nn.Sequential(nn.Linear(static_dim+3*d,64),nn.GELU(),nn.Dropout(dropout),nn.Linear(64,32),nn.GELU(),nn.Dropout(dropout),nn.Linear(32,1))
        init_head(self.head)

    def forward(self,b):
        z=self.encoder(b['sequences'],b['sequence_mask']); target=z[b['target_lookup']]
        contexts=[getattr(self,side+'_interaction')(target,z[b[side+'_lookup']],b[side+'_mask'],b[side+'_recency']) for side in ('own','opp')]
        return b['ema']+self.head(torch.cat([b['static'],target,*contexts],-1)).squeeze(-1)

class DeepAttention(nn.Module):
    def __init__(self,seq_dim,static_dim,dropout=.2):
        super().__init__()
        d=64
        self.encoder=TemporalEncoder(seq_dim,d,layers=2,dropout=dropout)
        self.candidate_proj=nn.Sequential(nn.Linear(d+1,d),nn.LayerNorm(d),nn.GELU())
        self.side_embedding=nn.Embedding(3,d)
        layer=nn.TransformerEncoderLayer(d,4,dim_feedforward=128,dropout=dropout,activation='gelu',batch_first=True,norm_first=True)
        self.game_encoder=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        # Independently initialize cloned layers.
        for block in self.game_encoder.layers:
            for p in block.parameters():
                if p.ndim>1: nn.init.xavier_uniform_(p)
        self.output_norm=nn.LayerNorm(d)
        self.head=nn.Sequential(nn.Linear(static_dim+2*d,128),nn.GELU(),nn.Dropout(dropout),nn.Linear(128,64),nn.GELU(),nn.Dropout(dropout),nn.Linear(64,1))
        init_head(self.head)

    def forward(self,b):
        z=self.encoder(b['sequences'],b['sequence_mask']); target=z[b['target_lookup']]
        # Target is always a valid token. No roster order embeddings.
        tokens=[self.candidate_proj(torch.cat([target,b['target_recency'][:,None]],-1))[:,None]+self.side_embedding.weight[0]]
        masks=[torch.ones((len(target),1),dtype=torch.bool,device=target.device)]
        for i,side in enumerate(('own','opp'),1):
            h=self.candidate_proj(torch.cat([z[b[side+'_lookup']],b[side+'_recency'][...,None]],-1))+self.side_embedding.weight[i]
            tokens.append(h); masks.append(b[side+'_mask'])
        h=self.game_encoder(torch.cat(tokens,1),src_key_padding_mask=~torch.cat(masks,1))
        context=self.output_norm(h[:,0])
        return b['ema']+self.head(torch.cat([b['static'],target,context],-1)).squeeze(-1)

def init_head(head):
    nn.init.normal_(head[-1].weight,std=.001)
    nn.init.zeros_(head[-1].bias)

def build_model(name,seq_dim,static_dim,dropout=.2):
    return {'shallow':ShallowAttention,'deep':DeepAttention}[name](seq_dim,static_dim,dropout)
