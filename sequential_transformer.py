
import torch
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer

import matplotlib.pyplot as plt

class CosSin_encoder(nn.Module):
    
    def __init__(self, embed_dim=768, device=None):
        super().__init__()

        self.embed_dim = embed_dim
        self.device = device

    def forward(self, x, value):  #, wave=True):
        emb = torch.zeros((x.shape[0], x.shape[1], self.embed_dim)).to(self.device)

        i_even = torch.arange(0,self.embed_dim,2).to(self.device)
        i_odd = torch.arange(1,self.embed_dim,2).to(self.device)

        emb[:, :, i_odd] = torch.sin(x/(value**((2*i_odd)/self.embed_dim))).squeeze()
        emb[:, :, i_even] = torch.cos(x/(value**((2*i_even)/self.embed_dim))).squeeze()

        return emb


class Linear_embedding(nn.Module):
    
    def __init__(self, n_modalities=5, embed_dim=768):
        super().__init__()
        self.proj = nn.Linear(in_features=n_modalities, out_features=embed_dim)

    def forward(self, x):
        return self.proj(x)
    

class SigmoidCrossAttention(nn.Module):
    
    def __init__(self, dim, n_heads=12, qkv_bias=True, attn_p=0., proj_p=0.):
        
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = self.head_dim ** -0.5
        
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, 2*dim, bias=qkv_bias)
                
        # self.attn_drop = nn.Dropout(attn_p)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_p)    
        
    def forward(self, feat_1, feat_2):
        
        batch_sz, n_patches, _ = feat_1.shape
                
        q = self.q(feat_1) # Linear layer on q
        q = q.reshape(batch_sz, n_patches, 1, self.n_heads, self.head_dim) # (batch_sz, n_pixels, 1, n_head, head_dim)
        q = q.permute(2,0,3,1,4)
        q = q[0]

        kv = self.kv(feat_2) # Linear layer on kv
        kv = kv.reshape(batch_sz, n_patches, 2, self.n_heads, self.head_dim) # (batch_sz, n_pixels, 3, n_head, head_dim)
        kv = kv.permute(2,0,3,1,4) # (3, batch_sz, n_heads, n_pixels, head_dim)
        k, v =  kv[0], kv[1]
        
        att = torch.matmul(q, k.transpose(-2,-1)) * self.scale # (batch_sz, n_heads, n_p, n_p)

        # Consider only the diagonal (optimization for the current time preocess to parallel the computations)
        mask = torch.eye(att.shape[-1]).to(att.device) # because I consider more elements of the sequence together
           
        # Sigmoid
        att = torch.sigmoid(att) # This does not change with optimization
        att = att * mask
        
        # Matmul self_att-v
        feat = torch.matmul(att, v) # (batch_sz, n_heads, n_p, head_dim)
        
        # ---------------------------------------------------------------------

        feat = feat.permute(0,2,1,3)
        feat = feat.flatten(2)
        feat = self.proj(feat)
        feat = self.proj_drop(feat)                       
         
        return feat


class MLP(nn.Module): # Multi Layer Perceptron
    def __init__(self, in_features, hidden_features, out_features, p=0.):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU() # TODO check
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(p)
    
    def forward(self, x):
        """
        x.shape() = (n_samples, n_patches + 1, in_features)
        """
        
        x = self.fc1(x) # (batch_sz, n_pixels, hidden_features)
        x = self.act(x) # (batch_sz, n_pixels, hidden_features)
        x = self.drop(x) # (batch_sz, n_pixels, hidden_features)
        x = self.fc2(x) # (batch_sz, n_pixels, hidden_features)
        x = self.act(x)
        x = self.drop(x) # (batch_sz, n_pixels, hidden_features)
        
        return x

class CurrentTime_mix(nn.Module):
    def __init__(self, dim, n_heads, mlp_ratio=4.0, qkv_bias=True, p=0., attn_p=0.):
        super().__init__()
        self.dim = dim
        self.attn = SigmoidCrossAttention(dim, n_heads=n_heads, qkv_bias=qkv_bias, attn_p=attn_p, proj_p=p)
        
        # current time
        self.norm1 = nn.LayerNorm(dim, eps=1e-06)
        self.norm2 = nn.LayerNorm(dim, eps=1e-06)
        
        hidden_features = int(dim * mlp_ratio)
        
        self.mlp_current_time = MLP(in_features=dim,
                                    hidden_features=hidden_features,
                                    out_features=dim,
                                    p=p)

    def forward(self, feat, time):

        # compute current_time
        feat_time = self.attn(time, feat) # TODO check this

        # Add & Norm
        feat_time = feat + feat_time
        feat_time = self.norm1(feat_time)
        
        # Feed Forward (MLP) + Add
        feat_time = feat_time + self.mlp_current_time(feat_time)
        feat_time = self.norm2(feat_time)
            
        return feat_time


class TimeBlock(nn.Module):
    
    def __init__(self, dim, n_heads, mlp_ratio=4.0, qkv_bias=True, p=0., attn_p=0.):
        super().__init__()
        self.dim = dim
        self.attn = SigmoidCrossAttention(dim, n_heads=n_heads, qkv_bias=qkv_bias, attn_p=attn_p, proj_p=p)
        
        # mix timelines
        self.norm1 = nn.LayerNorm(dim, eps=1e-06)
        self.norm2 = nn.LayerNorm(dim, eps=1e-06)
                
        hidden_features = int(dim * mlp_ratio)
        
        self.mlp_mix_timelines = MLP(in_features=dim,
                                     hidden_features=hidden_features,
                                     out_features=dim,
                                     p=p)        
    
    def forward(self, feat_time, previous_feat):
        feat_time = torch.unsqueeze(feat_time, dim=1)
        previous_feat = torch.unsqueeze(previous_feat, dim=1)

        # Second block to add the previous feat
        feat = self.attn(previous_feat, feat_time) # TODO invert?!?

        # Add & Norm
        feat = feat + feat_time
        feat = self.norm1(feat)
        
        # Feed Forward (MLP) + Add
        feat = feat + self.mlp_mix_timelines(feat)
        feat = self.norm2(feat)

        return feat

class SequenceTimeEncoder(nn.Module):
    
    def __init__(self, dim, n_heads, in_len=24, mlp_ratio=4.0, qkv_bias=True, p=0., attn_p=0.):
        super().__init__()
        
        # Blocks architecture
        self.currentTime_block = CurrentTime_mix(dim=dim,
                                                n_heads=n_heads,
                                                mlp_ratio=mlp_ratio,
                                                qkv_bias=True,
                                                p=0.2,
                                                attn_p=0.2)
        
        self.block = TimeBlock(dim=dim,
                                n_heads=n_heads,
                                mlp_ratio=mlp_ratio,
                                qkv_bias=True,
                                p=0.2,
                                attn_p=0.2)
                    
        # Initial feat
        initial_feat = torch.zeros(1, 1, dim)
        torch.nn.init.kaiming_normal_(initial_feat)
        self.register_buffer("initial_feat", initial_feat)

    def forward(self, token_emb, time_emb):

        token_time = self.currentTime_block(token_emb, time_emb)

        feat = self.initial_feat.repeat(token_emb.shape[0], 1, 1)
        for i in torch.arange(token_emb.shape[1]):
            feat = torch.cat((feat,
                              self.block(token_time[:,i], feat[:,-1])),
                              dim=1)
                              
        return feat[:, 1:] # TODO the same for time???
    

class PredictionBlock(nn.Module):
    
    def __init__(self, dim, n_heads, mlp_ratio=4.0, qkv_bias=True, p=0., attn_p=0.):
        super().__init__()
        self.dim = dim
        self.attn_sequence = SigmoidCrossAttention(dim, n_heads=n_heads, qkv_bias=qkv_bias, attn_p=attn_p, proj_p=p)
        
        self.norm = nn.LayerNorm(dim, eps=1e-06)
        self.norm_sequence = nn.LayerNorm(dim, eps=1e-06)
        self.norm_prediction = nn.LayerNorm(dim, eps=1e-06)

        hidden_features = int(dim * mlp_ratio)
        
        self.mlp_sequence = MLP(in_features=dim,
                      hidden_features=hidden_features,
                      out_features=dim,
                      p=p)

        self.mlp_prediction = MLP(in_features=dim,
                      hidden_features=hidden_features,
                      out_features=dim,
                      p=p)

    def forward(self, time, previous_feat):

        time = torch.unsqueeze(time, dim=1)
        previous_feat = torch.unsqueeze(previous_feat, dim=1)
        

        # Second block to add the previous feat
        sequence_next_att = self.attn_sequence(time, previous_feat) # TODO HERE the features are more important

        # Add & Norm
        sequence_next_att = sequence_next_att + previous_feat
        sequence_next_att = self.norm(sequence_next_att)
        
        # Feed Forward (MLP) + Add
        feat = sequence_next_att + self.mlp_sequence(sequence_next_att)
        feat = self.norm_sequence(feat)

        # Feed Forward (MLP) + Add
        pred = sequence_next_att + self.mlp_prediction(sequence_next_att)
        pred = self.norm_prediction(pred)
    
        return feat, pred

class SequenceTimeForcaster(nn.Module):
       
    def __init__(self, dim, n_heads, pred_len=6, mlp_ratio=4.0, qkv_bias=True, p=0., attn_p=0.):
        super().__init__()
        
        # Blocks architecture
        self.block = PredictionBlock(dim=dim,
                                    n_heads=n_heads,
                                    mlp_ratio=mlp_ratio,
                                    qkv_bias=True,
                                    p=p,
                                    attn_p=attn_p)
                        
    def forward(self, time_emb, initial_feat):

        feat = torch.unsqueeze(initial_feat, dim=1)
        pred = torch.unsqueeze(initial_feat, dim=1)
        for i in torch.arange(time_emb.shape[1]):
            current_feat, current_pred = self.block(time_emb[:, i], feat[:, -1])
            feat = torch.cat((feat,
                              current_feat),
                              dim=1)

            pred = torch.cat((pred,
                              current_pred),
                              dim=1)
                              
        return pred[:, 1:]

class Regressor(nn.Module):

    def __init__(self, in_dim, pred_dim, hid_dim=None, p=0.2):
        super().__init__()

        if hid_dim is not None:
            self.first_layer = nn.Sequential(
                nn.BatchNorm1d(pred_dim),
                nn.Linear(in_features=in_dim, out_features=hid_dim[0]),
                nn.ReLU(),
                nn.Dropout(p=p)
            )

            hid_layers = []
            for i in torch.arange(len(hid_dim)-1):
                hid_layers.append(nn.BatchNorm1d(pred_dim))
                hid_layers.append(nn.Linear(in_features=hid_dim[i], out_features=hid_dim[i+1]))
                hid_layers.append(nn.ReLU())
                hid_layers.append(nn.Dropout(p=p))

            self.hid_layers = nn.Sequential(*hid_layers)

            self.out_layer = nn.Sequential(
                nn.Linear(in_features=hid_dim[-1], out_features=1)
            )

        else:
            self.first_layer = None
            self.hid_layers = None
            self.out_layer = nn.Sequential(
                nn.Linear(in_features=in_dim, out_features=1)
            )

    def forward(self, x):
        if self.first_layer is not None:
            x = self.first_layer(x)
        
        if self.hid_layers is not None:
            x = self.hid_layers(x)

        x = self.out_layer(x)

        x = x.squeeze()

        if len(x.shape) == 1:
            x = x.unsqueeze(dim=0)

        return x
    
    
class Sequential_T(nn.Module):

    def __init__(self, n_modalities, in_len, pred_len, d_model=64, n_head=2, TSE_layers=1, TSF_layers=1, reg_hidden=[64, 32], dropout=0.2, d_hidden=None, device="cpu", fusion_mode='early'):
        super().__init__()

        self.device = device

        if d_hidden is None:
            d_hidden = d_model*2

        self.time_encoder = CosSin_encoder(embed_dim=d_model, device=device)

        # create embedding layers based on the fusion mode chosen
        self.fusion_mode = fusion_mode
        self.d_model = d_model
        if self.fusion_mode == 'early':
            self.embedding = Linear_embedding(n_modalities=n_modalities, embed_dim=d_model)
        elif self.fusion_mode == 'middle' or self.fusion_mode == 'advanced_middle':
            self.embedding = nn.ModuleList([Linear_embedding(n_modalities=1,
                                                            embed_dim=d_model) for _ in range(n_modalities)
                                            ])
            # self.projection = nn.Linear(in_features=d_model*n_modalities, out_features=d_model) # reproject the concatenated embedding to d_model
            self.projection = nn.Linear(in_features=n_modalities, out_features=1) # reproject the concatenated embedding to d_model

        # Transformer model
        if self.fusion_mode == 'advanced_middle':
            self.timeBlocks = nn.ModuleList([nn.ModuleList([SequenceTimeEncoder(dim=d_model,
                                                    n_heads=n_head,
                                                    in_len=in_len,
                                                    mlp_ratio=d_hidden//d_model,
                                                    qkv_bias=True,
                                                    p=dropout,
                                                    attn_p=dropout) for _ in range(TSE_layers)
                                                    ]) for _ in range(n_modalities)])
        else:
            self.timeBlocks = nn.ModuleList([SequenceTimeEncoder(dim=d_model,
                                                                n_heads=n_head,
                                                                in_len=in_len,
                                                                mlp_ratio=d_hidden//d_model,
                                                                qkv_bias=True,
                                                                p=dropout,
                                                                attn_p=dropout) for _ in range(TSE_layers)
                                                                ])
        
        self.predictionBlocks = nn.ModuleList([SequenceTimeForcaster(dim=d_model,
                                                                     pred_len=pred_len,
                                                                     n_heads=n_head,
                                                                     mlp_ratio=d_hidden//d_model,
                                                                     qkv_bias=True,
                                                                     p=dropout,
                                                                     attn_p=dropout) for _ in range(TSF_layers)
                                                                     ])

        # Predictor
        self.prediction_net = Regressor(in_dim=d_model, pred_dim=pred_len, hid_dim=reg_hidden, p=dropout)


    def forward(self, features, time, target_time):
        time_emb = self.time_encoder(time, value=0.05)
        target_time_emb = self.time_encoder(target_time, value=0.05)

        if self.fusion_mode == 'advanced_middle':
            # Features embedding
            modalities_emb = torch.zeros(features.shape[0], features.shape[1], 0, device=self.device)
            for feat_idx in range(features.shape[-1]):
                modalities_emb = torch.concat((modalities_emb, self.embedding[feat_idx](features[:,:,[feat_idx]])), dim=-1)

            modalities_emb = modalities_emb.reshape(modalities_emb.shape[0], modalities_emb.shape[1], features.shape[2], modalities_emb.shape[2]//features.shape[2])
            modalities_emb_aux = modalities_emb.clone()
            # Time modules
            for feat_idx in range(features.shape[-1]):
                for timeModule in self.timeBlocks[feat_idx]:
                    modalities_emb_aux[:,:,feat_idx] = timeModule(modalities_emb[:,:,feat_idx], time_emb)
            # modalities_emb = modalities_emb.transpose(-2,-1)
            token_emb = self.projection(modalities_emb_aux.transpose(-2,-1))[:,:,:,0]
        else:
            if self.fusion_mode == 'early':
                token_emb = self.embedding(features) # linear
            elif self.fusion_mode == 'middle':
                modalities_emb = torch.zeros(features.shape[0], features.shape[1], 0, device=self.device)
                for feat_idx in range(features.shape[-1]):
                    modalities_emb = torch.concat((modalities_emb, self.embedding[feat_idx](features[:,:,[feat_idx]])), dim=-1)
                modalities_emb = modalities_emb.reshape(modalities_emb.shape[0], modalities_emb.shape[1], features.shape[2], modalities_emb.shape[2]//features.shape[2]).transpose(-2,-1)
                token_emb = self.projection(modalities_emb).squeeze(-1)

            for timeModule in self.timeBlocks:
                token_emb = timeModule(token_emb, time_emb)

        # TODO check if extracted feat has correct shapes
        extracted_feat = torch.zeros(token_emb.shape[0], 0, token_emb.shape[2], device=self.device)
        extracted_feat = torch.concat((extracted_feat, torch.unsqueeze(token_emb[:,-1],dim=1)), dim=1)
        for predModule in self.predictionBlocks:
            extracted_feat = predModule(target_time_emb, extracted_feat[:,-1])

        pred = self.prediction_net(extracted_feat)

        return pred