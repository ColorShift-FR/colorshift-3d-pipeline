"""Inference-only DINOv2 for CFV. No Transformers import at runtime.

Architecture reference: Meta DINOv2 and Hugging Face Transformers Dinov2Model
(v4.57.1, Apache-2.0). Implements the patch embedding, interpolated positions,
pre-normalized attention and MLP residuals, and final layer normalization.
Uses the original safetensors weights, not a new or approximated model.
"""
import json
from types import SimpleNamespace
import torch
import torch.nn.functional as F

class DinoCPU:
    def __init__(self,config,weights):
        self.width=int(config['hidden_size'])
        self.heads=int(config['num_attention_heads'])
        self.layers=int(config['num_hidden_layers'])
        self.patch=int(config['patch_size'])
        self.side=int(config['image_size'])//self.patch
        self.eps=float(config['layer_norm_eps'])
        self.hidden=int(self.width*config['mlp_ratio'])
        d=self.width
        if d%self.heads or config.get('hidden_act')!='gelu' or config.get('use_swiglu_ffn') or config.get('qkv_bias') is not True:
            raise ValueError('Unsupported DINOv2 configuration')
        expected={'embeddings.cls_token':(1,1,d),
                  'embeddings.position_embeddings':(1,self.side**2+1,d),
                  'embeddings.patch_embeddings.projection.weight':(d,3,self.patch,self.patch),
                  'embeddings.patch_embeddings.projection.bias':(d,),
                  'layernorm.weight':(d,),'layernorm.bias':(d,)}
        for i in range(self.layers):
            p=f'encoder.layer.{i}.'
            for name in ('norm1','norm2','attention.attention.query','attention.attention.key','attention.attention.value','attention.output.dense','mlp.fc1','mlp.fc2'):
                a,b=(self.hidden,d) if name=='mlp.fc1' else (d,self.hidden) if name=='mlp.fc2' else (d,d)
                expected[p+name+'.weight']=(d,) if name.startswith('norm') else (a,b)
                expected[p+name+'.bias']=(a,)
            for name in ('layer_scale1','layer_scale2'):expected[p+name+'.lambda1']=(d,)
        # Mask token is never used at inference with unmasked RGB inputs.
        allowed=set(expected)|{'embeddings.mask_token'}
        if set(weights)-allowed or set(expected)-set(weights):
            raise ValueError('Unexpected DINOv2 tensor keys')
        if any(tuple(weights[k].shape)!=shape or weights[k].dtype!=torch.float32 for k,shape in expected.items()):
            raise ValueError('Unexpected DINOv2 tensor shape or dtype')
        self.w={k:weights[k].detach().cpu() for k in expected}
        pos=self.w['embeddings.position_embeddings']
        # All existing CFV preprocessing is exactly 224 x 224.
        if 224%self.patch:raise ValueError('Unsupported input patch size')
        n=224//self.patch
        if self.side!=n:
            spatial=pos[:,1:].reshape(1,self.side,self.side,d).permute(0,3,1,2)
            spatial=F.interpolate(spatial,size=(n,n),mode='bicubic',align_corners=False)
            pos=torch.cat((pos[:,:1],spatial.permute(0,2,3,1).reshape(1,n*n,d)),1)
        self.pos=pos

    def eval(self):return self

    @torch.inference_mode()
    def __call__(self,pixel_values):
        if pixel_values.ndim!=4 or tuple(pixel_values.shape[1:])!=(3,224,224) or pixel_values.device.type!='cpu':
            raise ValueError('DINOv2 CPU expects B x 3 x 224 x 224')
        w=self.w;d=self.width
        def linear(x,p):return F.linear(x,w[p+'.weight'],w[p+'.bias'])
        def norm(x,p):return F.layer_norm(x,(d,),w[p+'.weight'],w[p+'.bias'],self.eps)
        x=F.conv2d(pixel_values.float(),w['embeddings.patch_embeddings.projection.weight'],w['embeddings.patch_embeddings.projection.bias'],stride=self.patch)
        x=x.flatten(2).transpose(1,2)
        x=torch.cat((w['embeddings.cls_token'].expand(x.shape[0],-1,-1),x),1)+self.pos
        for i in range(self.layers):
            p=f'encoder.layer.{i}.'
            z=norm(x,p+'norm1')
            def project(name):
                return linear(z,p+'attention.attention.'+name).reshape(x.shape[0],x.shape[1],self.heads,d//self.heads).transpose(1,2)
            a=F.scaled_dot_product_attention(project('query'),project('key'),project('value'),dropout_p=0.)
            a=a.transpose(1,2).reshape(x.shape[0],x.shape[1],d)
            x=x+linear(a,p+'attention.output.dense')*w[p+'layer_scale1.lambda1']
            z=linear(F.gelu(linear(norm(x,p+'norm2'),p+'mlp.fc1')),p+'mlp.fc2')
            x=x+z*w[p+'layer_scale2.lambda1']
        return SimpleNamespace(last_hidden_state=norm(x,'layernorm'))

def load_dino_cpu(config_file,weight_file):
    from safetensors.torch import load_file
    config=json.loads(config_file.read_text(encoding='utf-8'))
    required={'model_type':'dinov2','hidden_size':384,'num_attention_heads':6,'num_hidden_layers':12,'image_size':518,'patch_size':14,'num_channels':3,'mlp_ratio':4,'layer_norm_eps':1e-6,'hidden_act':'gelu','qkv_bias':True,'use_swiglu_ffn':False}
    if any(config.get(k)!=v for k,v in required.items()):
        raise ValueError('Configuration DINOv2 Small inattendue')
    return DinoCPU(config,load_file(str(weight_file),device='cpu'))
