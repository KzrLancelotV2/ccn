"""Remove one corrected normalization moment, preserving the full transform estimate."""
import types
import torch

def moments(mt,vt,mp,vp,ms,vs,alpha,component):
 a=(vt.clamp_min(1e-8)/vp.clamp_min(1e-8)).sqrt();mc=mt+a*(ms-mp);vc=a.square()*vs
 m=(1-alpha)*ms+alpha*mc;v=(1-alpha)*vs+alpha*vc
 if component=='mean_correction_only':v=vs.expand_as(vt)
 elif component=='variance_correction_only':m=ms.expand_as(mt)
 elif component!='full':raise ValueError(component)
 return m,v

def forward(self,x):
 if self.component=='full' or self.mode!='ccn':return self.original_forward(x)
 B=self.group_size;G=len(x)//B;z=x.reshape(G,B,*x.shape[1:]);vt,mt=torch.var_mean(z,dim=(1,3,4),correction=0)
 ms=self.running_mean[None];vs=self.running_var[None];mp=self.prior@self.class_mean;vp=(self.prior@self.class_second-mp.square()).clamp_min(1e-8)
 m,v=moments(mt,vt,mp,vp,ms,vs,self.alpha,self.component)
 scale=self.weight[None]*torch.rsqrt(v.clamp_min(0)+self.eps);offset=self.bias[None]-m*scale
 return (z*scale[:,None,:,None,None]+offset[:,None,:,None,None]).reshape_as(x)

def patch(p):
 for layer in p.layers:
  layer.original_forward=layer.forward;layer.component='full';layer.forward=types.MethodType(forward,layer)

def choose(p,component):
 for layer in p.layers:layer.component=component

def use_stats(p,stats):
 for layer in p.layers:
  layer.class_mean=stats[layer.name]['mean'];layer.class_second=stats[layer.name]['second']
