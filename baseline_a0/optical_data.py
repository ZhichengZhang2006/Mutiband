"""Controlled, approximate underwater degradation; not a calibrated renderer."""
import torch
from torch.nn import functional as F
from orm_model import decompose, pad_grid


def srgb_to_linear(x):
    return torch.where(x<=0.04045,x/12.92,((x+0.055)/1.055).pow(2.4))


def linear_to_srgb(x):
    x=x.clamp(0,1)
    return torch.where(x<=0.0031308,12.92*x,1.055*x.clamp_min(1e-8).pow(1/2.4)-0.055)


def uniform(x, shape, lo, hi):
    return lo+(hi-lo)*torch.rand(shape,device=x.device,dtype=x.dtype)


@torch.no_grad()
def render_medium(target):
    """Independent effective direct/backscatter coefficients, smooth fields,
    mild blur, nonuniform lighting. Ranges are uncalibrated starting values.
    Noise is applied later in RGB code-value space, not sensor RAW.
    """
    t=target.float().clamp(0,1)
    b,_,h,w=t.shape
    shape=(b,3,1,1)
    depth=F.interpolate(uniform(t,(b,1,4,4),0.1,1.3),size=(h,w),mode='bilinear',align_corners=False)
    beta_d=torch.cat([uniform(t,(b,1,1,1),a,z) for a,z in ((.15,2.2),(.1,1.35),(.1,1.5))],dim=1)
    beta_b=uniform(t,shape,.1,1.8)
    td,tb=(-beta_d*depth).exp(),(-beta_b*depth).exp()
    bg=uniform(t,shape,.03,.5)
    illumination=F.interpolate(uniform(t,(b,1,3,3),.65,1.2),size=(h,w),mode='bilinear',align_corners=False)
    j=srgb_to_linear(t)*illumination
    direct=j*td
    smooth=F.avg_pool2d(F.pad(direct,(1,1,1,1),mode='reflect'),3,stride=1)
    blur=uniform(t,(b,1,1,1),0.,.5)
    return linear_to_srgb((1-blur)*direct+blur*smooth+bg*(1-tb))


@torch.no_grad()
def noise_law(clean):
    b=clean.shape[0]
    read=uniform(clean,(b,3,1,1),.002,.012)
    shot=uniform(clean,(b,3,1,1),.00002,.001)
    return read.square()+shot*clean.clamp(0,1)


@torch.no_grad()
def observe(clean,var):
    return (clean+torch.randn_like(clean)*var.sqrt()).clamp(0,1)


@torch.no_grad()
def noise_targets(a,b,kind,levels=2):
    """Independent paired observations, 1/2 E[(W(a)-W(b))^2].
    Smooth local sample estimator; same decomposition as model, before gain.
    Clipping means targets are effective observed variance, not RAW variance.
    """
    _, ds=decompose(pad_grid(a.float()-b.float(),levels),kind,levels)
    return [F.avg_pool2d(F.pad(.5*d.square(),(2,2,2,2),mode='replicate'),5,stride=1)
            for d in ds]


@torch.no_grad()
def synthetic_group(target, kind, levels=2, axis='noise'):
    """Returns 2B inputs, their common targets, and 2B variance labels per band.
    Labels use independent replicate noise, not the actual training realization.
    """
    c1=render_medium(target)
    v1=noise_law(c1)
    i1=observe(c1,v1)
    n1=noise_targets(observe(c1,v1),observe(c1,v1),kind,levels)
    if axis=='noise':
        i2=observe(c1,v1)
        n2=n1
    elif axis=='medium':
        c2=render_medium(target)
        v2=noise_law(c2)
        i2=observe(c2,v2)
        n2=noise_targets(observe(c2,v2),observe(c2,v2),kind,levels)
    else:
        raise ValueError(axis)
    return torch.cat((i1,i2)),torch.cat((target,target)),[torch.cat((a,b)) for a,b in zip(n1,n2)]
