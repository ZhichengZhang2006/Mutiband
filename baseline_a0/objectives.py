"""Minimal objectives and adaptive weighting on shared predictor gradients."""
import torch
from torch import nn
from torch.nn import functional as F
from original_loss import training_loss, local_ssim
from orm_model import decompose, pad_grid


def noise_stat_loss(pred_n, target_n, idx, floor=1e-7):
    if len(pred_n)!=len(target_n) or not pred_n:
        raise ValueError('noise-label layout must match the model')
    terms=[]
    for p,t in zip(pred_n,target_n):
        p=p[idx].float()
        t=t.detach().float()
        if p.shape!=t.shape:
            raise ValueError(f'noise shape {p.shape} != {t.shape}')
        # Robust relative error in variance, not in standard deviation.
        terms.append(F.smooth_l1_loss((p+floor).log(),(t+floor).log()))
    return torch.stack(terms).mean()


class GradientBalance(nn.Module):
    """Anchor reconstruction weight at 1; match EMA shared-gradient norms.
    Not GradNorm proper: no relative task-training-rate objective.
    Update only active losses; zero/unused gradients are skipped for that step.
    Clamps are stability safeguards, not optimal hyperparameter claims.
    """
    def __init__(self, names=('ssim','stat','det','key','gate'), beta=.9,
                 lower=.05, upper=20., eps=1e-12):
        super().__init__()
        self.names=tuple(names)
        self.beta,self.lower,self.upper,self.eps=beta,lower,upper,eps
        self.register_buffer('ema',torch.zeros(1+len(names)))
        self.register_buffer('seen',torch.zeros(1+len(names),dtype=torch.bool))

    def _norm(self, loss, shared):
        if not loss.requires_grad:
            return None
        g=torch.autograd.grad(loss,shared,retain_graph=True,allow_unused=True)
        q=[v.detach().float().square().sum() for v in g if v is not None]
        if not q:
            return None
        return torch.stack(q).sum().sqrt()

    @torch.no_grad()
    def _update(self,k,v):
        v=v.to(self.ema)
        if self.seen[k]:
            self.ema[k].lerp_(v,1-self.beta)
        else:
            self.ema[k].copy_(v)
            self.seen[k]=True

    def forward(self, anchor, extras, shared):
        self.last_details = {'anchor_loss': float(anchor.detach())}
        self.last_details.update({name + '_loss': float(value.detach()) for name, value in extras.items()})
        shared=tuple(p for p in shared if p.requires_grad)
        if not shared:
            raise ValueError('no shared trainable parameters')
        norm0=self._norm(anchor,shared)
        self.last_details['anchor_gradient_norm'] = float(norm0) if norm0 is not None else 0.
        # Do not update relative weights when the reference gradient is invalid.
        if norm0 is None or not bool(torch.isfinite(norm0) & (norm0>self.eps)):
            return anchor, {k:0. for k in extras}
        self._update(0,norm0)
        total=anchor
        weights={}
        for name,value in extras.items():
            k=1+self.names.index(name)
            norm=self._norm(value,shared)
            self.last_details[name + '_gradient_norm'] = float(norm) if norm is not None else 0.
            if norm is None or not bool(torch.isfinite(norm) & (norm>self.eps)):
                weights[name]=0.
                continue
            self._update(k,norm)
            weight=(self.ema[0]/self.ema[k].clamp_min(self.eps)).clamp(self.lower,self.upper).detach().clone()
            total=total+weight*value
            weights[name]=float(weight)
        return total,weights


def objective(model, prediction, target, raw, aux=None, labels=None,
              syn_idx=None, balancer=None, simplified=False, extra_tasks=None):
    """A0-A4: original loss. A5: original anchor+stat; A6: MSE+SSIM+stat."""
    pred,tgt,raw=prediction.float(),target.float(),raw.float()
    extras={}
    if simplified:
        anchor=F.mse_loss(pred,tgt) # no output clamp: penalize out-of-range values
        extras['ssim']=1-local_ssim(pred.clamp(0,1),tgt)
    else:
        anchor=training_loss(pred,tgt,raw)
    if labels is not None:
        if aux is None or syn_idx is None:
            raise ValueError('missing statistical supervision inputs')
        extras['stat']=noise_stat_loss(aux['n'],labels,syn_idx)
    if extra_tasks:
        extras.update(extra_tasks)
    if not extras:
        return anchor,{}
    if balancer is None:
        raise ValueError('adaptive balancer required for auxiliary losses')
    # The final shared projection *before* split output channels.
    return balancer(anchor,extras,model.head[0].parameters())


def gate_loss(model, target, aux, floor=1e-8):
    """Optional B6: detached squared-error line-segment interpolation target."""
    _, bands=decompose(pad_grid(target.float(),model.levels),model.kind,model.levels)
    terms=[]
    for (d,v,q),t in zip(aux['gate'],bands):
        with torch.no_grad():
            r=v.detach()-d.detach()
            denom=r.square().sum(1,keepdim=True)
            q_star=((r*(t-d.detach())).sum(1,keepdim=True)/(denom+floor)).clamp(0,1)
            valid=(denom>10*floor).float()
        terms.append(((q-q_star).abs()*valid).sum()/valid.sum().clamp_min(1))
    return torch.stack(terms).mean()
