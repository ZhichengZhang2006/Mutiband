"""Reference full-batch step; dataset loading and task adapters are project-specific."""
import torch
from torch.nn import functional as F
from orm_model import ORMUIE,build_model
from optical_data import synthetic_group
from objectives import GradientBalance,objective,gate_loss


def build_optimizer(model, epochs=64):
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-3)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=4e-5)
    return opt,sched


def train_step(model, optimizer, raw, target, balancer=None,
               syn_target=None, axis='noise', use_stat=False,
               simplified=False, amp=True, use_gate_loss=False, synthetic=None):
    """For A5/A6 use 6 real pairs + 1 reference -> 2 synthetic pairs.
    Pass the same pre-generated synthetic tuple to the no-stat control.
    raw/target must be aligned, RGB [0,1]; tensors already on device.
    A0 expects archived 256x256/divisible input. Scheduler steps once per epoch.
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)
    labels=None
    syn_idx=None
    if syn_target is not None and synthetic is not None:
        raise ValueError('choose syn_target or pre-generated synthetic, not both')
    if syn_target is not None or synthetic is not None:
        if not isinstance(model,ORMUIE):
            raise ValueError('synthetic helper expects a configurable ORMUIE model')
        a,b,n=(synthetic if synthetic is not None else
               synthetic_group(syn_target,model.kind,model.levels,axis))
        first=raw.shape[0]
        raw,target=torch.cat((raw,a)),torch.cat((target,b))
        syn_idx=slice(first,raw.shape[0])
        if use_stat:
            if model.operator!='stat':
                raise ValueError('stat requires structured model')
            labels=n
    elif use_stat:
        raise ValueError('stat supervision requires synthetic samples')
    dev=raw.device.type
    with torch.autocast(device_type=dev,dtype=torch.bfloat16,enabled=(amp and dev=='cuda')):
        if isinstance(model,ORMUIE):
            pred,aux=model(raw,return_aux=True)
        else:
            pred,aux=model(raw),None
    extras={}
    if use_gate_loss:
        if not isinstance(model,ORMUIE) or not model.gate:
            raise ValueError('gate must be enabled')
        extras['gate']=gate_loss(model,target,aux)
    loss,weights=objective(model,pred,target,raw,aux,labels,syn_idx,
                           balancer,simplified,extras)
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError('non-finite loss')
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
    optimizer.step()
    diagnostics = balancer.last_details if balancer is not None and hasattr(balancer, 'last_details') else {}
    return {'loss':float(loss.detach()),'grad_norm':float(grad),'weights':weights,
            'terms': diagnostics}


@torch.no_grad()
def psnr_sum_count(model,raw,target):
    model.eval()
    y=model(raw).float().clamp(0,1)
    mse=(y-target.float()).square().mean((1,2,3)).clamp_min(1e-12)
    return float((-10*mse.log10()).sum()),int(raw.shape[0])


def freeze_teacher(teacher):
    teacher.eval()
    teacher.requires_grad_(False)
    return teacher


def task_feature_loss(teacher,enhanced,reference):
    """Teacher adapter must return aligned differentiable tensor feature maps.
    Apply identical normalization before each teacher call in the adapter.
    No no_grad around enhanced! This is feature supervision, not detector loss.
    """
    with torch.no_grad():
        t=teacher(reference)
    y=teacher(enhanced.clamp(0,1))
    return F.l1_loss(y,t)


def detection_loss(detector, loss_adapter, enhanced, annotations):
    """loss_adapter(detector, image, annotations) returns scalar training loss.
    Must bypass NMS/inference-only code, keep detector params frozen and BN fixed.
    For frameworks requiring a training-mode head, implement that in adapter.
    """
    return loss_adapter(detector,enhanced.clamp(0,1),annotations)


def keypoint_score_loss(teacher, enhanced_a, enhanced_b, grid_a_to_b, valid):
    """Teacher returns pre-NMS dense score maps [B,1,h,w] (same convention).
    grid_a_to_b [B,h,w,2]: for each A score-map cell, sample location in B,
    normalized for align_corners=False. valid [B,1,h,w] excludes occlusion/outside.
    Teacher output on B is stop-gradient; paired reference supervision remains.
    """
    score_a=teacher(enhanced_a.clamp(0,1))
    with torch.no_grad():
        score_b=teacher(enhanced_b.clamp(0,1))
        score_warp=F.grid_sample(score_b,grid_a_to_b,mode='bilinear',
                                 padding_mode='zeros',align_corners=False)
    valid=valid.to(score_a)
    return ((score_a-score_warp).abs()*valid).sum()/valid.sum().clamp_min(1)
