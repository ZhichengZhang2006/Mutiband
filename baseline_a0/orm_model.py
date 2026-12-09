"""ORM-UIE research prototype; input/output RGB code values (float, [0,1])."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from original_model import ConvBlock, MultibandEnhancer


def resize(x, size):
    if x.shape[-2:] == tuple(size):
        return x
    return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


def pad_grid(x, levels=2):
    m = max(8, 2 ** levels)
    h, w = x.shape[-2:]
    return F.pad(x, (0, (-w) % m, 0, (-h) % m), mode='replicate')


def haar_dwt(x):
    """Orthonormal 2D Haar; detail order: x, y, xy; even H,W."""
    a, b = x[..., 0::2, 0::2], x[..., 0::2, 1::2]
    c, d = x[..., 1::2, 0::2], x[..., 1::2, 1::2]
    return (a+b+c+d)*0.5, ((a-b+c-d)*0.5,
                            (a+b-c-d)*0.5, (a-b-c+d)*0.5)


def haar_idwt(low, details):
    x, y, xy = details
    a = (low+x+y+xy)*0.5
    b = (low-x+y-xy)*0.5
    c = (low+x-y-xy)*0.5
    d = (low-x-y+xy)*0.5
    # Channel-major packing matches pixel_shuffle's 2x2 layout.
    return F.pixel_shuffle(torch.stack((a,b,c,d), dim=2).flatten(1,2), 2)


def decompose(x, kind, levels=2):
    if kind == 'pool':
        prev, bands = x, []
        for stride in (2,4,8):
            low = resize(F.avg_pool2d(x, stride), x.shape[-2:])
            bands.append(prev-low)
            prev = low
        return prev, bands
    if kind != 'haar':
        raise ValueError(kind)
    low, bands = x, []
    for _ in range(levels):
        low, details = haar_dwt(low)
        bands.extend(details)
    return low, bands


def reconstruct(low, bands, kind, levels=2):
    if kind == 'pool':
        return low + sum(bands)
    for j in reversed(range(levels)):
        low = haar_idwt(low, bands[3*j:3*j+3])
    return low


def structured_wiener(x, s, u, noise, eps=1e-7):
    """S=diag(s)+uu^T; noise=diag(noise). All tensors Bx3xhxw, FP32.
    Computes S(S+diag(noise)+eps*I)^-1 (x-mu)+mu without matrix inverse.
    """
    mu = F.avg_pool2d(F.pad(x, (1,1,1,1), mode='replicate'), 3, stride=1)
    z = x - mu
    a = s + noise + eps
    z_a = z/a
    u_a = u/a
    w = z_a - u_a * ((u*z_a).sum(1,keepdim=True) /
                     (1+(u*u_a).sum(1,keepdim=True)))
    # S*w = z - (diag(noise)+eps*I)*w.
    return x - (noise+eps)*w


class ORMUIE(nn.Module):
    """A1/A2: free cross-channel matrices; A3/A4: structured statistics.
    A1_raw is an optional exact affine-only bridge to the archived model.
    """
    def __init__(self, kind='pool', operator='free', width=64, levels=2,
                 gmax=4., hmax=2., couple=True, rank1=True, raw_bands=False,
                 gate=False):
        super().__init__()
        if kind not in ('pool','haar') or operator not in ('free','stat'):
            raise ValueError('unknown configuration')
        if width % 4 or levels not in (1,2,3) or min(gmax,hmax)<1:
            raise ValueError('invalid width/levels/gain range')
        if raw_bands and (kind!='pool' or operator!='free'):
            raise ValueError('raw_bands is only the affine-only pool control')
        if gate and operator!='stat':
            raise ValueError('gate needs statistical operator')
        self.kind, self.operator, self.levels = kind, operator, levels
        self.gmax, self.hmax = gmax,hmax
        self.couple, self.rank1 = couple,rank1
        self.raw_bands, self.gate = raw_bands,gate
        self.n_bands = 3 if kind=='pool' else 3*levels
        self.block = 9 if operator=='free' else 12+int(gate)
        # Same module names and initialization order as archived backbone.
        self.stem = nn.Conv2d(51,width,3,padding=1)
        self.local = nn.Sequential(ConvBlock(width),ConvBlock(width,2),ConvBlock(width))
        self.down = nn.Conv2d(width,width,3,stride=2,padding=1)
        self.context = nn.Sequential(ConvBlock(width),ConvBlock(width,2),
                                     ConvBlock(width,4),ConvBlock(width))
        self.summary = nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(width,width,1),nn.SiLU())
        self.head = nn.Sequential(nn.Conv2d(2*width,width,1),nn.SiLU(),nn.Conv2d(width,51,1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.head[-1] = nn.Conv2d(width,6+self.n_bands*self.block,1)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def predict(self, image):
        packed = F.pixel_unshuffle(image,4)
        scene = packed.unflatten(1,(3,16)).mean(2).mean((-2,-1),keepdim=True)
        scene = scene.expand(-1,-1,*packed.shape[-2:])
        local = self.local(self.stem(torch.cat((2*packed-1,2*scene-1),dim=1)))
        context = self.context(self.down(local))
        context = context+self.summary(context)
        return self.head(torch.cat((local,resize(context,local.shape[-2:])),dim=1))

    def forward(self, image, return_aux=False, predictor_side=None):
        """predictor_side=None: archived-scale protocol; 256: native-resolution experiment.
        Do NOT assume native-resolution mode matches the training distribution.
        """
        h,w = image.shape[-2:]
        raw = pad_grid(image.float(),self.levels)
        if predictor_side is None:
            thumb = raw
        else:
            if predictor_side < 8 or predictor_side % 8:
                raise ValueError('predictor_side must be >=8 and divisible by 8')
            # Preserve aspect ratio, then pad to multiples of 8.
            scale = min(1.,predictor_side/max(h,w))
            th,tw = max(1,round(h*scale)),max(1,round(w*scale))
            thumb = resize(image.float(),(th,tw))
            thumb = pad_grid(thumb,self.levels)
        coarse = self.predict(thumb)
        # Explicitly leave AMP for gain, statistics, reconstruction.
        with torch.autocast(device_type=image.device.type,enabled=False):
            coarse = coarse.float()
            grids = {}
            def up(p, size):
                if predictor_side is None:
                    return resize(p,size)
                # Sample one coefficient block at a time. Map unpadded native
                # pixel centers to the valid portion of the padded thumbnail.
                size = tuple(size)
                if size not in grids:
                    dh,dw = size
                    rh,rw = raw.shape[-2:]
                    ph,pw = thumb.shape[-2:]
                    yy = ((torch.arange(dh,device=p.device,dtype=p.dtype)+.5)
                          *rh/dh/h).clamp(max=1.-.5/th)*th/ph
                    xx = ((torch.arange(dw,device=p.device,dtype=p.dtype)+.5)
                          *rw/dw/w).clamp(max=1.-.5/tw)*tw/pw
                    gy,gx = torch.meshgrid(2*yy-1,2*xx-1,indexing='ij')
                    grids[size] = torch.stack((gx,gy),dim=-1)[None].expand(p.shape[0],-1,-1,-1)
                return F.grid_sample(p,grids[size],mode='bilinear',padding_mode='border',align_corners=False)
            g,o = up(coarse[:,:6],raw.shape[-2:]).chunk(2,dim=1)
            G = torch.exp(math.log(self.gmax)*g.tanh())
            Z = G*raw+o
            low,bands = decompose(raw if self.raw_bands else Z,self.kind,self.levels)
            blocks = coarse[:,6:].split(self.block,dim=1)
            out_bands, ns, aux_bands = [],[],[]
            for d,p in zip(bands,blocks):
                p = up(p,d.shape[-2:])
                if self.operator=='free':
                    a = 0.75*p.tanh().unflatten(1,(3,3))
                    v = d+(a*d[:,None]).sum(2)
                else:
                    ph,ps,pu,pn = p[:,:12].chunk(4,dim=1)
                    H = torch.exp(math.log(self.hmax)*ph.tanh())
                    # Effective variance in input-code-value wavelet units.
                    # Positive, bounded through log-space; initial s=1e-2, n=1e-5.
                    s = torch.exp((math.log(1e-2)+ps).clamp(-16.,2.))
                    n = torch.exp((math.log(1e-5)+pn).clamp(-16.,0.))
                    # Nonzero initial u prevents zero derivative of uu^T.
                    u = (0.005+0.1*pu.tanh()) if self.rank1 else torch.zeros_like(pu)
                    Gj = F.adaptive_avg_pool2d(G,d.shape[-2:])
                    noise = (H*Gj).square()*n if self.couple else n
                    v = structured_wiener(H*d,s,u,noise)
                    q = None
                    if self.gate:
                        q = p[:,12:13].sigmoid()
                        v0 = v
                        v = d+q*(v-d)
                    ns.append(n)
                    if return_aux and self.gate:
                        aux_bands.append((d,v0,q))
                out_bands.append(v)
            y = reconstruct(low,out_bands,self.kind,self.levels)
            if self.raw_bands:
                y = y+(Z-raw)
            y = y[...,:h,:w]
        if return_aux:
            return y, {'n':ns,'G':G,'gate':aux_bands}
        return y

    @torch.no_grad()
    def load_archived(self, state):
        """Optional warm start. Copies backbone; A1 pool/free also copies matrices.
        Only raw_bands=True guarantees matching archived output (up to rounding).
        Haar/stat heads are new. state is checkpoint['model'] or bare state_dict.
        """
        own = self.state_dict()
        for k,v in state.items():
            if k not in ('head.2.weight','head.2.bias'):
                if k not in own or own[k].shape!=v.shape:
                    raise ValueError(f'incompatible archived tensor: {k}')
                own[k].copy_(v)
        for name in ('weight','bias'):
            k='head.2.'+name
            own[k].zero_()
            own[k][3:6].copy_(state[k][:3]) # G starts at 1; O is old color residual.
            if self.kind=='pool' and self.operator=='free':
                own[k][6:].copy_(state[k][3:])
        self.load_state_dict(own,strict=True)

    @torch.no_grad()
    def load_stat_candidate(self, source):
        """Optional B6: initialize a gated model from an ungated stat model.
        Requires identical width/kind/levels/couple/rank1 and gain ranges.
        q starts close to 1, not exactly 1; retrain and validate gate separately.
        """
        if not self.gate or source.gate or source.operator!='stat':
            raise ValueError('requires gated target and ungated statistical source')
        for name in ('kind','levels','couple','rank1','gmax','hmax','n_bands'):
            if getattr(self,name)!=getattr(source,name):
                raise ValueError(f'configuration mismatch: {name}')
        src,own=source.state_dict(),self.state_dict()
        for k,v in src.items():
            if k not in ('head.2.weight','head.2.bias'):
                own[k].copy_(v)
        for name in ('weight','bias'):
            k='head.2.'+name
            own[k].zero_()
            own[k][:6].copy_(src[k][:6])
            for j in range(self.n_bands):
                a,b=6+13*j,6+12*j
                own[k][a:a+12].copy_(src[k][b:b+12])
                if name=='bias':
                    own[k][a+12]=4.
        self.load_state_dict(own,strict=True)


def build_model(variant, **kw):
    if variant=='A0':
        if kw:
            raise ValueError('A0 uses archived fixed settings')
        return MultibandEnhancer()
    configs = {'A1':('pool','free'), 'A1_raw':('pool','free'),
               'A2':('haar','free'), 'A3':('pool','stat'), 'A4':('haar','stat')}
    kind,op = configs[variant]
    return ORMUIE(kind=kind,operator=op,raw_bands=(variant=='A1_raw'),**kw)
