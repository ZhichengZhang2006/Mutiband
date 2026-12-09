"""Fixed floating RGB metrics. NR conventions are named explicitly."""
import numpy as np
from scipy import ndimage
from skimage.color import rgb2lab, deltaE_ciede2000
from skimage.metrics import structural_similarity


def paired_metrics(pred, target):
    mse = np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2)
    return {'psnr': float(-10 * np.log10(max(mse, 1e-12))),
            'ssim': float(structural_similarity(pred, target, data_range=1, channel_axis=-1,
                                                gaussian_weights=True, sigma=1.5,
                                                use_sample_covariance=False, win_size=11)),
            'deltae00': float(deltaE_ciede2000(rgb2lab(pred), rgb2lab(target)).mean())}


def nr_metrics(pred):
    lab = rgb2lab(pred)
    light, a, b = lab[..., 0]/100, lab[..., 1]/128, lab[..., 2]/128
    chroma = np.hypot(a, b)
    sat = chroma / np.sqrt(chroma**2 + light**2 + 1e-12)
    uciqe = 0.468 * chroma.std() + 0.2745 * np.diff(np.percentile(light, [1, 99]))[0] + 0.2576 * sat.mean()
    gray = np.rint((pred * [0.2126, 0.7152, 0.0722]).sum(-1)*255).astype(np.uint8)
    hist = np.bincount(gray.ravel(), minlength=256)/gray.size
    return {'uciqe_lab_unit_v1': float(uciqe), 'entropy': float(-(hist[hist>0]*np.log2(hist[hist>0])).sum()),
            'uiqm_block10_v1': uiqm(pred)}


def uiqm(pred):
    # Block-10 RGB implementation with Deep-SESR-style channel weights and extrema.
    image = pred.astype(np.float64)*255
    differences = [image[..., 0]-image[..., 1], image[..., :2].mean(-1)-image[..., 2]]
    means, variances = [], []
    for value in differences:
        flat = np.sort(value.ravel())
        mean = flat[int(np.ceil(len(flat)*0.1))+1:len(flat)-int(np.floor(len(flat)*0.1))].sum() / (len(flat)-np.ceil(len(flat)*0.1)-np.floor(len(flat)*0.1))
        means.append(mean)
        variances.append(np.mean((value-mean)**2))
    color = -0.0268*np.linalg.norm(means)+0.1586*np.sqrt(sum(variances))
    def extrema(value):
        h, w = value.shape[:2]
        blocks = value[:h//10*10, :w//10*10].reshape(h//10, 10, w//10, 10, -1)
        return blocks.max((1, 3, 4)), blocks.min((1, 3, 4))
    sharp = 0.
    for channel, weight in zip(image.transpose(2, 0, 1), (0.299, 0.587, 0.144)):
        edge = np.hypot(ndimage.sobel(channel, 0), ndimage.sobel(channel, 1))
        high, low = extrema(channel*edge*255/max(float(edge.max()), 1e-12))
        sharp += weight * 2 * np.where(low>0, np.log(np.maximum(high, 1e-12)/np.maximum(low, 1e-12)), 0).mean()
    high, low = extrema(image)
    ratio = (high-low)/np.maximum(high+low, 1e-12)
    contrast = -np.mean(ratio*np.log(np.maximum(ratio, 1e-12)))
    return float(0.0282*color + 0.2953*sharp + 3.5753*contrast)
