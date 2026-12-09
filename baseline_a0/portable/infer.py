"""Run a frozen Multiband A0 checkpoint on one RGB image."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F

from original_model import MultibandEnhancer


DATASETS = ('UIEB', 'LSUI', 'UFO', 'EUVP-s', 'EUVP-d')


@torch.inference_mode()
def enhance(model, image, device, native=False):
    if not native:
        image = image.resize((256, 256), Image.Resampling.BILINEAR)
    pixels = np.array(image, dtype=np.uint8, copy=True)
    raw = torch.from_numpy(pixels).permute(2, 0, 1)[None].to(device).float().div_(255)
    height, width = raw.shape[-2:]
    padded_h = max(8, height + (-height) % 4)
    padded_w = max(8, width + (-width) % 4)
    padded = F.pad(raw, (0, padded_w - width, 0, padded_h - height), mode='replicate')
    prediction = model(padded)[0, :, :height, :width]
    if not bool(torch.isfinite(prediction).all()):
        raise ValueError('The model produced non-finite output pixels')
    values = prediction.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='Destination .png file')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--native', action='store_true', help='Preserve native image size')
    args = parser.parse_args()
    if args.output.suffix.lower() != '.png' or args.input.resolve() == args.output.resolve():
        parser.error('Choose a separate .png destination')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is not available; select --device cpu')
    device = args.device if args.device != 'auto' else ('cuda' if torch.cuda.is_available() else 'cpu')
    if device == 'cpu':
        torch.set_num_threads(min(4, torch.get_num_threads()))
    root = Path(__file__).resolve().parents[1]
    checkpoint_path = root / 'checkpoints' / f'{args.dataset}_A0_s42.pt'
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    config = checkpoint['config']
    if config['dataset'] != args.dataset or config['variant'] != 'A0' or config['seed'] != 42 or checkpoint['smoke']:
        raise ValueError(f'Unexpected A0 checkpoint contents: {checkpoint_path}')
    model = MultibandEnhancer()
    model.load_state_dict(checkpoint['model'], strict=True)
    model.to(device).eval()
    with Image.open(args.input) as source:
        image = ImageOps.exif_transpose(source).convert('RGB')
    output = enhance(model, image, device, args.native)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.save(args.output)
    print(f'{args.dataset} A0 | {device} | {output.width}×{output.height} | {args.output}')


if __name__ == '__main__':
    main()
