# -*- coding: utf-8 -*-
"""
Inference Code for ITNet: Joint Image and Tensor-parameter Space Network for DTI Denoising

Created on 2026/12/11

@author: Haoyu Zhang

If you want to use this code, please cite following paper:

Haoyu Zhang et al.,
ITNet: Joint Image and Tensor-parameter Space Network for DTI Denoising

Email: Haoyu Zhang (zhanghaoyu@stu.xmu.edu.cn) CC: Xiaobo Qu (quxiaobo@xmu.edu.cn)
Homepage: http://csrc.xmu.edu.cn

Affiliations: Computational Sensing Group (CSG), Departments of Electronic Science, Xiamen University, Xiamen 361005, China
All rights are reserved by CSG. The software is used for research. Commercial usage is prohibited.


Example Data and Pretrained Weights

Place the HCP example data under `data/`.
- `example_slice1.npz` is the DWI example for Figure 6.
- `example_slice2.npz` contains the slices for Figures 7, 8, and 9.
  FA uses the first slice and the direction and Color FA maps use the second.
Download [`weights.zip`](https://github.com/Reverainy/ITNet/releases/tag/ITNet_1211/weights.zip) and extract into `weights/`.
Place `data/` and `weights/` in the same directory as `infer.py`.
```text
ITNet/
├── infer.py
├── data/
│   ├── example_slice1.npz
│   └── example_slice2.npz
└── weights/
```

Run `python infer.py` for both examples. Outputs go to `outputs/example1` and `outputs/example2`, respectively.
Use `--input` and `--output` to set paths.
For example, `python infer.py --input data/example_slice2.npz --output outputs/my_fa_run`.
Relative paths are resolved from the directory containing this script.
"""



import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from itnet.io import load_state, sha256, validate_input, write_json
from itnet.network_loader import load_networks
from itnet.numerics import fit, normalize, paper_angular_error, synth, tensor_maps
from itnet.preview import save_field_previews, save_previews

ROOT = Path(__file__).resolve().parent
DEFAULT_EXAMPLES = {
    Path('data/example_slice1.npz'): Path('outputs/example1'),
    Path('data/example_slice2.npz'): Path('outputs/example2'),
}
TENSOR_WEIGHT = 0.5
PREVIEW_DIRECTION = 5
CHANNELS = {'image': (7, 6), 'b0': (1, 1), 'tensor': (6, 6)}


def architectures(module):
    return {'image': module.srnet_ch6, 'b0': module.resDcnn, 'tensor': module.srnet_tensor}


def parse_slices(text, depth):
    if text == 'all':
        result = list(range(depth))
    elif ':' in text:
        first, stop = map(int, text.split(':'))
        if not 0 <= first < stop <= depth:
            raise ValueError(f'Invalid slice range {text} for a {depth}-slice volume')
        result = list(range(first, stop))
    else:
        result = list(map(int, text.split(',')))
    if not result or len(set(result)) != len(result) or min(result) < 0 or max(result) >= depth:
        raise ValueError(f'Invalid slice list {text} for a {depth}-slice volume')
    return result


def predict(model, data, slices, device, name, channels):
    prediction = np.empty((len(slices), channels, *data.shape[2:]), dtype=np.float64)
    with torch.no_grad():
        for i, z in enumerate(slices, start=1):
            plane = torch.from_numpy(np.ascontiguousarray(data[z:z+1]))
            prediction[i-1] = model(plane.to(device=device, dtype=torch.float32))[0].cpu().numpy()
            if i % 10 == 0 or i == len(slices):
                print(f'{name}: {i}/{len(slices)} slices', flush=True)
    return prediction.transpose(2, 3, 0, 1)


def run(input_path, weights_dir, out, device, slice_spec, threads):
    if threads < 1:
        raise ValueError('--threads must be positive')
    torch.set_num_threads(threads)
    device = torch.device(device)
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('Use --device cpu or --device cuda:N')
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Use --device cpu or activate the GPU environment.')
    if out.exists():
        raise FileExistsError(f'Output directory already exists: {out}')
    # Preserve the settings used for the archived HCP prediction.
    torch.backends.cudnn.enabled = False
    with np.load(input_path, allow_pickle=False) as archive:
        data = {name: archive[name] for name in ('image', 'mask', 'tensor', 'bval', 'bvec')}
        optional_fields = ('reference_tensor', 'reference_dwi', 'reference_fa', 'reference_v1',
                           'normalization', 'native_slices', 'preview_indices')
        for name in optional_fields:
            if name in archive:
                data[name] = archive[name]
    b, g = validate_input(data)
    depth = data['mask'].shape[2]
    slices = parse_slices(slice_spec, depth)
    print(f'INPUT: {input_path.resolve()} ({len(slices)} slice(s))', flush=True)
    middle = slices[len(slices) // 2]
    preview_slices = data.get('preview_indices', (middle, middle, middle))
    dwi_index, fa_index, direction_index = (
        slices.index(int(index)) if index in slices else len(slices) // 2 for index in preview_slices)
    native_slices = data.get('native_slices', np.arange(depth))
    network = load_networks()
    nets = architectures(network)

    start = perf_counter()
    mask_full = data['mask']
    normalization = data.get('normalization')
    image, mean, sd = normalize(data['image'] * mask_full[..., None], mask_full, normalization)
    tensor = (data['tensor'] * mask_full[..., None] * 1000).transpose(2, 3, 0, 1)
    mask = mask_full[:, :, slices]
    reference = data.get('reference_tensor')
    reference_dwi = data.get('reference_dwi')
    reference_fa = data.get('reference_fa')
    reference_v1 = data.get('reference_v1')
    data = None
    predictions, checksums = {}, {}
    for name, array in (('image', image), ('b0', image[:, 6:7]), ('tensor', tensor)):
        checkpoint = weights_dir / f'{name}.pth'
        model = nets[name](*CHANNELS[name])
        model.load_state_dict(load_state(checkpoint), strict=True)
        # BatchNorm uses each slice's spatial statistics in the archived procedure.
        model.to(device).train()
        predictions[name] = predict(model, array, slices, device, name, CHANNELS[name][1])
        checksums[name] = sha256(checkpoint)
        del model
    del array, image, mask_full
    denoised_dwi = (predictions.pop('image') * sd[:6] + mean[:6]) * mask[..., None]
    denoised_b0 = (predictions.pop('b0')[..., 0] * sd[6] + mean[6]) * mask
    denoised_tensor = (predictions.pop('tensor') / 1000) * mask[..., None]
    signal = ((1.0 - TENSOR_WEIGHT) * denoised_dwi
              + TENSOR_WEIGHT * synth(denoised_tensor, denoised_b0, b[:6], g[:6], mask))
    tensor, invalid = fit(signal, denoised_b0, b[:6], g[:6])
    tensor *= mask[..., None]
    fused = np.concatenate((signal, denoised_b0[..., None]), axis=-1)
    if not np.isfinite(fused).all() or not np.isfinite(tensor).all():
        raise ValueError('Inference produced nonfinite values')
    seconds = perf_counter() - start
    maps = tensor_maps(tensor, mask)
    if reference is not None:
        reference_maps = tensor_maps(reference[:, :, slices], mask)
        maps['fa_error'] = np.abs(maps['fa'] - reference_maps['fa'])
        maps['angular_error'] = paper_angular_error(
            maps['principal_eigenvector'], reference_maps['principal_eigenvector'])
    if reference_fa is not None:
        reference_fa = np.clip(reference_fa[:, :, slices], 0, 1)
        maps['fa_error'] = np.abs(maps['fa'] - reference_fa) * mask
    if reference_v1 is not None:
        maps['angular_error'] = paper_angular_error(
            maps['principal_eigenvector'], reference_v1[:, :, slices])

    out.mkdir(parents=True, exist_ok=False)
    prediction = out / 'prediction.npz'
    slice_indices = np.asarray(slices)
    np.savez_compressed(prediction, image=fused, tensor=tensor, mask=mask,
                        slices=slice_indices, bval=b, bvec=g)
    maps_file = out / 'tensor_maps.npz'
    np.savez_compressed(maps_file, mask=mask, slices=slice_indices, **maps)
    preview_slice = slices[dwi_index]
    preview_mask = mask[:, :, dwi_index].astype(bool)
    preview_dwi = signal[:, :, dwi_index, PREVIEW_DIRECTION]
    fields = {}
    if reference_dwi is not None:
        reference_plane = reference_dwi[:, :, preview_slice, PREVIEW_DIRECTION]
        fields['dwi_error'] = np.abs(preview_dwi - reference_plane) * preview_mask
    previews = save_previews(out, preview_dwi, fields, preview_mask, int(native_slices[preview_slice]))
    for index, names in ((fa_index, ('fa', 'fa_error')),
                         (direction_index, ('pseudocolor', 'color_fa', 'angular_error'))):
        fields = {name: maps[name][:, :, index] for name in names if name in maps}
        previews.update(save_field_previews(out, fields, mask[:, :, index].astype(bool),
                                            int(native_slices[slices[index]])))
    write_json(out / 'inference.json', {
        'network': 'bytecode' if Path(network.__file__).suffix == '.pyc' else 'public',
        'device': str(device), 'torch': str(torch.__version__), 'numpy': np.__version__,
        'elapsed_seconds': seconds, 'batch_size': 1, 'tensor_weight': TENSOR_WEIGHT,
        'preview_direction_index': PREVIEW_DIRECTION,
        **{f'{name}_preview': path.name for name, path in previews.items()},
        'normalization': 'paper_volume' if normalization is not None else 'input_volume',
        'input_sha256': sha256(input_path), 'weights_sha256': checksums,
        'nonfinite_log_ratios_set_to_zero_including_background': invalid,
        'tensor_order': ['Dxx', 'Dxy', 'Dxz', 'Dyy', 'Dyz', 'Dzz'],
        'tensor_units': 'mm^2/s',
        'diffusivity_units': 'mm^2/s',
        'color_fa_channels': ['x', 'y', 'z'],
    })
    print(f'PREDICTION: {prediction}', flush=True)
    print(f'TENSOR MAPS: {maps_file}', flush=True)
    for name, path in previews.items():
        print(f'{name.upper()} PNG: {path}', flush=True)
    return prediction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, nargs='+', default=tuple(DEFAULT_EXAMPLES),
                        help='One or more input NPZ paths relative to infer.py')
    parser.add_argument('--weights', type=Path, default=ROOT / 'weights',
                        help='Directory containing image.pth, b0.pth, and tensor.pth')
    parser.add_argument('--output', type=Path, nargs='+',
                        help='One output directory per input, relative to infer.py')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--slices', default='all',
                        help='Native zero-based half-open range, comma-separated list, or all')
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    inputs = [(ROOT / path).resolve() for path in args.input]
    default_outputs = {(ROOT / path).resolve(): folder for path, folder in DEFAULT_EXAMPLES.items()}
    output_paths = args.output or [default_outputs.get(path, Path('outputs') / path.stem)
                                   for path in inputs]
    outputs = [(ROOT / path).resolve() for path in output_paths]
    if len(inputs) != len(outputs) or len(set(outputs)) != len(outputs):
        parser.error('Provide one distinct output directory per input')
    for src, dst in zip(inputs, outputs):
        if not src.is_file():
            parser.error(f'Input NPZ does not exist: {src}')
        if dst.exists():
            parser.error(f'Output directory already exists: {dst}')
    for src, dst in zip(inputs, outputs):
        run(src, args.weights, dst, args.device, args.slices, args.threads)


if __name__ == '__main__':
    main()
