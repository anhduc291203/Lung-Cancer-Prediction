import time
from tqdm import tqdm
import numpy as np
import pydicom as dicom
import os
from scipy import ndimage
import matplotlib.pyplot as plt
from pathlib import Path
from skimage import measure
from collections import defaultdict
from random import shuffle


# =========================
# Helpers
# =========================
def is_dcm_file(path):
    name, ext = os.path.splitext(path)
    if 'dcm' in ext.lower():
        return True
    if name.isdigit() and not ext:
        return True
    return False


# =========================
# Load DICOM
# =========================
def get_slice_z(s):
    if hasattr(s, "ImagePositionPatient"):
        return float(s.ImagePositionPatient[2])
    elif hasattr(s, "SliceLocation"):
        return float(s.SliceLocation)
    return 0


def load_scan(path):
    slices = []
    for scan in os.listdir(path):
        full_path = os.path.join(path, scan)
        if not os.path.isfile(full_path):
            continue
        if is_dcm_file(scan):
            try:
                slices.append(dicom.dcmread(full_path))
            except Exception:
                continue

    slices.sort(key=get_slice_z)

    if not slices:
        raise ValueError(f"{path}: No valid DICOM slices found.")

    # Fix slice thickness
    if not hasattr(slices[0], "SliceThickness") or not slices[0].SliceThickness:
        try:
            slice_thickness = abs(get_slice_z(slices[0]) - get_slice_z(slices[1]))
        except Exception:
            slice_thickness = 1.0

        for s in slices:
            s.SliceThickness = slice_thickness

    return slices


# =========================
# HU conversion
# =========================
def get_pixels_hu(slices):
    volume = np.stack([s.pixel_array for s in slices]).astype(np.int16)

    volume[volume == -2000] = 0

    for i in range(len(slices)):
        intercept = getattr(slices[i], "RescaleIntercept", 0)
        slope = getattr(slices[i], "RescaleSlope", 1)

        if slope != 1:
            volume[i] = slope * volume[i].astype(np.float32)

        volume[i] += np.int16(intercept)

    return volume.astype(np.int16)


# =========================
# Resample
# =========================
def resample(scan_hu, scan_file, new_spacing, verbose=False):
    spacing = np.array(
        [scan_file[0].SliceThickness] + list(scan_file[0].PixelSpacing),
        dtype=np.float32
    )

    if verbose:
        print("Spacing:", spacing)

    resize_factor = spacing / new_spacing
    new_shape = np.round(scan_hu.shape * resize_factor)
    real_resize_factor = new_shape / scan_hu.shape

    scan_hu = ndimage.zoom(scan_hu, real_resize_factor, mode='nearest')

    return scan_hu


# =========================
# Segmentation
# =========================
def largest_label_volume(im, bg=-1):
    vals, counts = np.unique(im, return_counts=True)
    vals = vals[vals != bg]
    counts = counts[vals != bg]

    if len(counts) > 0:
        return vals[np.argmax(counts)]
    return None


def segment_lung_mask(volume, fill_lung_structures=True):
    binary_volume = np.array(volume > -320, dtype=np.int8) + 1
    labels = measure.label(binary_volume)

    background_label = labels[0, 0, 0]
    binary_volume[labels == background_label] = 2

    if fill_lung_structures:
        for i in range(binary_volume.shape[0]):
            slice_ = binary_volume[i] - 1
            labeling = measure.label(slice_)
            l_max = largest_label_volume(labeling, bg=0)

            if l_max is not None:
                binary_volume[i][labeling != l_max] = 1

    binary_volume -= 1
    binary_volume = 1 - binary_volume

    labels = measure.label(binary_volume, background=0)
    l_max = largest_label_volume(labels, bg=0)

    if l_max is not None:
        binary_volume[labels != l_max] = 0

    return binary_volume


# =========================
# Bounding box
# =========================
def bbox2_3D(volume):
    r = np.any(volume, axis=(1, 2))
    c = np.any(volume, axis=(0, 2))
    z = np.any(volume, axis=(0, 1))

    rmin, rmax = np.where(r)[0][[0, -1]]
    cmin, cmax = np.where(c)[0][[0, -1]]
    zmin, zmax = np.where(z)[0][[0, -1]]

    return rmin, rmax, cmin, cmax, zmin, zmax


# =========================
# Main preprocess
# =========================
def preprocess(scan, errors_map, num_slices=224, crop_size=224,
               voxel_size=1.5, sample_volume=True, verbose=True):

    slices = load_scan(scan)

    if len(slices) < 50:
        errors_map['insufficient_slices'] += 1
        raise ValueError(f"{scan}: insufficient slices")

    scan_hu = get_pixels_hu(slices)

    resampled = resample(scan_hu, slices,
                         [voxel_size]*3, verbose=verbose)

    if resampled.shape[0] < 180:
        errors_map['small_z'] += 1
        raise ValueError(f"{scan}: small z dimension")

    lung_mask = segment_lung_mask(resampled)

    z_min, z_max, x_min, x_max, y_min, y_max = bbox2_3D(lung_mask)

    lung_center = np.array([z_min + z_max,
                            x_min + x_max,
                            y_min + y_max]) // 2

    context = np.array([num_slices, crop_size, crop_size])

    starts = np.maximum(0, lung_center - context // 2)
    ends = np.minimum(resampled.shape, lung_center + context // 2)

    volume = np.zeros(context)

    cropped = resampled[
        starts[0]:ends[0],
        starts[1]:ends[1],
        starts[2]:ends[2]
    ]

    volume[:cropped.shape[0],
           :cropped.shape[1],
           :cropped.shape[2]] = cropped

    if sample_volume:
        rgb = np.stack([volume]*3, axis=-1)
        sample = rgb[rgb.shape[0] // 2]
    else:
        sample = None

    return volume, sample


# =========================
# Walkers
# =========================
def walk_dicom_dirs(base_in):
    for root, _, files in os.walk(base_in):
        if len(files) >= 50:
            yield root


def walk_np_files(base_in):
    for path in Path(base_in).rglob("*.np*"):
        yield str(path)


# =========================
# Batch preprocess
# =========================
def preprocess_all(input_dir, overwrite=False):
    start = time.time()
    errors_map = defaultdict(int)

    base_out = str(Path(input_dir).with_name(
        Path(input_dir).name + "_preprocessed"
    ))

    scans = list(walk_dicom_dirs(input_dir))

    for scan_dir in tqdm(scans):
        try:
            rel = os.path.relpath(scan_dir, input_dir)
            out_path = os.path.join(base_out, rel)

            os.makedirs(os.path.dirname(out_path), exist_ok=True)

            if overwrite or not os.path.exists(out_path + ".npz"):
                vol, sample = preprocess(scan_dir, errors_map)

                if sample is not None:
                    plt.imshow(sample)
                    plt.savefig(out_path + ".png")

                np.savez_compressed(out_path + ".npz", data=vol)

        except Exception as e:
            print("ERROR:", e)

    print("\nDone")
    print("Errors:", dict(errors_map))
    print("Time per scan:", (time.time() - start)/len(scans))


# =========================
# Split dataset
# =========================
def split(positives, negatives, lists_dir, split_ratio=0.7):
    def collect(path, label):
        data = []
        for root, _, files in os.walk(path):
            for f in files:
                if f.endswith(".npz"):
                    data.append((os.path.join(root, f), label))
        return data

    pos = collect(positives, 1)
    neg = collect(negatives, 0)

    shuffle(pos)
    shuffle(neg)

    split_pos = int(len(pos) * split_ratio)
    split_neg = int(len(neg) * split_ratio)

    train = pos[:split_pos] + neg[:split_neg]
    val = pos[split_pos:] + neg[split_neg:]

    shuffle(train)
    shuffle(val)

    os.makedirs(lists_dir, exist_ok=True)

    with open(os.path.join(lists_dir, "train.list"), "w") as f:
        for p, l in train:
            f.write(f"{p} {l}\n")

    with open(os.path.join(lists_dir, "val.list"), "w") as f:
        for p, l in val:
            f.write(f"{p} {l}\n")