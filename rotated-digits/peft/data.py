"""Official UCI partitions; original sample IDs are split before transformation."""
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import rotate
from sklearn.model_selection import train_test_split

URL = 'https://archive.ics.uci.edu/static/public/80/optical%2Brecognition%2Bof%2Bhandwritten%2Bdigits.zip'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / 'optdigits.zip'
    if not archive.exists():
        request = urllib.request.Request(URL, headers={'User-Agent': 'CSCI114-academic-project'})
        with urllib.request.urlopen(request, timeout=60) as response:
            content = response.read()
        # Validate before accepting a cached file. No arbitrary ZIP paths extracted.
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            for filename in ('optdigits.tra', 'optdigits.tes'):
                z.getinfo(filename)
        temporary = archive.with_suffix('.partial')
        temporary.write_bytes(content)
        temporary.replace(archive)
    with zipfile.ZipFile(archive) as z:
        arrays = [np.loadtxt(io.BytesIO(z.read(n)), delimiter=',', dtype=np.int64)
                  for n in ('optdigits.tra', 'optdigits.tes')]
    return arrays, {'url': URL, 'archive_sha256': digest(archive)}


def transform(x, angle):
    """Rotate each 8x8 image counterclockwise with bilinear, zero-filled sampling."""
    images = x.reshape(-1, 8, 8)
    return np.stack([rotate(im, angle=angle, reshape=False, order=1,
                            mode='constant', cval=0.0, prefilter=False)
                     for im in images]).reshape(-1, 64).astype(np.float32)


def prepare(directory, config):
    (train, test), manifest = download(directory)
    for array in (train, test):
        if array.shape[1] != 65 or not np.isfinite(array).all():
            raise ValueError('Unexpected dataset structure')
        if array[:, :64].min() < 0 or array[:, :64].max() > 16:
            raise ValueError('Invalid pixel values')
        if set(array[:, 64]) != set(range(10)):
            raise ValueError('Unexpected class labels')
    # Exact duplicate images cannot span partitions. Fail rather than silently leak.
    train_keys = [row[:64].tobytes() for row in train]
    test_keys = {row[:64].tobytes() for row in test}
    if set(train_keys) & test_keys:
        raise ValueError('Exact image overlap in official train/test partitions')
    if len(set(train_keys)) != len(train_keys):
        raise ValueError('Repeated training images require grouped splitting')
    tr, va = train_test_split(np.arange(len(train)), test_size=config['validation_fraction'],
                             stratify=train[:, 64], random_state=config['seed'])
    split_ids = {'train': tr.tolist(), 'validation': va.tolist(), 'test': list(range(len(test)))}
    domains = {'source': {}, 'target': {}}
    class_counts = {}
    for split, rows in [('train', train[tr]), ('validation', train[va]), ('test', test)]:
        x = rows[:, :64].astype(np.float32) / 16.0
        y = torch.tensor(rows[:, 64], dtype=torch.long)
        domains['source'][split] = (torch.from_numpy(x), y)
        domains['target'][split] = (torch.from_numpy(transform(x, config['rotation_degrees'])), y)
        class_counts[split] = np.bincount(y.numpy(), minlength=10).tolist()
    manifest.update({'official_training_count': len(train), 'official_test_count': len(test),
                     'split_ids': split_ids, 'class_counts': class_counts,
                     'split_id_namespaces': {'train': 'optdigits.tra', 'validation': 'optdigits.tra', 'test': 'optdigits.tes'},
                     'exact_image_overlap': 0, 'training_duplicate_images': 0,
                     'source_target_share_original_ids_within_split': True})
    return domains, manifest
