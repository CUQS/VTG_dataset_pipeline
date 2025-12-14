# modified from https://github.com/linjieli222/HERO_Video_Feature_Extractor/blob/main/slowfast/extract_feature/extract.py

import torch as th
import numpy as np
from utils.video_loader import VideoLoader
from torch.utils.data import DataLoader
import argparse
import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import time
from tqdm import tqdm
import jax
from videoprism import models as vp
from jax.extend import backend

print(f"JAX version:  {jax.__version__}")
print(f"JAX platform: {backend.get_backend().platform}")
print(f"JAX devices:  {jax.device_count()}")

# ================= Configuration Section =================
# models: 'videoprism_public_v1_base', 'videoprism_public_v1_large'
MODEL_NAME = 'videoprism_public_v1_base'
# Base: 768, Large: 1024
FEATURE_DIM = 768 if 'base' in MODEL_NAME else 1024
IMAGE_SIZE = 288


print(f"Loading {MODEL_NAME}...")
flax_model = vp.get_model(MODEL_NAME)
loaded_state = vp.load_pretrained_weights(MODEL_NAME)

# Define the JAX-jitted inference function
@jax.jit
def forward_fn(inputs):
    # The `apply` function returns (embeddings, aux_outputs)
    # `train=False` indicates evaluation mode
    return flax_model.apply(loaded_state, inputs, train=False)

def parse_args():
    parser = argparse.ArgumentParser(
        description='VideoPrism feature extractor')

    parser.add_argument(
        '--csv',
        type=str, default='video_test_output/csv/info.csv',
        help='input csv with video input path')
    parser.add_argument(
        '--batch_size', type=int, default=1, help='batch size (currently only supports 1)')
    parser.add_argument(
        '--chunk_size', type=int, default=64,
        help='number of frames to process in a single chunk')
    parser.add_argument(
        '--overwrite', action='store_true',
        help='allow overwrite output files')
    parser.add_argument(
        '--num_decoding_thread', type=int, default=0,
        help='Num parallel thread for video decoding')
    parser.add_argument(
        '--clip_len', type=int, default=2,
        help='decoding length of clip (in seconds)')
    
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    failed_log = open(args.csv.split(".csv")[0]+"_failed.txt", "w")
    
    dataset = VideoLoader(
        args.csv,
        framerate=1.0 / args.clip_len,
        size=IMAGE_SIZE,
        centercrop=True,
        overwrite=args.overwrite
    )
    n_dataset = len(dataset)
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_decoding_thread,
    )
    
    total_time = 0
    total_num_frames = 0
    video_chunk_size = args.chunk_size
    pbar = tqdm(total=n_dataset)
    
    for _, data in enumerate(loader):
        video = data['video']
        input_file = data['input']
        output_file = data['output']
        
        if isinstance(input_file, (list,)):
            input_file = input_file[0]
            output_file = output_file[0]
        
        output_file = output_file.replace('.npz', '.npy')
        if os.path.exists(output_file):
            pbar.update(1)
            continue

        # VideoLoader returns [T, H, W, C] (if rgb24)
        # DataLoader adds batch dim [1, T, H, W, C]
        if video.ndim == 5:
            video = video.squeeze(0)
            
        if video.ndim == 4: # [T, H, W, C]
            # Check if video is empty or failed (VideoLoader returns zeros(1) on fail, but here we check ndim)
            if video.shape[0] == 0:
                 failed_log.write(f'{input_file}, empty video.\n')
                 pbar.update(1)
                 continue

            # Process in chunks
            T, H, W, C = video.shape
            features_list = []
            
            # Convert to numpy
            video_np = video.numpy()
            video_np = video_np[np.newaxis, ...]  # Add batch dim
            
            start_time = time.time()
            
            # Run inference
            embeddings, _ = forward_fn(video_np)

            # Reshape
            # embeddings: [1, Time * Spatial, Dim]
            batch_size, total_tokens, dim = embeddings.shape
            spatial_tokens = total_tokens // T
            video_features = embeddings.reshape(batch_size, T, spatial_tokens, dim)
            
            # Temporal features: [1, T, 768]
            temporal_features = video_features.mean(axis=2)
            
            end_time = time.time()
            total_time += end_time - start_time
            
            all_features = temporal_features.squeeze(0) # [T, 768]
            
            total_num_frames = all_features.shape[0]
            
            dirname = os.path.dirname(output_file)
            if not os.path.exists(dirname):
                print(f"Output directory {dirname} does not exists" +
                        ", creating...")
                os.makedirs(dirname)
            try:
                np.save(output_file, all_features)
            except Exception as e:
                print(e)
                print(output_file)
                    
        elif os.path.isfile(output_file):
            print(f'Video {input_file} already processed.')
        elif not os.path.isfile(input_file):
            failed_log.write(f'{input_file}, does not exist.\n')
        else:
            failed_log.write(f'{input_file}, failed at ffprobe.\n')
        pbar.update(1)

    print(f"Model inference time: {total_time}")
