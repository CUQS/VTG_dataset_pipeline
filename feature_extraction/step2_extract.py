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

# ================= 配置参数 =================
WINDOW_SIZE = 16       # video_chunk_size，通常对应模型训练时的帧数
STRIDE = 8             # 步长，建议设为 WINDOW_SIZE // 2 (即 50% 重叠)
# ===========================================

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
    
    total_num_frames = 0
    video_chunk_size = args.chunk_size
    pbar = tqdm(total=n_dataset)
    start_time = time.time()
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

            T, H, W, C = video_np.shape

            # 1. 初始化 Buffer (用于存储累加的特征) 和 Counter (用于存储每个帧被预测了几次)
            # 这样不仅能做滑动窗口，还能自动处理任意长度的视频
            feature_buffer = np.zeros((T, 768), dtype=np.float32)
            count_buffer = np.zeros((T, 1), dtype=np.float32)

            # 2. 开始滑动窗口循环
            # 我们遍历每一个窗口的起始位置
            num_windows = 0
            for start_idx in range(0, T, STRIDE):
                end_idx = start_idx + WINDOW_SIZE
                
                # --- 边界处理策略 ---
                # 如果当前窗口超过了视频总长度 T
                if end_idx > T:
                    # 策略 A: 丢弃最后不足的一个窗口 (不推荐，会丢失结尾)
                    # break 
                    
                    # 策略 B: "回拉" (推荐)
                    # 强制让最后一个窗口的结束点对齐 T，即区间变为 [T-WINDOW_SIZE, T]
                    # 这样保证最后几帧也能获得完整的上下文
                    if start_idx == 0: # 视频本身比 window_size 还短的特殊情况
                        break 
                    start_idx = T - WINDOW_SIZE
                    end_idx = T
                    
                    # 只有当回拉后的窗口还没被处理过时才处理 (避免死循环或重复计算)
                    # 简单的判断：如果这个特殊的窗口已经不是按步长走的了，手动处理完就 break
                    
                
                # 提取当前窗口的 frames
                # shape: [Window_Size, H, W, C]
                video_chunk = video_np[start_idx:end_idx]
                
                # 增加 Batch 维度 -> [1, Window_Size, H, W, C]
                video_chunk_batch = video_chunk[np.newaxis, ...]
                
                # --- Inference ---
                # output shape 假设是 [1, Window_Size * Spatial_Tokens, Dim]
                chunk_embeddings, _ = forward_fn(video_chunk_batch)
                
                # --- Reshape & Pooling ---
                # 关键步骤：先恢复时空结构，再做空间平均，减少内存占用
                # chunk_embeddings: [1, N_tokens, 768]
                batch_size, total_tokens, dim = chunk_embeddings.shape
                curr_window_len = end_idx - start_idx
                spatial_tokens = total_tokens // curr_window_len
                
                # Reshape -> [1, Window_Size, Spatial, Dim]
                feat_reshaped = chunk_embeddings.reshape(batch_size, curr_window_len, spatial_tokens, dim)
                
                # Spatial Mean -> [1, Window_Size, Dim]
                # 这里我们直接把空间维度消掉，只留时间维度
                feat_temporal = feat_reshaped.mean(axis=2)
                
                # Squeeze batch dim -> [Window_Size, Dim]
                feat_temporal = feat_temporal[0]
                
                # --- Accumulate (累加) ---
                # 将当前窗口的特征加到全局 buffer 的对应位置
                feature_buffer[start_idx:end_idx] += feat_temporal
                count_buffer[start_idx:end_idx] += 1
                
                num_windows += 1
                
                # 如果刚才执行的是"回拉"策略（处理结尾），说明已经到头了，强制结束
                if end_idx == T:
                    break

            # 3. Average (取平均)
            # 用累加的特征除以每个帧被预测的次数
            # 避免除以 0 (虽然理论上不会发生，除了视频长度 < window_size 的情况)
            count_buffer = np.maximum(count_buffer, 1.0) 
            all_features = feature_buffer / count_buffer
            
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

    end_time = time.time()
    total_time = end_time - start_time
    print(f"Model inference time: {total_time}")
