import sys
sys.path.insert(0, '/Users/apple/pyWork/pix2pix_hd/code')

import torch
from torch.utils.data import DataLoader
from dataset import WatermarkDataset
import settings

# 测试数据加载
print("Testing dataset loading...")
try:
    dataset = WatermarkDataset(root_directory=settings.TRAINING_DATA_DIRECTORY)
    print(f"Total images in dataset: {len(dataset)}")
    
    # 测试加载一张图片
    input_image, target_image = dataset[0]
    print(f"Input image shape: {input_image.shape}")
    print(f"Target image shape: {target_image.shape}")
    
    # 测试数据加载器
    loader = DataLoader(dataset, batch_size=settings.BATCH_SIZE, shuffle=True, num_workers=settings.NUM_WORKERS)
    batch = next(iter(loader))
    print(f"Batch input shape: {batch[0].shape}")
    print(f"Batch target shape: {batch[1].shape}")
    print("Data loading successful!")
except Exception as e:
    print(f"Error loading data: {str(e)}")
    import traceback
    traceback.print_exc()