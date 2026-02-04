"""
测试生成器输出的简单脚本，用于检查生成的图像是否为黑白图像。
"""
import os
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image

import settings
from generator_model import Generator

def test_generator_output():
    """测试生成器输出"""
    # 加载模型
    model = Generator(in_channels=3).to(settings.DEVICE)
    
    # 加载最新的检查点
    checkpoint_path = settings.CHECKPOINT_GEN
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=settings.DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['state_dict'])
        model.eval()
        print(f"成功从检查点加载模型: {checkpoint_path}")
    else:
        # 尝试加载最新的epoch模型
        import glob
        checkpoint_files = glob.glob(os.path.join(settings.CHECKPOINT_DIRECTORY, 'gen_epoch_*.pth.tar'))
        if checkpoint_files:
            latest_checkpoint = max(checkpoint_files, key=os.path.getctime)
            checkpoint = torch.load(latest_checkpoint, map_location=settings.DEVICE, weights_only=False)
            model.load_state_dict(checkpoint['state_dict'])
            model.eval()
            print(f"成功从最新的epoch检查点加载模型: {latest_checkpoint}")
        else:
            print("没有找到模型检查点！")
            return
    
    # 加载测试图像
    test_image_path = '/Users/apple/pyWork/image_watermark_remover/data/train_data/img00001.png'
    if not os.path.exists(test_image_path):
        test_image_path = '/Users/apple/pyWork/image_watermark_remover/data/clean/img00000.png'
    
    input_image = Image.open(test_image_path).convert('RGB')
    original_size = input_image.size
    print(f"输入图像: 模式={input_image.mode}, 尺寸={original_size}")
    
    # 转换为模型输入格式
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    
    input_tensor = transform(input_image).unsqueeze(0).to(settings.DEVICE)
    print(f"输入张量形状: {input_tensor.shape}, 最小值: {input_tensor.min():.4f}, 最大值: {input_tensor.max():.4f}")
    
    # 模型推理
    with torch.no_grad():
        output_tensor = model(input_tensor)
    
    print(f"输出张量形状: {output_tensor.shape}, 最小值: {output_tensor.min():.4f}, 最大值: {output_tensor.max():.4f}")
    
    # 反归一化
    output_tensor = output_tensor * 0.5 + 0.5
    output_tensor = torch.clamp(output_tensor, 0, 1)
    print(f"反归一化后输出张量: 最小值: {output_tensor.min():.4f}, 最大值: {output_tensor.max():.4f}")
    
    # 转换为PIL图像
    output_array = output_tensor.squeeze(0).cpu().numpy()
    output_array = np.transpose(output_array, (1, 2, 0))
    output_array = (output_array * 255).astype(np.uint8)
    
    print(f"输出数组形状: {output_array.shape}, 最小值: {output_array.min()}, 最大值: {output_array.max()}")
    print(f"各通道平均值: R={output_array[:,:,0].mean():.1f}, G={output_array[:,:,1].mean():.1f}, B={output_array[:,:,2].mean():.1f}")
    
    # 检查是否为黑白图像（R=G=B）
    r_channel = output_array[:,:,0]
    g_channel = output_array[:,:,1]
    b_channel = output_array[:,:,2]
    
    is_grayscale = np.allclose(r_channel, g_channel) and np.allclose(g_channel, b_channel)
    print(f"图像是否为黑白图像: {is_grayscale}")
    
    # 保存图像
    output_image = Image.fromarray(output_array)
    output_image.save('/Users/apple/pyWork/image_watermark_remover/test_output.png')
    print("生成的图像已保存到: /Users/apple/pyWork/image_watermark_remover/test_output.png")

if __name__ == "__main__":
    test_generator_output()
