"""
这个模块包含使用去水印模型处理测试图片的代码。
"""
import os
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
import time
import albumentations as A
from albumentations.pytorch import ToTensorV2

import settings
from generator_model import Generator

def load_model():
    """加载预训练的生成器模型，并应用多种性能优化。"""
    # 启用性能优化
    torch.backends.cudnn.benchmark = True  # 启用cudnn自动优化
    torch.backends.cudnn.deterministic = False  # 关闭确定性，提高性能
    
    model = Generator(in_channels=3).to(settings.DEVICE)
    
    # 加载最新的模型检查点
    model_name = settings.MODEL_NAME
    checkpoint_path = os.path.join(settings.CHECKPOINT_DIRECTORY, model_name)
    if os.path.exists(checkpoint_path):
        # 在 PyTorch 2.6+ 版本中，weights_only=True 是默认值，但我们需要将其设为 False
        # 以正确加载检查点文件
        checkpoint = torch.load(checkpoint_path, map_location=settings.DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['state_dict'])
        model.eval()
        print(f"成功从检查点加载模型: {checkpoint_path}")
        
        # 暂时禁用JIT编译，避免尺寸不匹配问题
        # JIT编译需要固定输入尺寸，而我们的输入尺寸是动态的
    else:
        print(f"警告: 未在 {checkpoint_path} 找到模型检查点")
    
    return model

def remove_watermark(model: Generator, input_image_path: str, output_image_path: str) -> None:
    """使用预训练模型去除输入图片中的水印。
    
    参数:
        model: 预训练的生成器模型
        input_image_path: 带水印的输入图片路径
        output_image_path: 去除水印后的图片保存路径
    """
    # 加载并变换输入图片
    input_image = Image.open(input_image_path).convert('RGB')
    original_size = input_image.size  # (width, height)
    
    # 调整输入图片尺寸，使其与训练时的输入尺寸一致
    # 训练时输入是1024x1024，所以我们需要调整输入图片到这个尺寸
    train_size = (1024, 1024)
    input_image_resized = input_image.resize(train_size, Image.Resampling.LANCZOS)
    
    print(f"  原始尺寸: {original_size}, 处理尺寸: {train_size}")
    
    # 使用与训练相同的albumentations预处理方法
    resize_transform = A.Compose([
        A.Resize(width=train_size[0], height=train_size[1]),
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], max_pixel_value=255.0),
        ToTensorV2(),
    ])
    
    # 应用变换
    img_array = np.array(input_image_resized)
    transformed = resize_transform(image=img_array)
    input_tensor = transformed['image'].unsqueeze(0).to(settings.DEVICE)
    
    # 模型推理
    with torch.no_grad():
        model.eval()
        coarse_output, fine_output = model(input_tensor)
        output_tensor = fine_output
        
        # 对模型输出进行反归一化
        output_tensor = output_tensor * 0.5 + 0.5  # 将张量从 [-1, 1] 标准化到 [0, 1]
        output_tensor = torch.clamp(output_tensor, 0, 1)  # 确保张量在 [0, 1] 范围内
        
        # 检查是否有NaN值
        if torch.isnan(output_tensor).any():
            print("  警告: 输出张量中包含NaN值")
            # 替换NaN值为0
            output_tensor = torch.nan_to_num(output_tensor, nan=0.0)
        
        # 检查是否有Inf值
        if torch.isinf(output_tensor).any():
            print("  警告: 输出张量中包含Inf值")
            # 替换Inf值为1
            output_tensor = torch.nan_to_num(output_tensor, posinf=1.0, neginf=0.0)
        
        # 将张量转换为PIL Image
        output_tensor = output_tensor.squeeze(0).cpu().numpy()
        output_tensor = np.transpose(output_tensor, (1, 2, 0))  # 从 (C, H, W) 转换为 (H, W, C)
        
        # 检查numpy数组中是否有NaN值
        if np.isnan(output_tensor).any():
            print("  警告: numpy数组中包含NaN值")
            # 替换NaN值为0
            output_tensor = np.nan_to_num(output_tensor, nan=0.0)
        
        # 检查numpy数组中是否有Inf值
        if np.isinf(output_tensor).any():
            print("  警告: numpy数组中包含Inf值")
            # 替换Inf值为1
            output_tensor = np.nan_to_num(output_tensor, posinf=1.0, neginf=0.0)
        
        # 增强图像对比度
        output_tensor = output_tensor * 1.2  # 增加对比度
        output_tensor = np.clip(output_tensor, 0, 1)  # 确保值在0-1范围内
        
        output_tensor = (output_tensor * 255).astype(np.uint8)  # 转换为 0-255 范围
        
        # 检查最终数组是否全为0
        if output_tensor.min() == 0 and output_tensor.max() == 0:
            print("  警告: 最终数组全为0，可能是模型输出问题")
        else:
            print(f"  最终数组最小值: {output_tensor.min()}, 最大值: {output_tensor.max()}")
        
        # 调整输出图片尺寸，使其与原始尺寸一致
        output_image = Image.fromarray(output_tensor)
        output_image = output_image.resize(original_size, Image.Resampling.LANCZOS)
        
        # 使用处理后的完整图片作为最终输出
        final_output = output_image
        
        # 保存图片，使用最高质量的PNG格式
        if not settings.USE_DEFAULT_IMAGE_COMPRESSION:
            final_output.save(
                output_image_path, 
                format='PNG',
                quality=100,  # 强制使用最高质量
                optimize=False,  # 关闭优化以保持最佳质量
                compress_level=0,  # 最小压缩，保持最佳质量
            )
        else:
            final_output.save(output_image_path, quality=100)
            
        print(f"去水印后的图片已保存至: {output_image_path} (原始尺寸: {original_size})")

def test_batch(model: Generator, input_dir: str, output_dir: str, batch_size: int = 1) -> None:
    """批量处理输入目录中的所有测试图片，支持批处理以提高效率。
    
    参数:
        model: 预训练的生成器模型
        input_dir: 存放带水印测试图片的目录
        output_dir: 去水印后图片的保存目录
        batch_size: 批处理大小，默认为8
    """
    # 总计时开始
    total_start_time = time.time()
    
    # 如果输出目录不存在则创建
    os.makedirs(output_dir, exist_ok=True)
    
    # 收集所有图片路径
    image_files = []
    output_paths = []
    
    for idx, filename in enumerate(os.listdir(input_dir)):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            input_path = os.path.join(input_dir, filename)
            output_path = os.path.join(output_dir, filename)
            image_files.append(input_path)
            output_paths.append(output_path)
        if idx == 9:
            break
    
    if not image_files:
        print(f"在目录 {input_dir} 中未找到任何图片文件")
        return
    
    print(f"共发现 {len(image_files)} 张图片，开始批量处理，批大小: {batch_size}")
    
    # 批处理总时间统计
    total_loading_time = 0
    total_inference_time = 0
    total_postprocessing_time = 0
    
    # 分批处理图片
    for batch_start in range(0, len(image_files), batch_size):
        batch_files = image_files[batch_start:batch_start + batch_size]
        batch_output_paths = output_paths[batch_start:batch_start + batch_size]
        
        print(f"\n处理批次 {batch_start//batch_size + 1}/{(len(image_files) + batch_size - 1)//batch_size}: {len(batch_files)} 张图片")
        
        # 加载和预处理一批图片
        loading_start = time.time()
        
        input_images = []
        original_sizes = []
        
        # 训练时的标准尺寸
        train_size = (1024, 1024)
        
        # 第一步：加载所有图片并调整到训练尺寸
        for file_path in batch_files:
            # 加载图片
            input_image = Image.open(file_path).convert('RGB')
            original_size = input_image.size
            original_sizes.append(original_size)
            
            # 调整图片尺寸到训练时的尺寸
            input_image_resized = input_image.resize(train_size, Image.Resampling.LANCZOS)
            
            print(f"  原始尺寸: {original_size}, 处理尺寸: {train_size}")
            
            input_images.append(input_image_resized)
        
        # 使用训练尺寸作为统一尺寸
        batch_uniform_size = train_size
        
        # 第三步：使用统一尺寸预处理所有图片
        input_tensors = []
        for img in input_images:
            # 使用与训练相同的albumentations预处理方法
            # 首先调整到统一批次尺寸
            resize_transform = A.Compose([
                A.Resize(width=batch_uniform_size[0], height=batch_uniform_size[1]),
                A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], max_pixel_value=255.0),
                ToTensorV2(),
            ])
            
            # 应用变换
            img_array = np.array(img)
            transformed = resize_transform(image=img_array)
            input_tensor = transformed['image']
            input_tensors.append(input_tensor)
        
        loading_end = time.time()
        loading_time = loading_end - loading_start
        total_loading_time += loading_time
        print(f"  加载和预处理时间: {loading_time:.3f} 秒")
        
        # 执行模型推理
        inference_start = time.time()
        
        # 将列表转换为批次张量
        input_tensors = torch.stack(input_tensors).to(settings.DEVICE)
        
        # 模型批量推理 - 不使用半精度，避免数值不稳定
        with torch.no_grad():
            model.eval()
            # 直接使用单精度推理，避免半精度可能导致的数值不稳定
            coarse_outputs, fine_outputs = model(input_tensors)
            output_tensors = fine_outputs
        
        inference_end = time.time()
        inference_time = inference_end - inference_start
        total_inference_time += inference_time
        print(f"  模型推理时间: {inference_time:.3f} 秒")
        
        # 后处理和保存图片
        postprocessing_start = time.time()
        
        # 对模型输出进行反归一化
        output_tensors = output_tensors * 0.5 + 0.5  # 将张量从 [-1, 1] 标准化到 [0, 1]
        output_tensors = torch.clamp(output_tensors, 0, 1)  # 确保张量在 [0, 1] 范围内
        
        # 检查是否有NaN值
        if torch.isnan(output_tensors).any():
            print("  警告: 输出张量中包含NaN值")
            # 替换NaN值为0
            output_tensors = torch.nan_to_num(output_tensors, nan=0.0)
        
        # 检查是否有Inf值
        if torch.isinf(output_tensors).any():
            print("  警告: 输出张量中包含Inf值")
            # 替换Inf值为1
            output_tensors = torch.nan_to_num(output_tensors, posinf=1.0, neginf=0.0)
        
        # 将张量转换为PIL Image并保存
        for i, output_tensor in enumerate(output_tensors):
            # 处理单个张量
            output_np = output_tensor.cpu().numpy()
            output_np = np.transpose(output_np, (1, 2, 0))
            
            # 检查numpy数组中是否有NaN值
            if np.isnan(output_np).any():
                print("  警告: numpy数组中包含NaN值")
                # 替换NaN值为0
                output_np = np.nan_to_num(output_np, nan=0.0)
            
            # 检查numpy数组中是否有Inf值
            if np.isinf(output_np).any():
                print("  警告: numpy数组中包含Inf值")
                # 替换Inf值为1
                output_np = np.nan_to_num(output_np, posinf=1.0, neginf=0.0)
            
            # 增强图像对比度
            output_np = output_np * 1.2  # 增加对比度
            output_np = np.clip(output_np, 0, 1)  # 确保值在0-1范围内
            
            output_np = (output_np * 255).astype(np.uint8)  # 转换为 0-255 范围
            
            # 检查最终数组是否全为0
            if output_np.min() == 0 and output_np.max() == 0:
                print("  警告: 最终数组全为0，可能是模型输出问题")
            else:
                print(f"  最终数组最小值: {output_np.min()}, 最大值: {output_np.max()}")
            
            # 调整回原始尺寸并保存
            output_image = Image.fromarray(output_np)
            original_size = original_sizes[i]
            output_image = output_image.resize(original_size, Image.Resampling.LANCZOS)
            
            # 使用处理后的完整图片作为最终输出
            final_output = output_image
            
            if not settings.USE_DEFAULT_IMAGE_COMPRESSION:
                final_output.save(
                    batch_output_paths[i],
                    format='PNG',
                    quality=100,  # 强制使用最高质量
                    optimize=False,  # 关闭优化以保持最佳质量
                    compress_level=0,  # 最小压缩，保持最佳质量
                )
            else:
                final_output.save(batch_output_paths[i], quality=100)
        
        postprocessing_end = time.time()
        postprocessing_time = postprocessing_end - postprocessing_start
        total_postprocessing_time += postprocessing_time
        print(f"  后处理和保存时间: {postprocessing_time:.3f} 秒")
        
        print(f"已完成批次 {batch_start // batch_size + 1}/{(len(image_files) + batch_size - 1) // batch_size}")
    
    # 计算总时间
    total_end_time = time.time()
    total_time = total_end_time - total_start_time
    
    # 打印性能统计
    print(f"\n" + "="*50)
    print("性能统计")
    print("="*50)
    print(f"总处理时间: {total_time:.3f} 秒")
    print(f"平均每张图片处理时间: {total_time/len(image_files):.3f} 秒")
    print(f"\n时间分配:")
    print(f"  加载和预处理: {total_loading_time:.3f} 秒 ({total_loading_time/total_time*100:.2f}%)")
    print(f"  模型推理: {total_inference_time:.3f} 秒 ({total_inference_time/total_time*100:.2f}%)")
    print(f"  后处理和保存: {total_postprocessing_time:.3f} 秒 ({total_postprocessing_time/total_time*100:.2f}%)")
    print(f"="*50)
    
    print(f"所有图片处理完成，结果保存至: {output_dir}")

def main():
    """主函数，用于执行去水印测试任务。"""
    # 加载模型
    generator = load_model()
    
    # 使用示例图片进行测试
    test_input_dir = os.path.join(settings.BASE_DIRECTORY, 'data', 'watermarked_images', )
    test_output_dir = os.path.join(settings.BASE_DIRECTORY, 'data', 'test')
    
    if os.path.exists(test_input_dir):
        print(f"开始批量处理测试目录下的图片: {test_input_dir}")
        test_batch(generator, test_input_dir, test_output_dir)
    else:
        # 如果测试目录不存在，则使用评估样例
        print(f"未找到测试目录，使用评估样例进行测试。")
        
        # 使用第一张评估样例图片进行测试
        input_image_path = os.path.join(settings.BASE_DIRECTORY, 'evaluation', 'input_image_0.png')
        output_image_path = os.path.join(settings.BASE_DIRECTORY, 'evaluation', 'watermark_removed_0.png')
        
        if os.path.exists(input_image_path):
            remove_watermark(generator, input_image_path, output_image_path)
        else:
            print(f"未找到任何测试图片，请将测试图片放置到以下目录: {test_input_dir}")

if __name__ == "__main__":
    main()