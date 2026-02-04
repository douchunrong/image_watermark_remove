"""
这个模块包含用于保存和加载模型检查点的工具函数。
它还包含一个函数，用于在训练过程中保存模型生成的示例结果图片。
每张图片都会在名称中包含当前的epoch编号，以展示该示例是在哪个epoch期间生成的。
"""
import smtplib
from email.message import EmailMessage
import os
import torch
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

import settings
import secret



########################################
#              Functions               #
########################################
def save_checkpoint(model: object, optimizer: object, filename: str) -> None:
    """保存训练过程中的模型检查点。
    
    参数:
        model (object): 正在训练的模型。
        optimizer (object): 模型训练过程中使用的优化器。
        filename (str): 模型检查点的保存路径和文件名。
    """
    # 确保目录存在
    directory = os.path.dirname(filename)
    if directory and not os.path.exists(directory):
        os.makedirs(directory)
    
    print(f"=> 正在保存模型检查点到: {filename}")
    checkpoint = {
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict()
    }
    print(f"检查点文件名为: {filename}")
    torch.save(checkpoint, filename)



def load_checkpoint(checkpoint_file: str,
                    model: object,
                    optimizer: object,
                    learning_rate: float
) -> None:
    """加载之前保存的模型检查点以继续训练。
    
    参数:
        checkpoint_file (str): 模型检查点文件的路径。
        model (object): 正在训练的模型。
        optimizer (object): 模型训练过程中使用的优化器。
        learning_rate (float): 模型训练时使用的初始学习率。
    """
    print("=> 正在加载模型检查点")
    checkpoint = torch.load(checkpoint_file, map_location=settings.DEVICE, weights_only=False)
    model.load_state_dict(checkpoint['state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    
    # 重置之前检查点的学习率
    for param_group in optimizer.param_groups:
        param_group['lr'] = learning_rate



def save_examples(generator: object,
                  val_loader: object,
                  epoch: int,
                  folder: str
) -> None:
    """在训练过程中保存模型生成的图片示例，包括输入图片、生成的图片和目标图片。
    
    参数:
        generator (object): 图片生成器模型。
        val_loader (object): 验证集数据加载器。
        epoch (int): 当前训练的epoch编号。
        folder (str): 示例图片的保存路径。
    """
    # 确保目录存在
    if not os.path.exists(folder):
        os.makedirs(folder)
    
    # 获取验证集数据
    val_data_iter = iter(val_loader)
    
    generator.eval()
    with torch.no_grad():
        # 加载一个batch的数据
        input_images, target_images = next(val_data_iter)
        
        # 取第一个示例
        input_image = input_images[0].unsqueeze(0).to(settings.DEVICE)
        target_image = target_images[0].unsqueeze(0).to(settings.DEVICE)
        
        # 模型推理
        output_tensor = generator(input_image)
        
        # 对模型输出进行反归一化
        output_tensor = output_tensor * 0.5 + 0.5  # 将张量从 [-1, 1] 标准化到 [0, 1]
        output_tensor = torch.clamp(output_tensor, 0, 1)  # 确保张量在 [0, 1] 范围内
        
        # 对输入和目标图像也进行反归一化
        input_image = input_image * 0.5 + 0.5
        target_image = target_image * 0.5 + 0.5
        
        # 将张量转换为PIL Image
        # 生成的图像
        output_tensor_np = output_tensor.squeeze(0).cpu().numpy()
        output_tensor_np = np.transpose(output_tensor_np, (1, 2, 0))  # 从 (C, H, W) 转换为 (H, W, C)
        output_tensor_np = (output_tensor_np * 255).astype(np.uint8)  # 转换为 0-255 范围
        generated_image = Image.fromarray(output_tensor_np)
        
        # 输入图像
        input_image_np = input_image.squeeze(0).cpu().numpy()
        input_image_np = np.transpose(input_image_np, (1, 2, 0))  # 从 (C, H, W) 转换为 (H, W, C)
        input_image_np = (input_image_np * 255).astype(np.uint8)  # 转换为 0-255 范围
        input_pil_image = Image.fromarray(input_image_np)
        
        # 目标图像
        target_image_np = target_image.squeeze(0).cpu().numpy()
        target_image_np = np.transpose(target_image_np, (1, 2, 0))  # 从 (C, H, W) 转换为 (H, W, C)
        target_image_np = (target_image_np * 255).astype(np.uint8)  # 转换为 0-255 范围
        target_pil_image = Image.fromarray(target_image_np)
        
        # 保存图片 - 使用更高的质量设置
        if settings.USE_DEFAULT_IMAGE_COMPRESSION:
            # 使用默认压缩
            input_pil_image.save(os.path.join(folder, f"input_image_{epoch}.png"), "PNG")
            generated_image.save(os.path.join(folder, f"generated_image_{epoch}.png"), "PNG")
            target_pil_image.save(os.path.join(folder, f"target_image_{epoch}.png"), "PNG")
        else:
            # 使用高质量设置
            input_pil_image.save(os.path.join(folder, f"input_image_{epoch}.png"), 
                                "PNG", 
                                quality=settings.IMAGE_QUALITY, 
                                optimize=True, 
                                compress_level=settings.PNG_COMPRESS_LEVEL)
            generated_image.save(os.path.join(folder, f"generated_image_{epoch}.png"), 
                                "PNG", 
                                quality=settings.IMAGE_QUALITY, 
                                optimize=True, 
                                compress_level=settings.PNG_COMPRESS_LEVEL)
            target_pil_image.save(os.path.join(folder, f"target_image_{epoch}.png"), 
                                "PNG", 
                                quality=settings.IMAGE_QUALITY, 
                                optimize=True, 
                                compress_level=settings.PNG_COMPRESS_LEVEL)
    
    generator.train()


def enhance_image(image: Image.Image) -> Image.Image:
    """
    增强图片的对比度、亮度和锐化，以提高背景文字的清晰度。
    
    参数:
        image (Image.Image): 输入的PIL图像对象。
    
    返回:
        Image.Image: 增强后的PIL图像对象。
    """
    if not settings.ENABLE_IMAGE_ENHANCE:
        return image
    
    # 增强对比度
    enhancer = ImageEnhance.Contrast(image)
    enhanced_image = enhancer.enhance(settings.CONTRAST_ENHANCE_RATIO)
    
    # 增强亮度
    enhancer = ImageEnhance.Brightness(enhanced_image)
    enhanced_image = enhancer.enhance(settings.BRIGHTNESS_ENHANCE_RATIO)
    
    # 锐化图片
    if settings.ENABLE_IMAGE_SHARPEN:
        enhanced_image = enhanced_image.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
    
    return enhanced_image


def restore_image(image: Image.Image, original: Image.Image) -> Image.Image:
    """
    将处理后的图片恢复到原始图片的亮度和对比度水平。
    
    参数:
        image (Image.Image): 处理后的PIL图像对象。
        original (Image.Image): 原始的PIL图像对象。
    
    返回:
        Image.Image: 恢复后的PIL图像对象。
    """
    if not settings.ENABLE_IMAGE_ENHANCE:
        return image
    
    # 计算原始图片和处理后图片的亮度差异
    original_array = np.array(original.convert('L'))
    processed_array = np.array(image.convert('L'))
    
    # 计算平均值
    original_mean = np.mean(original_array)
    processed_mean = np.mean(processed_array)
    
    # 计算对比度差异
    original_std = np.std(original_array)
    processed_std = np.std(processed_array)
    
    # 调整亮度
    enhancer = ImageEnhance.Brightness(image)
    restored_image = enhancer.enhance(original_mean / processed_mean if processed_mean != 0 else 1.0)
    
    # 调整对比度
    enhancer = ImageEnhance.Contrast(restored_image)
    restored_image = enhancer.enhance(original_std / processed_std if processed_std != 0 else 1.0)
    
    return restored_image


def send_text_alert(message: str, to: str):
    """发送手机短信提醒。
    
    参数:
        message (str): 短信消息内容。
        to (str): 接收短信的手机号和对应的短信网关地址。
    """
    
    # 配置短信消息
    msg = EmailMessage()
    msg.set_content(message)
    msg['to'] = to
    msg['from'] = secret.ALERT_EMAIL
    
    # 发送短信
    server = smtplib.SMTP("smtp.gmail.com", 587)
    server.starttls()
    server.login(secret.ALERT_EMAIL, secret.APP_PASSWORD)
    server.send_message(msg)
    server.quit()