#!/usr/bin/env python3
"""
创建训练数据工具
生成原始图像并添加满屏斜向水印
"""

import argparse
import os
import random
from PIL import Image, ImageDraw, ImageFont
import numpy as np


def create_original_image(size=None) -> Image.Image:
    """创建原始图像，使用现有图片作为背景，保持原图尺寸"""
    import glob
    
    # 查找更多背景图片
    background_files = glob.glob('./data/original_images/*.png')
    
    if not background_files:
        # 如果没有找到图片，使用默认大小创建
        raise FileNotFoundError("未找到背景图片，请检查目录是否正确")
    
    # 随机选择一张背景图片
    selected_bg = random.choice(background_files)
    background = Image.open(selected_bg)
    
    # 只有当指定了尺寸且与原图尺寸不同时才调整大小
    if size and background.size != size:
        background = background.resize(size, Image.Resampling.LANCZOS)
    
    return background


def add_diagonal_watermark(
    original_image: Image.Image,
    watermark_text: str = "CONFIDENTIAL",
    angle: int = -45,
    opacity: float = 0.1,
    color: tuple = (160, 160, 160),  # 浅灰色
    density: float = 0.33,  # 水印密度，0-1之间，值越小越密集
    font_size: int = 20  # 水印字体大小，默认20
) -> Image.Image:
    """在原始图像上添加满屏斜向水印
    
    Args:
        original_image: 原始图像
        watermark_text: 水印文字
        angle: 水印旋转角度
        opacity: 水印透明度 (0-1)
        color: 水印颜色
        density: 水印密度，0-1之间，值越小越密集
        font_size: 水印字体大小，默认48
    
    Returns:
        PIL.Image: 添加水印后的图像
    """
    # 创建与原始图像相同大小的水印层
    watermark_layer = Image.new('RGBA', original_image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(watermark_layer)
    
    # 尝试使用更可靠的方法获取系统字体
    import PIL
    import os
    
    print(f"尝试设置字体大小: {font_size}")
    
    try:
        # 尝试获取系统默认字体路径
        font_path = PIL.ImageFont._get_default_font()
        print(f"使用默认字体路径: {font_path}")
        font = ImageFont.truetype(font_path, font_size)
        print(f"成功加载字体，大小: {font_size}")
    except (AttributeError, IOError):
        try:
            # 尝试使用系统中常见的字体
            # 检查macOS系统字体
            mac_fonts = [
                "/System/Library/Fonts/Helvetica.ttc",
                "/System/Library/Fonts/Arial.ttf",
                "/System/Library/Fonts/SFNSDisplay.ttf"
            ]
            
            font_found = False
            for font_path in mac_fonts:
                if os.path.exists(font_path):
                    font = ImageFont.truetype(font_path, font_size)
                    font_found = True
                    break
            
            if not font_found:
                # 检查Linux系统字体
                linux_fonts = [
                    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                    "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf"
                ]
                
                for font_path in linux_fonts:
                    if os.path.exists(font_path):
                        font = ImageFont.truetype(font_path, font_size)
                        font_found = True
                        break
            
            if not font_found:
                # 如果都失败，创建一个临时字体
                font = ImageFont.load_default()
                # 对于默认字体，我们需要调整文字大小的方式
                print("警告: 使用默认字体，可能无法调整大小")
                
        except IOError:
            # 作为最后手段，使用默认字体
            font = ImageFont.load_default()
            print("警告: 使用默认字体，可能无法调整大小")
    
    # 获取文字尺寸（兼容 Pillow 新版本）
    if watermark_text == "CONFIDENTIAL":
        # 添加随机字符串，长度不少于12个字符，确保包含数字和字母，避免纯数字或字母,大小写随机组合，加入点号
        watermark_text = ''.join(random.choices(
            'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.-_', k=20))
    bbox = draw.textbbox((0, 0), watermark_text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    
    # 计算水印重复次数
    img_width, img_height = original_image.size
    
    # 创建单个水印图案
    tile_size = max(text_width, text_height) * 2
    tile = Image.new('RGBA', (tile_size, tile_size), (0, 0, 0, 0))
    tile_draw = ImageDraw.Draw(tile)
    tile_draw.text((tile_size//2 - text_width//2, tile_size//2 - text_height//2),
                   watermark_text, font=font, fill=(*color, int(255 * opacity)))
    
    # 旋转水印图案
    rotated_tile = tile.rotate(angle, expand=1)
    rotated_width, rotated_height = rotated_tile.size
    
    # 平铺水印 - 更均匀地覆盖全屏
    # 使用密度参数控制水印间距，density值越小越密集
    # 确保density在合理范围内
    density = max(0.1, min(1.0, density))
    # 计算步长，密度越大步长越大（水印越稀疏）
    step_x = max(1, int(rotated_width * density))
    step_y = max(1, int(rotated_height * density))
    
    for x in range(-rotated_width, img_width + rotated_width, step_x):
        for y in range(-rotated_height, img_height + rotated_height, step_y):
            watermark_layer.paste(rotated_tile, (x, y), rotated_tile)
    
    # 合并水印层到原始图像
    # 将原始图像转换为RGBA
    original_rgba = original_image.convert('RGBA')
    # 创建新的RGBA图像用于合并
    merged = Image.new('RGBA', original_image.size)
    merged.paste(original_rgba, (0, 0))
    merged.paste(watermark_layer, (0, 0), mask=watermark_layer)
    # 转换回RGB
    watermarked = merged.convert('RGB')
    
    return watermarked


def main(num_images: int, angle: float = 45.0, density: float = 0.33, font_size: int = 48):
    """主函数
    
    Args:
        num_images: 要生成的图像数量
        angle: 水印角度，默认45度
        density: 水印密度，0-1之间，值越小越密集，默认0.33
        font_size: 水印字体大小，默认48
    """
    # 创建输出目录
    clean_dir = os.path.join("data", "clean")
    watermarked_dir = os.path.join("data", "watermarked_images")
    
    os.makedirs(clean_dir, exist_ok=True)
    os.makedirs(watermarked_dir, exist_ok=True)
    
    # 获取现有文件数量，确定起始编号
    existing_clean = [f for f in os.listdir(clean_dir) if f.endswith(('.jpg', '.png'))]
    existing_watermarked = [f for f in os.listdir(watermarked_dir) if f.endswith(('.jpg', '.png'))]
    
    start_idx = 0
    if existing_clean:
        # 提取现有文件的最大编号
        max_idx = 0
        for f in existing_clean:
            try:
                if 'img' in f:
                    base = f.split('.png')[0]
                else:
                    base = os.path.splitext(f)[0]
                idx = int(base.replace('img', ''))
                if idx > max_idx:
                    max_idx = idx
            except (ValueError, IndexError):
                continue
        start_idx = max_idx + 1
    
    print(f"开始生成 {num_images} 张图像，起始编号: {start_idx}")
    
    # 生成图像
    for i in range(num_images):
        idx = start_idx + i
        filename_base = f"img{idx:05d}"
        
        print(f"生成 {filename_base}...")
        
        # 创建原始干净图像 - 保持原图尺寸
        original = create_original_image()
        
        # 高质量保存原始图像
        original.save(os.path.join(clean_dir, f"{filename_base}.png"), 
                     optimize=False,  # 不使用压缩优化以保持质量
                     quality=95)  # 最高质量
        
        # 添加斜向水印
        # 随机调整水印参数增加多样性
        random_opacity = random.uniform(0.4, 0.7)  # 提高透明度，使水印更明显
        # 使用传入的angle和density参数
        watermark_angle = angle
        watermark_density = density
        random_color = (random.randint(80, 120), random.randint(80, 120), random.randint(80, 120))  # 使用更深一些的灰色，使水印更清晰
        
        watermarked = add_diagonal_watermark(
            original,
            opacity=random_opacity,
            angle=watermark_angle,
            color=random_color,
            density=watermark_density,
            font_size=font_size
        )
        
        # 高质量保存水印图像
        watermarked.save(os.path.join(watermarked_dir, f"{filename_base}.png"),
                         optimize=False,  # 不使用压缩优化以保持质量
                         quality=95)  # 最高质量
    
    print(f"完成！共生成 {num_images} 对图像")
    print(f"干净图像已保存至: {clean_dir}")
    print(f"水印图像已保存至: {watermarked_dir}")


if __name__ == "__main__":
    import sys
    
    # 处理角度参数：完全绕过argparse的参数解析
    angle_arg_value = "45.0"
    
    # 手动查找--angle参数及其值
    i = 0
    while i < len(sys.argv):
        if sys.argv[i] == '--angle':
            # 找到--angle参数，取后面的值
            if i + 1 < len(sys.argv):
                angle_arg_value = sys.argv[i + 1]
                # 从sys.argv中移除--angle参数及其值，避免argparse解析错误
                del sys.argv[i:i+2]
            break
        elif sys.argv[i].startswith('--angle='):
            # 找到--angle=形式的参数
            angle_arg_value = sys.argv[i].split('=', 1)[1]
            # 从sys.argv中移除这个参数
            del sys.argv[i]
            break
        else:
            i += 1
    
    # 现在使用argparse解析其他参数
    parser = argparse.ArgumentParser(description="创建训练数据：生成原始图像并添加斜向水印")
    parser.add_argument(
        "--num", type=int, required=True,
        help="要生成的图像对数量"
    )
    parser.add_argument(
        "--density", type=float, default=0.33,
        help="水印密度，0-1之间，值越小越密集，默认0.33"
    )
    parser.add_argument(
        "--font-size", type=int, default=48,
        help="水印字体大小，默认48"
    )
    
    # 解析参数
    args = parser.parse_args()
    
    # 处理角度参数，支持逗号分隔的多个角度
    angles = angle_arg_value.split(',')
    # 过滤掉空字符串
    angles = [angle.strip() for angle in angles if angle.strip()]
    
    if len(angles) > 1:
        # 随机选择一个角度
        selected_angle = random.choice(angles)
        args.angle = float(selected_angle)
        print(f"随机选择的角度: {args.angle}度")
    else:
        # 单个角度
        args.angle = float(angles[0])
        
    main(args.num, args.angle, args.density, args.font_size)
