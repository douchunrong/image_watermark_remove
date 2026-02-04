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
from PIL import Image
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端，避免显示窗口
import matplotlib.pyplot as plt
import logging
import time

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
        checkpoint_file (str): 模型检查点文件的路径。如果为None，则跳过加载。
        model (object): 正在训练的模型。
        optimizer (object): 模型训练过程中使用的优化器。
        learning_rate (float): 模型训练时使用的初始学习率。
    """
    if checkpoint_file is None:
        print("=> 跳过加载检查点，从头开始训练")
        return
    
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
    """在训练过程中保存模型生成的图片示例，包括输入图片、生成的图片和目标图片，以及它们的拼接对比图。
    
    参数:
        generator (object): 图片生成器模型。
        val_loader (object): 验证集数据加载器。
        epoch (int): 当前训练的epoch编号。
        folder (str): 示例图片的保存路径。
    """
    # 遍历验证集数据，每个epoch保存一个示例
    val_iter = iter(val_loader)
    sample_index = epoch % len(val_loader)
    for i in range(sample_index + 1):
        input_image, target_image = next(val_iter)
    
    input_image = input_image.to(settings.DEVICE)
    target_image = target_image.to(settings.DEVICE)
    generator.eval()
    
    with torch.no_grad():
        coarse_output, fine_output = generator(input_image)
        generated_image = fine_output  # 使用精细输出作为最终生成图像
        
        # 确保目录存在
        if not os.path.exists(folder):
            os.makedirs(folder)
        
        # 反归一化和后处理
        def postprocess_image(img):
            img = img * 0.5 + 0.5  # 反归一化到 [0, 1] 范围
            img = torch.clamp(img, 0, 1)  # 确保张量在 [0, 1] 范围内
            img = img.squeeze().cpu().numpy()  # 去除批次维度并转移到CPU
            if len(img.shape) == 3:
                img = np.transpose(img, (1, 2, 0))  # 从(C, H, W)转换为(H, W, C)
            img = (img * 255).astype(np.uint8)  # 转换为8位图像
            return img
        
        # 处理所有图片
        input_img_np = postprocess_image(input_image)
        generated_img_np = postprocess_image(generated_image)
        target_img_np = postprocess_image(target_image)
        
        # 单独保存每张图片
        if settings.USE_DEFAULT_IMAGE_COMPRESSION:
            from torchvision.utils import save_image
            save_image(generated_image * 0.5 + 0.5, folder + f"/generated_image_{epoch}.png")
            save_image(input_image * 0.5 + 0.5, folder + f"/input_image_{epoch}.png")
            save_image(target_image * 0.5 + 0.5, folder + f"/target_image_{epoch}.png")
        else:
            # 保存为PNG格式
            generated_path = folder + f"/generated_image_{epoch}.png"
            input_path = folder + f"/input_image_{epoch}.png"
            target_path = folder + f"/target_image_{epoch}.png"
            
            Image.fromarray(generated_img_np).save(generated_path, "PNG", quality=settings.IMAGE_QUALITY, optimize=True, compress_level=6)
            Image.fromarray(input_img_np).save(input_path, "PNG", quality=settings.IMAGE_QUALITY, optimize=True, compress_level=6)
            Image.fromarray(target_img_np).save(target_path, "PNG", quality=settings.IMAGE_QUALITY, optimize=True, compress_level=6)
            
            # 如果optipng可用，使用optipng进一步优化
            if settings.OPTIPNG_OPTIMIZATION_LEVEL > 0:
                import subprocess
                import shutil
                if shutil.which('optipng') is not None:
                    try:
                        subprocess.run(['optipng', '-o', str(settings.OPTIPNG_OPTIMIZATION_LEVEL), generated_path], check=False, capture_output=True)
                        subprocess.run(['optipng', '-o', str(settings.OPTIPNG_OPTIMIZATION_LEVEL), input_path], check=False, capture_output=True)
                        subprocess.run(['optipng', '-o', str(settings.OPTIPNG_OPTIMIZATION_LEVEL), target_path], check=False, capture_output=True)
                    except Exception:
                        pass
        
        # 创建拼接对比图
        # 确保所有图片具有相同的高度和通道数
        height = min(input_img_np.shape[0], generated_img_np.shape[0], target_img_np.shape[0])
        width = min(input_img_np.shape[1], generated_img_np.shape[1], target_img_np.shape[1])
        channels = input_img_np.shape[2] if len(input_img_np.shape) == 3 else 1
        
        # 调整图片大小
        input_img_resized = Image.fromarray(input_img_np).resize((width, height))
        generated_img_resized = Image.fromarray(generated_img_np).resize((width, height))
        target_img_resized = Image.fromarray(target_img_np).resize((width, height))
        
        # 创建拼接图片
        combined_width = width * 3 + 30  # 每张图片之间有10像素的间距，两侧各10像素边距
        combined_height = height + 40  # 顶部有20像素用于标题
        
        if channels == 3:
            combined_image = np.ones((combined_height, combined_width, 3), dtype=np.uint8) * 255  # 白色背景
        else:
            combined_image = np.ones((combined_height, combined_width), dtype=np.uint8) * 255  # 白色背景
        
        # 将图片粘贴到拼接图中
        offset_y = 30
        offset_x = 10
        combined_image[offset_y:offset_y+height, offset_x:offset_x+width] = np.array(input_img_resized)
        combined_image[offset_y:offset_y+height, offset_x+width+10:offset_x+2*width+10] = np.array(generated_img_resized)
        combined_image[offset_y:offset_y+height, offset_x+2*width+20:offset_x+3*width+20] = np.array(target_img_resized)
        
        # 转换为PIL图像以便添加文字
        combined_pil = Image.fromarray(combined_image)
        
        # 添加文字标签
        from PIL import ImageDraw, ImageFont
        draw = ImageDraw.Draw(combined_pil)
        
        # 尝试使用默认字体，如不可用则使用无字体绘制
        try:
            font = ImageFont.truetype("Arial.ttf", 16)
        except:
            font = ImageFont.load_default()
        
        # 添加标题和标签
        title = f"Training Progress - Epoch {epoch}"
        title_bbox = draw.textbbox((0, 0), title, font=font)
        title_x = (combined_width - (title_bbox[2] - title_bbox[0])) // 2
        draw.text((title_x, 5), title, fill=(0, 0, 0), font=font)
        
        labels = ["Input", "Generated", "Target"]
        for i, label in enumerate(labels):
            label_bbox = draw.textbbox((0, 0), label, font=font)
            label_x = offset_x + i * (width + 10) + (width - (label_bbox[2] - label_bbox[0])) // 2
            draw.text((label_x, offset_y + height + 5), label, fill=(0, 0, 0), font=font)
        
        # 保存拼接对比图
        comparison_path = folder + f"/comparison_epoch_{epoch}.png"
        combined_pil.save(comparison_path, "PNG", quality=settings.IMAGE_QUALITY, optimize=True, compress_level=6)
        
        # 如果optipng可用，使用optipng进一步优化
        if settings.OPTIPNG_OPTIMIZATION_LEVEL > 0:
            import subprocess
            import shutil
            if shutil.which('optipng') is not None:
                try:
                    subprocess.run(['optipng', '-o', str(settings.OPTIPNG_OPTIMIZATION_LEVEL), comparison_path], check=False, capture_output=True)
                except Exception:
                    pass
        
        # 保存粗输出图像（可选）
        coarse_img_np = postprocess_image(coarse_output)
        coarse_path = folder + f"/coarse_image_{epoch}.png"
        Image.fromarray(coarse_img_np).save(coarse_path, "PNG", quality=settings.IMAGE_QUALITY, optimize=True, compress_level=6)
        
        # 如果optipng可用，使用optipng进一步优化
        if settings.OPTIPNG_OPTIMIZATION_LEVEL > 0:
            import subprocess
            import shutil
            if shutil.which('optipng') is not None:
                try:
                    subprocess.run(['optipng', '-o', str(settings.OPTIPNG_OPTIMIZATION_LEVEL), coarse_path], check=False, capture_output=True)
                except Exception:
                    pass
    
    generator.train()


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


def visualize_training_metrics(disc_losses, gen_losses, epoch, folder="metrics"):
    """可视化训练过程中的损失函数曲线。
    
    参数:
        disc_losses: 判别器损失列表，每个元素对应一个epoch的平均损失。
        gen_losses: 生成器损失列表，每个元素对应一个epoch的平均损失。
        epoch: 当前训练的epoch编号。
        folder: 图表的保存路径。
    """
    # 确保目录存在
    if not os.path.exists(folder):
        os.makedirs(folder)
    
    # 过滤掉 NaN 值
    disc_losses_filtered = [loss for loss in disc_losses if not np.isnan(loss)]
    gen_losses_filtered = [loss for loss in gen_losses if not np.isnan(loss)]
    
    # 设置图表大小
    plt.figure(figsize=(12, 6))
    
    # 绘制损失曲线
    if disc_losses_filtered:
        epochs = range(1, len(disc_losses_filtered) + 1)  # 从第1个epoch到当前epoch
        plt.plot(epochs, disc_losses_filtered, label="Discriminator Loss", color="blue", linewidth=2)
    if gen_losses_filtered:
        epochs = range(1, len(gen_losses_filtered) + 1)  # 从第1个epoch到当前epoch
        plt.plot(epochs, gen_losses_filtered, label="Generator Loss", color="red", linewidth=2)
    
    # 设置图表标题和标签
    plt.title("Training Loss Over Epochs", fontsize=16, fontweight='bold')
    plt.xlabel("Epoch", fontsize=14)
    plt.ylabel("Loss", fontsize=14)
    
    # 添加网格线
    plt.grid(True, linestyle="--", alpha=0.7)
    
    # 添加图例
    plt.legend(fontsize=12)
    
    # 设置坐标轴刻度
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    
    # 添加当前epoch的标记
    plt.axvline(x=epoch + 1, color='gray', linestyle='--', alpha=0.5)
    
    # 保存图表
    plt.savefig(os.path.join(folder, f"loss_curve_epoch_{epoch}.png"), bbox_inches='tight', dpi=300)
    
    # 关闭图表，释放内存
    plt.close()


def visualize_loss_distribution(disc_losses, gen_losses, epoch, folder="metrics"):
    """可视化训练过程中的损失分布直方图。
    
    参数:
        disc_losses: 判别器损失列表，每个元素对应一个epoch的平均损失。
        gen_losses: 生成器损失列表，每个元素对应一个epoch的平均损失。
        epoch: 当前训练的epoch编号。
        folder: 图表的保存路径。
    """
    # 确保目录存在
    if not os.path.exists(folder):
        os.makedirs(folder)
    
    # 过滤掉 NaN 值
    disc_losses_filtered = [loss for loss in disc_losses if not np.isnan(loss)]
    gen_losses_filtered = [loss for loss in gen_losses if not np.isnan(loss)]
    
    # 设置图表大小
    plt.figure(figsize=(12, 6))
    
    # 创建子图
    plt.subplot(1, 2, 1)
    if disc_losses_filtered:
        plt.hist(disc_losses_filtered, bins=20, color="blue", alpha=0.7)
    plt.title("Discriminator Loss Distribution", fontsize=14, fontweight='bold')
    plt.xlabel("Loss", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.7)
    
    plt.subplot(1, 2, 2)
    if gen_losses_filtered:
        plt.hist(gen_losses_filtered, bins=20, color="red", alpha=0.7)
    plt.title("Generator Loss Distribution", fontsize=14, fontweight='bold')
    plt.xlabel("Loss", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.7)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图表
    plt.savefig(os.path.join(folder, f"loss_distribution_epoch_{epoch}.png"), bbox_inches='tight', dpi=300)
    
    # 关闭图表，释放内存
    plt.close()


def setup_logging():
    """配置日志记录器。"""
    if not settings.LOGGING_ENABLED:
        return
    
    # 创建日志目录（如果需要）
    log_dir = os.path.dirname(settings.LOG_FILE)
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    # 配置日志记录器
    logger = logging.getLogger()
    logger.setLevel(getattr(logging, settings.LOG_LEVEL.upper()))
    
    # 创建格式化器
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    
    # 创建文件处理器
    file_handler = logging.FileHandler(settings.LOG_FILE, mode='a')
    file_handler.setFormatter(formatter)
    
    # 创建控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    
    # 添加处理器到记录器
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    logging.info("日志系统已初始化")


def log_training_progress(epoch, total_epochs, disc_loss, gen_loss, learning_rate):
    """记录训练进度。
    
    参数:
        epoch: 当前训练轮次
        total_epochs: 总训练轮次
        disc_loss: 判别器损失
        gen_loss: 生成器损失
        learning_rate: 当前学习率
    """
    if not settings.LOGGING_ENABLED:
        return
    
    progress = (epoch + 1) / total_epochs * 100
    message = f"Epoch [{epoch+1}/{total_epochs}] - Progress: {progress:.2f}% - Disc Loss: {disc_loss:.4f} - Gen Loss: {gen_loss:.4f} - LR: {learning_rate:.6f}"
    logging.info(message)


def log_epoch_summary(epoch, total_epochs, avg_disc_loss, avg_gen_loss, time_taken, learning_rate):
    """记录每个epoch的总结信息。
    
    参数:
        epoch: 当前训练轮次
        total_epochs: 总训练轮次
        avg_disc_loss: 平均判别器损失
        avg_gen_loss: 平均生成器损失
        time_taken: 该epoch花费的时间（秒）
        learning_rate: 当前学习率
    """
    if not settings.LOGGING_ENABLED:
        return
    
    progress = (epoch + 1) / total_epochs * 100
    message = f"=== Epoch {epoch+1} 总结 ==="
    message += f"\n总进度: {progress:.2f}%"
    message += f"\n平均判别器损失: {avg_disc_loss:.4f}"
    message += f"\n平均生成器损失: {avg_gen_loss:.4f}"
    message += f"\n训练时间: {time_taken:.2f} 秒"
    message += f"\n当前学习率: {learning_rate:.6f}"
    message += "\n===================="
    
    logging.info(message)


def log_model_save(save_path):
    """记录模型保存信息。
    
    参数:
        save_path: 模型保存路径
    """
    if not settings.LOGGING_ENABLED:
        return
    
    logging.info(f"模型已保存至: {save_path}")