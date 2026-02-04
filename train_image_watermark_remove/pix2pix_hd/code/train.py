"""
这个模块是用于训练Pix2PixHD模型的训练模块。
"""
from datetime import datetime
import logging
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from tqdm import tqdm

import secret
import settings
import utilities
from dataset import WatermarkDataset
from generator_model import Generator
from discriminator_model import Discriminator



########################################
#            文件设置                   #
########################################
# 优化设置
if settings.DEVICE == 'cuda':
    torch.backends.cudnn.benchmark = True  # 启用cudnn自动优化
    torch.backends.cudnn.enabled = True  # 确保cudnn已启用
    torch.backends.cuda.matmul.allow_tf32 = True  # 允许使用TF32加速矩阵乘法
    torch.backends.cudnn.allow_tf32 = True  # 允许cudnn使用TF32



########################################
#              函数定义                 #
########################################
# 边缘损失函数 - 移到外部以避免重复定义
def edge_loss(pred, target):
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3).to(pred.device)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3).to(pred.device)
    
    # 添加数值稳定性处理，确保输入值在合理范围内
    pred = torch.clamp(pred, min=-1, max=1)
    target = torch.clamp(target, min=-1, max=1)
    
    pred_gray = (pred[:, 0] * 0.299 + pred[:, 1] * 0.587 + pred[:, 2] * 0.114).unsqueeze(1)
    target_gray = (target[:, 0] * 0.299 + target[:, 1] * 0.587 + target[:, 2] * 0.114).unsqueeze(1)
    
    # 添加数值稳定性处理，确保灰度值在合理范围内
    pred_gray = torch.clamp(pred_gray, min=-1, max=1)
    target_gray = torch.clamp(target_gray, min=-1, max=1)
    
    pred_edge_x = torch.nn.functional.conv2d(pred_gray, sobel_x, padding=1)
    pred_edge_y = torch.nn.functional.conv2d(pred_gray, sobel_y, padding=1)
    target_edge_x = torch.nn.functional.conv2d(target_gray, sobel_x, padding=1)
    target_edge_y = torch.nn.functional.conv2d(target_gray, sobel_y, padding=1)
    
    # 添加数值稳定性处理，确保平方根输入非负
    pred_edge_x_sq = torch.clamp(pred_edge_x ** 2, min=0)
    pred_edge_y_sq = torch.clamp(pred_edge_y ** 2, min=0)
    target_edge_x_sq = torch.clamp(target_edge_x ** 2, min=0)
    target_edge_y_sq = torch.clamp(target_edge_y ** 2, min=0)
    
    pred_edge = torch.sqrt(pred_edge_x_sq + pred_edge_y_sq + 1e-8)  # 添加小值避免除零
    target_edge = torch.sqrt(target_edge_x_sq + target_edge_y_sq + 1e-8)  # 添加小值避免除零
    
    # 确保边缘值在合理范围内
    pred_edge = torch.clamp(pred_edge, min=0, max=10)
    target_edge = torch.clamp(target_edge, min=0, max=10)
    
    loss = torch.mean(torch.abs(pred_edge - target_edge))
    
    # 确保损失值的有效性
    if torch.isnan(loss) or torch.isinf(loss):
        loss = torch.tensor(0.0, device=pred.device)
    
    return loss


def train_function(discriminator: object,
                   generator: object,
                   loader: object,
                   discriminator_optimizer: object,
                   generator_optimizer: object,
                   discriminator_scaler: object,
                   generator_scaler: object,
                   l1_loss: object,
                   bce: object,
                   epoch: int,
                   device=settings.DEVICE, tb_writer=None
) -> tuple[float, float]:
    """
    用于训练Pix2PixHD模型的训练函数。

    参数:
        discriminator (object): 多尺度判别器模型。
        generator (object): 多级生成器模型。
        loader (object): 包含数据集的数据加载器。
        discriminator_optimizer (object): 判别器的优化器。
        generator_optimizer (object): 生成器的优化器。
        discriminator_scaler (object): 判别器的梯度缩放器。
        generator_scaler (object): 生成器的梯度缩放器。
        l1_loss (object): L1损失函数对象。
        bce (object): 二元交叉熵损失函数。
        epoch (int): 当前训练轮次。
        device: 训练使用的设备，默认是settings中定义的设备。
        tb_writer: Tensorboard日志记录器，默认为None。
    
    返回:
        float, float: 训练过程中的平均判别器损失和平均生成器损失
    """
    loop = tqdm(loader, leave=True)
    total_disc_loss = 0.0
    total_gen_loss = 0.0
    
    for index, (input_image, target_image) in enumerate(loop):
        input_image = input_image.to(device)
        target_image = target_image.to(device)
        
        # 只进行一次生成器前向传播
        if device == 'cuda' and discriminator_scaler is not None:
            with torch.amp.autocast(device_type=device):
                coarse_output, fine_output = generator(input_image)
        else:
            coarse_output, fine_output = generator(input_image)
        
        # 训练判别器
        if device == 'cuda' and discriminator_scaler is not None:
            with torch.amp.autocast(device_type=device):
                # 判别器接收真实图像
                real_disc_outputs = discriminator(input_image, target_image)
                disc_real_loss = 0
                for disc_output in real_disc_outputs:
                    # 添加数值稳定性处理，防止NaN值
                    output = disc_output.clone()
                    output = torch.clamp(output, min=-10, max=10)  # 限制输出范围
                    disc_real_loss += bce(output, torch.ones_like(output))
                disc_real_loss /= len(real_disc_outputs)
                
                # 进一步确保损失值的有效性
                if torch.isnan(disc_real_loss) or torch.isinf(disc_real_loss):
                    disc_real_loss = torch.tensor(0.5, device=device)  # 使用默认值
                
                # 判别器接收生成的图像
                fake_disc_outputs = discriminator(input_image, fine_output.detach())
                disc_fake_loss = 0
                for disc_output in fake_disc_outputs:
                    # 添加数值稳定性处理，防止NaN值
                    output = disc_output.clone()
                    output = torch.clamp(output, min=-10, max=10)  # 限制输出范围
                    disc_fake_loss += bce(output, torch.zeros_like(output))
                disc_fake_loss /= len(fake_disc_outputs)
                
                # 进一步确保损失值的有效性
                if torch.isnan(disc_fake_loss) or torch.isinf(disc_fake_loss):
                    disc_fake_loss = torch.tensor(0.5, device=device)  # 使用默认值
                
                # 总损失，除以梯度累积步数以保持梯度规模
                disc_loss = (disc_real_loss + disc_fake_loss) / 2 / settings.GRADIENT_ACCUMULATION_STEPS
                
                # 检查损失是否为 NaN
                if torch.isnan(disc_loss).any() or torch.isinf(disc_loss).any():
                    print(f"警告: 判别器损失包含 NaN 或 Inf 值: {disc_loss.item()}")
                    print(f"真实损失: {disc_real_loss.item()}")
                    print(f"生成损失: {disc_fake_loss.item()}")
                    # 跳过当前批次
                    continue
        else:
            # 判别器接收真实图像
            real_disc_outputs = discriminator(input_image, target_image)
            disc_real_loss = 0
            for disc_output in real_disc_outputs:
                # 添加数值稳定性处理，防止NaN值
                output = disc_output.clone()
                output = torch.clamp(output, min=-10, max=10)  # 限制输出范围
                disc_real_loss += bce(output, torch.ones_like(output))
            disc_real_loss /= len(real_disc_outputs)
            
            # 进一步确保损失值的有效性
            if torch.isnan(disc_real_loss) or torch.isinf(disc_real_loss):
                disc_real_loss = torch.tensor(0.5, device=device)  # 使用默认值
            
            # 判别器接收生成的图像
            fake_disc_outputs = discriminator(input_image, fine_output.detach())
            disc_fake_loss = 0
            for disc_output in fake_disc_outputs:
                # 添加数值稳定性处理，防止NaN值
                output = disc_output.clone()
                output = torch.clamp(output, min=-10, max=10)  # 限制输出范围
                disc_fake_loss += bce(output, torch.zeros_like(output))
            disc_fake_loss /= len(fake_disc_outputs)
            
            # 进一步确保损失值的有效性
            if torch.isnan(disc_fake_loss) or torch.isinf(disc_fake_loss):
                disc_fake_loss = torch.tensor(0.5, device=device)  # 使用默认值
            
            # 总损失，除以梯度累积步数以保持梯度规模
            disc_loss = (disc_real_loss + disc_fake_loss) / 2 / settings.GRADIENT_ACCUMULATION_STEPS
            
            # 检查损失是否为 NaN
            if torch.isnan(disc_loss).any() or torch.isinf(disc_loss).any():
                print(f"警告: 判别器损失包含 NaN 或 Inf 值: {disc_loss.item()}")
                print(f"真实损失: {disc_real_loss.item()}")
                print(f"生成损失: {disc_fake_loss.item()}")
                # 跳过当前批次
                continue
        
        # 判别器梯度累积
        if device == 'cuda' and discriminator_scaler is not None:
            discriminator_scaler.scale(disc_loss).backward()
            if (index + 1) % settings.GRADIENT_ACCUMULATION_STEPS == 0:
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(discriminator.parameters(), max_norm=0.5)
                discriminator_scaler.step(discriminator_optimizer)
                discriminator_scaler.update()
                discriminator_optimizer.zero_grad()
        else:
            disc_loss.backward()
            if (index + 1) % settings.GRADIENT_ACCUMULATION_STEPS == 0:
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(discriminator.parameters(), max_norm=0.5)
                discriminator_optimizer.step()
                discriminator_optimizer.zero_grad()
        
        # 训练生成器
        if device == 'cuda' and generator_scaler is not None:
            with torch.amp.autocast(device_type=device):
                fake_outputs = discriminator(input_image, fine_output)
                adversarial_loss = 0
                for fake_output in fake_outputs:
                    # 添加数值稳定性处理，防止NaN值
                    output = fake_output.clone()
                    output = torch.clamp(output, min=-10, max=10)  # 限制输出范围
                    adversarial_loss += bce(output, torch.ones_like(output))
                adversarial_loss /= len(fake_outputs)
                
                # 进一步确保损失值的有效性
                if torch.isnan(adversarial_loss) or torch.isinf(adversarial_loss):
                    adversarial_loss = torch.tensor(0.5, device=device)  # 使用默认值
                
                # L1损失 - 给精细输出更多权重以提高清晰度
                l1_loss_fine = l1_loss(fine_output, target_image)
                l1_loss_coarse = l1_loss(coarse_output, target_image)
                
                # 添加数值稳定性处理，防止NaN值
                if torch.isnan(l1_loss_fine) or torch.isinf(l1_loss_fine):
                    l1_loss_fine = torch.tensor(0.0, device=device)
                if torch.isnan(l1_loss_coarse) or torch.isinf(l1_loss_coarse):
                    l1_loss_coarse = torch.tensor(0.0, device=device)
                
                # 精细输出权重是粗输出的4倍，大幅增强对细节的学习
                total_l1_loss = l1_loss_fine * 4 + l1_loss_coarse
                
                # 边缘增强损失 - 提高文字边缘清晰度
                edge_loss_value = edge_loss(fine_output, target_image)
                
                # 添加数值稳定性处理，防止NaN值
                if torch.isnan(edge_loss_value) or torch.isinf(edge_loss_value):
                    edge_loss_value = torch.tensor(0.0, device=device)
                
                # 总生成器损失，除以梯度累积步数以保持梯度规模
                generator_loss = (adversarial_loss + settings.L1_LAMBDA * total_l1_loss + settings.EDGE_LAMBDA * edge_loss_value) / settings.GRADIENT_ACCUMULATION_STEPS
                
                # 检查损失是否为 NaN
                if torch.isnan(generator_loss).any() or torch.isinf(generator_loss).any():
                    print(f"警告: 生成器损失包含 NaN 或 Inf 值: {generator_loss.item()}")
                    print(f"对抗损失: {adversarial_loss.item()}")
                    print(f"L1 损失: {total_l1_loss.item()}")
                    print(f"边缘损失: {edge_loss_value.item()}")
                    # 跳过当前批次
                    continue
        else:
            fake_outputs = discriminator(input_image, fine_output)
            adversarial_loss = 0
            for fake_output in fake_outputs:
                # 添加数值稳定性处理，防止NaN值
                output = fake_output.clone()
                output = torch.clamp(output, min=-10, max=10)  # 限制输出范围
                adversarial_loss += bce(output, torch.ones_like(output))
            adversarial_loss /= len(fake_outputs)
            
            # 进一步确保损失值的有效性
            if torch.isnan(adversarial_loss) or torch.isinf(adversarial_loss):
                adversarial_loss = torch.tensor(0.5, device=device)  # 使用默认值
            
            # L1损失 - 给精细输出更多权重以提高清晰度
            l1_loss_fine = l1_loss(fine_output, target_image)
            l1_loss_coarse = l1_loss(coarse_output, target_image)
            
            # 添加数值稳定性处理，防止NaN值
            if torch.isnan(l1_loss_fine) or torch.isinf(l1_loss_fine):
                l1_loss_fine = torch.tensor(0.0, device=device)
            if torch.isnan(l1_loss_coarse) or torch.isinf(l1_loss_coarse):
                l1_loss_coarse = torch.tensor(0.0, device=device)
            
            # 精细输出权重是粗输出的4倍，大幅增强对细节的学习
            total_l1_loss = l1_loss_fine * 4 + l1_loss_coarse
            
            # 边缘增强损失 - 提高文字边缘清晰度
            edge_loss_value = edge_loss(fine_output, target_image)
            
            # 添加数值稳定性处理，防止NaN值
            if torch.isnan(edge_loss_value) or torch.isinf(edge_loss_value):
                edge_loss_value = torch.tensor(0.0, device=device)
            
            # 总生成器损失，除以梯度累积步数以保持梯度规模
            generator_loss = (adversarial_loss + settings.L1_LAMBDA * total_l1_loss + settings.EDGE_LAMBDA * edge_loss_value) / settings.GRADIENT_ACCUMULATION_STEPS
            
            # 检查损失是否为 NaN
            if torch.isnan(generator_loss).any() or torch.isinf(generator_loss).any():
                print(f"警告: 生成器损失包含 NaN 或 Inf 值: {generator_loss.item()}")
                print(f"对抗损失: {adversarial_loss.item()}")
                print(f"L1 损失: {total_l1_loss.item()}")
                print(f"边缘损失: {edge_loss_value.item()}")
                # 跳过当前批次
                continue
        
        total_gen_loss += generator_loss.item() * settings.GRADIENT_ACCUMULATION_STEPS
        total_disc_loss += disc_loss.item() * settings.GRADIENT_ACCUMULATION_STEPS
        
        # 生成器梯度累积
        if device == 'cuda' and generator_scaler is not None:
            generator_scaler.scale(generator_loss).backward()
            if (index + 1) % settings.GRADIENT_ACCUMULATION_STEPS == 0:
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(generator.parameters(), max_norm=0.5)
                
                # 梯度检查
                if epoch % 10 == 0 and index == 0:
                    grad_norm_gen = 0
                    for param in generator.parameters():
                        if param.grad is not None:
                            grad_norm_gen += param.grad.norm().item() ** 2
                    grad_norm_gen = grad_norm_gen ** 0.5
                    print(f"Generator gradient norm: {grad_norm_gen}")
                
                generator_scaler.step(generator_optimizer)
                generator_scaler.update()
                generator_optimizer.zero_grad()
        else:
            generator_loss.backward()
            if (index + 1) % settings.GRADIENT_ACCUMULATION_STEPS == 0:
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(generator.parameters(), max_norm=0.5)
                
                # 梯度检查
                if epoch % 10 == 0 and index == 0:
                    grad_norm_gen = 0
                    for param in generator.parameters():
                        if param.grad is not None:
                            grad_norm_gen += param.grad.norm().item() ** 2
                    grad_norm_gen = grad_norm_gen ** 0.5
                    print(f"Generator gradient norm: {grad_norm_gen}")
                
                generator_optimizer.step()
                generator_optimizer.zero_grad()
        
        loop.set_postfix(
            disc_loss=disc_loss.item(),
            gen_loss=generator_loss.item()
        )
    
    avg_disc_loss = total_disc_loss / len(loop)
    avg_gen_loss = total_gen_loss / len(loop)
    
    # 记录损失
    if tb_writer is not None:
        tb_writer.add_scalar("Discriminator_Loss", avg_disc_loss, epoch)
        tb_writer.add_scalar("Generator_Loss", avg_gen_loss, epoch)
    
    return avg_disc_loss, avg_gen_loss


def main() -> None:
    """
    这是用于训练模型的主函数。它还会保存模型检查点并生成评估用的图像示例。
    """
    # 初始化日志系统
    utilities.setup_logging()
    
    # 获取开始时间
    start_time = datetime.now()
    start_time_str = start_time.strftime("%m/%d/%Y, %H:%M:%S")
    logging.info(f"模型训练已开始于 {start_time_str}")
    # utilities.send_text_alert(f"Model training has started at {start_time_str}.", secret.TO_EMAIL_ADDRESS)
    
    # 开始训练
    discriminator = Discriminator(num_discriminators=3, in_channels=settings.CHANNELS_IMG).to(settings.DEVICE)
    generator = Generator(in_channels=settings.CHANNELS_IMG).to(settings.DEVICE)
    discriminator_optimizer = optim.Adam(discriminator.parameters(), lr=settings.LEARNING_RATE, betas=(0.5, 0.999),)
    generator_optimizer = optim.Adam(generator.parameters(), lr=settings.LEARNING_RATE, betas=(0.5, 0.999),)
    BCE = nn.BCEWithLogitsLoss()
    L1_LOSS = nn.L1Loss()
    
    # 根据设备类型创建梯度缩放器
    if settings.DEVICE == 'cuda':
        # 只在GPU上启用混合精度训练
        generator_scaler = torch.amp.GradScaler()
        discriminator_scaler = torch.amp.GradScaler()
    else:
        # CPU上禁用混合精度训练，使用普通训练方式
        generator_scaler = None
        discriminator_scaler = None
    
    if settings.LOAD_MODEL:
        utilities.load_checkpoint(settings.CHECKPOINT_GEN_LOAD, generator, generator_optimizer, settings.LEARNING_RATE)
        utilities.load_checkpoint(settings.CHECKPOINT_DISC_LOAD, discriminator, discriminator_optimizer, settings.LEARNING_RATE)
    
    # 加载训练数据
    train_dataset = WatermarkDataset(root_directory=settings.TRAINING_DATA_DIRECTORY)
    train_loader = DataLoader(train_dataset, batch_size=settings.BATCH_SIZE, shuffle=True, num_workers=settings.NUM_WORKERS)

    # 加载验证数据
    val_dataset = WatermarkDataset(root_directory=settings.VAL_DATA_DIRECTORY)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    
    # 添加学习率调度器
    generator_scheduler = optim.lr_scheduler.ReduceLROnPlateau(generator_optimizer, 'min', patience=50, factor=0.5)
    discriminator_scheduler = optim.lr_scheduler.ReduceLROnPlateau(discriminator_optimizer, 'min', patience=50, factor=0.5)
    
    # 初始化损失列表用于可视化
    disc_losses = []
    gen_losses = []
    
    # 训练循环
    for epoch in range(settings.NUM_EPOCHS):
        # 记录epoch开始时间
        epoch_start_time = time.time()
        
        avg_disc_loss, avg_gen_loss = train_function(discriminator,
                       generator,
                       train_loader,
                       discriminator_optimizer,
                       generator_optimizer,
                       discriminator_scaler,
                       generator_scaler,
                       L1_LOSS,
                       BCE,
                       epoch)
        
        # 收集损失数据
        disc_losses.append(avg_disc_loss)
        gen_losses.append(avg_gen_loss)
        
        # 计算epoch耗时
        epoch_time_taken = time.time() - epoch_start_time
        
        # 获取当前学习率
        current_lr = generator_optimizer.param_groups[0]['lr']
        
        # 记录epoch总结
        utilities.log_epoch_summary(epoch, settings.NUM_EPOCHS, avg_disc_loss, avg_gen_loss, epoch_time_taken, current_lr)
        
        if settings.SAVE_MODEL and epoch % settings.SAVE_CHECKPOINT_EVERY_EPOCH == 0:
            if settings.OVERWRITE_CHECKPOINTS:
                utilities.save_checkpoint(generator, generator_optimizer, filename=settings.CHECKPOINT_GEN)
                utilities.save_checkpoint(discriminator, discriminator_optimizer, filename=settings.CHECKPOINT_DISC)
                utilities.log_model_save(settings.CHECKPOINT_GEN)
                utilities.log_model_save(settings.CHECKPOINT_DISC)
            else:
                # 单独保存每个epoch
                import os
                from settings import CHECKPOINT_DIRECTORY
                disc_filename = os.path.join(CHECKPOINT_DIRECTORY, f'disc_epoch_{epoch}.pth.tar')
                gen_filename = os.path.join(CHECKPOINT_DIRECTORY, f'gen_epoch_{epoch}.pth.tar')
                utilities.save_checkpoint(generator, generator_optimizer, filename=gen_filename)
                utilities.save_checkpoint(discriminator, discriminator_optimizer, filename=disc_filename)
                utilities.log_model_save(gen_filename)
                utilities.log_model_save(disc_filename)
                # 同时保存为最新版本
                utilities.save_checkpoint(generator, generator_optimizer, filename=settings.CHECKPOINT_GEN)
                utilities.save_checkpoint(discriminator, discriminator_optimizer, filename=settings.CHECKPOINT_DISC)
                utilities.log_model_save(settings.CHECKPOINT_GEN)
                utilities.log_model_save(settings.CHECKPOINT_DISC)
        
        utilities.save_examples(generator, val_loader, epoch, folder=settings.EVALUATION_DIRECTORY)
        
        # 每50个epoch或最后一个epoch生成可视化图表
        if epoch % 50 == 0 or epoch == settings.NUM_EPOCHS - 1:
            utilities.visualize_training_metrics(disc_losses, gen_losses, epoch)
            utilities.visualize_loss_distribution(disc_losses, gen_losses, epoch)
        
        # 更新学习率
        generator_scheduler.step(avg_gen_loss)
        discriminator_scheduler.step(avg_disc_loss)

    # 训练结束后保存最后一个epoch的检查点
    if settings.SAVE_MODEL:
        print(f"\n训练完成，保存最后一个epoch的检查点...")
        import os
        from settings import CHECKPOINT_DIRECTORY
        last_disc_filename = os.path.join(CHECKPOINT_DIRECTORY, f'disc_epoch_{settings.NUM_EPOCHS}.pth.tar')
        last_gen_filename = os.path.join(CHECKPOINT_DIRECTORY, f'gen_epoch_{settings.NUM_EPOCHS}.pth.tar')
        utilities.save_checkpoint(generator, generator_optimizer, filename=last_gen_filename)
        utilities.save_checkpoint(discriminator, discriminator_optimizer, filename=last_disc_filename)
        utilities.log_model_save(last_gen_filename)
        utilities.log_model_save(last_disc_filename)
        # 同时保存为最新版本
        utilities.save_checkpoint(generator, generator_optimizer, filename=settings.CHECKPOINT_GEN)
        utilities.save_checkpoint(discriminator, discriminator_optimizer, filename=settings.CHECKPOINT_DISC)
        utilities.log_model_save(settings.CHECKPOINT_GEN)
        utilities.log_model_save(settings.CHECKPOINT_DISC)
        print(f"最后一个epoch的检查点已保存: {last_gen_filename}, {last_disc_filename}")

    # 获取结束时间
    end_time = datetime.now()
    end_time = end_time.strftime("%m/%d/%Y, %H:%M:%S")
    # utilities.send_text_alert(f"Model training complete at {end_time}.", secret.TO_EMAIL_ADDRESS)

########################################
#              主代码                  #
########################################
if __name__ == "__main__":
    main()