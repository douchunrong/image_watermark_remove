"""
这个模块是用于训练Pix2Pix模型的训练模块。
"""
from datetime import datetime
import os
import numpy as np
import matplotlib.pyplot as plt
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
from perceptual_loss import CombinedLoss

if settings.USE_ENHANCED_LOSS:
    from enhanced_loss import EnhancedLoss

if settings.USE_LIGHTWEIGHT_GENERATOR:
    from lightweight_generator import LightweightGenerator



########################################
#            文件设置                   #
########################################
# 根据设备类型设置相应的优化
if settings.DEVICE == 'cuda':
    torch.backends.cudnn.benchmark = True
elif settings.DEVICE == 'mps':
    # MPS不需要cudnn benchmark
    pass



########################################
#              函数定义                 #
########################################

def compute_gradient_penalty(discriminator, real_samples, fake_samples, device):
    """
    计算梯度惩罚（Gradient Penalty）
    
    参数:
        discriminator: 判别器模型
        real_samples: 真实样本
        fake_samples: 生成样本
        device: 设备
    
    返回:
        梯度惩罚值
    """
    batch_size = real_samples.shape[0]
    
    # 生成随机权重
    alpha = torch.rand(batch_size, 1, 1, 1, device=device)
    
    # 创建插值样本
    interpolated = (alpha * real_samples + (1 - alpha) * fake_samples).requires_grad_(True)
    
    # 计算判别器输出
    disc_interpolated = discriminator(real_samples, interpolated)
    
    # 计算梯度
    gradients = torch.autograd.grad(
        outputs=disc_interpolated,
        inputs=interpolated,
        grad_outputs=torch.ones_like(disc_interpolated),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]
    
    # 计算梯度范数
    gradients = gradients.view(batch_size, -1)
    gradient_norm = gradients.norm(2, dim=1)
    
    # 梯度惩罚
    gradient_penalty = torch.mean((gradient_norm - 1) ** 2)
    
    return gradient_penalty


def train_function(discriminator: object,
                   generator: object,
                   loader: object,
                   discriminator_optimizer: object,
                   generator_optimizer: object,
                   combined_loss_fn: object,
                   bce: object,
                   generator_scaler: float,
                   discriminator_scaler: float
) -> tuple:
    """
    用于训练Pix2Pix模型的训练函数。

    参数:
        discriminator (object): 判别器模型。
        generator (object): 生成器模型。
        loader (object): 包含数据集的数据加载器。
        discriminator_optimizer (object): 判别器的优化器。
        generator_optimizer (object): 生成器的优化器。
        combined_loss_fn (object): 组合损失函数对象（L1 + 感知损失）。
        bce (object): 二元交叉熵损失函数（仅用于标准 GAN）。
        generator_scaler (float): 生成器的梯度缩放器。
        discriminator_scaler (float): 判别器的梯度缩放器。
    
    返回:
        tuple: 包含平均生成器损失、平均判别器损失、平均L1损失和平均感知损失的元组
    """
    loop = tqdm(loader, leave=True)
    total_gen_loss = 0.0
    total_disc_loss = 0.0
    total_l1_loss = 0.0
    total_perceptual_loss = 0.0
    total_color_loss = 0.0
    total_texture_loss = 0.0
    
    # 梯度累积设置
    accumulation_steps = 4  # 累积4个batch再更新，模拟更大的batch size
    discriminator_accumulation_steps = 2  # 判别器累积步数
    
    # WGAN-GP 设置
    critic_iterations = settings.CRITIC_ITERATIONS if settings.USE_WGAN_GP else 1
    
    for index, (input_image, target_image) in enumerate(loop):
        input_image = input_image.to(settings.DEVICE)
        target_image = target_image.to(settings.DEVICE)
        
        # 训练判别器（Critic）
        if settings.USE_WGAN_GP:
            # WGAN-GP 训练
            for _ in range(critic_iterations):
                with torch.amp.autocast(device_type=settings.DEVICE):
                    generated_image = generator(input_image)
                    
                    # Wasserstein 距离
                    disc_real = discriminator(input_image, target_image)
                    disc_fake = discriminator(input_image, generated_image.detach())
                    
                    # Wasserstein 损失：最大化 E[D(real)] - E[D(fake)]
                    disc_loss = -(torch.mean(disc_real) - torch.mean(disc_fake))
                    
                    # 计算梯度惩罚
                    gradient_penalty = compute_gradient_penalty(
                        discriminator, target_image, generated_image.detach(), settings.DEVICE
                    )
                    
                    # 总判别器损失
                    disc_loss = disc_loss + settings.LAMBDA_GP * gradient_penalty
                
                discriminator_scaler.scale(disc_loss).backward()
                discriminator_scaler.step(discriminator_optimizer)
                discriminator_scaler.update()
                discriminator_optimizer.zero_grad()
                
                total_disc_loss += disc_loss.item()
        else:
            # 标准 GAN 训练
            if index % settings.DISCRIMINATOR_UPDATE_FREQ == 0:
                with torch.amp.autocast(device_type=settings.DEVICE):
                    generated_image = generator(input_image)
                    disc_input_image = discriminator(input_image, target_image)
                    # 标签平滑：真实标签从1.0降低到(1 - LABEL_SMOOTHING)
                    real_label = torch.ones_like(disc_input_image) * (1 - settings.LABEL_SMOOTHING)
                    disc_input_image_loss = bce(disc_input_image, real_label)
                    
                    disc_generated_image = discriminator(input_image, generated_image.detach())  
                    # 标签平滑：假标签从0.0提高到LABEL_SMOOTHING
                    fake_label = torch.zeros_like(disc_generated_image) + settings.LABEL_SMOOTHING
                    disc_generated_image_loss = bce(disc_generated_image, fake_label)
                    disc_loss = (disc_input_image_loss + disc_generated_image_loss) / 2 / discriminator_accumulation_steps
                
                discriminator_scaler.scale(disc_loss).backward()
                
                # 梯度累积
                if (index // settings.DISCRIMINATOR_UPDATE_FREQ) % discriminator_accumulation_steps == 0:
                    discriminator_scaler.step(discriminator_optimizer)
                    discriminator_scaler.update()
                    discriminator.zero_grad()
                
                total_disc_loss += disc_loss.item() * discriminator_accumulation_steps
        
        # 训练生成器
        with torch.amp.autocast(device_type=settings.DEVICE):
            generated_image = generator(input_image)
            disc_generated_image = discriminator(input_image, generated_image)
            
            if settings.USE_WGAN_GP:
                # WGAN-GP 生成器损失：最大化 E[D(fake)]
                generator_generated_image_loss = -torch.mean(disc_generated_image)
            else:
                # 标准 GAN 生成器损失
                generator_generated_image_loss = bce(disc_generated_image, torch.ones_like(disc_generated_image))
        
        # 使用组合损失（L1 + 感知损失），在 autocast 之外以避免类型不匹配
        if settings.USE_ENHANCED_LOSS:
            total_loss, l1, perceptual, color, texture = combined_loss_fn(generated_image, target_image)
        else:
            total_loss, l1, perceptual = combined_loss_fn(generated_image, target_image)
            color, texture = 0.0, 0.0
        
        generator_loss = (generator_generated_image_loss + total_loss) / accumulation_steps
        
        generator_scaler.scale(generator_loss).backward()
        
        # 梯度累积
        if (index + 1) % accumulation_steps == 0:
            generator_scaler.step(generator_optimizer)
            generator_scaler.update()
            generator.zero_grad()
        
        total_gen_loss += generator_loss.item() * accumulation_steps
        total_l1_loss += l1.item() * accumulation_steps
        total_perceptual_loss += perceptual.item() * accumulation_steps
        
        if settings.USE_ENHANCED_LOSS:
            total_color_loss += color.item() * accumulation_steps
            total_texture_loss += texture.item() * accumulation_steps
        
        # 定期清理GPU缓存
        if index % 10 == 0:
            if settings.DEVICE == 'cuda':
                torch.cuda.empty_cache()
            
            # 更新进度条
            if settings.USE_WGAN_GP:
                # WGAN-GP：判别器输出是 Wasserstein 距离，不需要 sigmoid
                loop.set_postfix(
                    disc_input_image=disc_real.mean().item() if 'disc_real' in locals() else 0,
                    disc_generated_image=disc_fake.mean().item() if 'disc_fake' in locals() else 0,
                )
            else:
                # 标准 GAN：判别器输出是概率，需要 sigmoid
                loop.set_postfix(
                    disc_input_image=torch.sigmoid(disc_input_image).mean().item() if 'disc_input_image' in locals() else 0,
                    disc_generated_image=torch.sigmoid(disc_generated_image).mean().item() if 'disc_generated_image' in locals() else 0,
                )
    
    # 计算平均损失
    average_gen_loss = total_gen_loss / len(loop)
    
    if settings.USE_WGAN_GP:
        # WGAN-GP：每个 batch 更新 CRITIC_ITERATIONS 次判别器
        average_disc_loss = total_disc_loss / (len(loop) * critic_iterations)
    else:
        # 标准 GAN：每 DISCRIMINATOR_UPDATE_FREQ 个 batch 更新一次判别器
        average_disc_loss = total_disc_loss / (len(loop) / settings.DISCRIMINATOR_UPDATE_FREQ)
    
    average_l1_loss = total_l1_loss / len(loop)
    average_perceptual_loss = total_perceptual_loss / len(loop)
    
    if settings.USE_ENHANCED_LOSS:
        average_color_loss = total_color_loss / len(loop)
        average_texture_loss = total_texture_loss / len(loop)
        return average_gen_loss, average_disc_loss, average_l1_loss, average_perceptual_loss, average_color_loss, average_texture_loss
    else:
        return average_gen_loss, average_disc_loss, average_l1_loss, average_perceptual_loss


def main() -> None:
    """
    这是用于训练模型的主函数。它还会保存模型检查点并生成评估用的图像示例。
    """
    import os
    
    # 创建用于保存统计信息的目录
    stats_dir = os.path.join(settings.BASE_DIRECTORY, 'stats')
    os.makedirs(stats_dir, exist_ok=True)
    
    # 初始化损失和学习率记录
    gen_losses = []
    disc_losses = []
    l1_losses = []
    perceptual_losses = []
    generator_lrs = []
    discriminator_lrs = []
    
    # 获取开始时间
    start_time = datetime.now()
    start_time = start_time.strftime("%m/%d/%Y, %H:%M:%S")
    # utilities.send_text_alert(f"Model training has started at {start_time}.", secret.TO_EMAIL_ADDRESS)
    
    # 开始训练
    discriminator = Discriminator(in_channels=settings.CHANNELS_IMG).to(settings.DEVICE)
    
    if settings.USE_LIGHTWEIGHT_GENERATOR:
        generator = LightweightGenerator(in_channels=settings.CHANNELS_IMG, features=settings.GENERATOR_FEATURES).to(settings.DEVICE)
    else:
        generator = Generator(in_channels=settings.CHANNELS_IMG, features=settings.GENERATOR_FEATURES).to(settings.DEVICE)
    
    discriminator_optimizer = optim.Adam(discriminator.parameters(), lr=settings.DISCRIMINATOR_LEARNING_RATE, betas=(0.5, 0.999),)
    generator_optimizer = optim.Adam(generator.parameters(), lr=settings.LEARNING_RATE, betas=(0.5, 0.999),)
    
    # BCE 损失仅用于标准 GAN
    BCE = nn.BCEWithLogitsLoss() if not settings.USE_WGAN_GP else None
    
    # 使用组合损失（L1 + 感知损失）
    if settings.USE_ENHANCED_LOSS:
        combined_loss_fn = EnhancedLoss(
            l1_lambda=settings.L1_LAMBDA,
            perceptual_lambda=settings.PERCEPTUAL_LAMBDA,
            color_lambda=settings.COLOR_LAMBDA,
            texture_lambda=settings.TEXTURE_LAMBDA,
            vgg_weights_path=settings.VGG_WEIGHTS_PATH
        )
    else:
        combined_loss_fn = CombinedLoss(
            l1_lambda=settings.L1_LAMBDA,
            perceptual_lambda=settings.PERCEPTUAL_LAMBDA,
            vgg_weights_path=settings.VGG_WEIGHTS_PATH
        )
    
    if settings.LOAD_MODEL:
        utilities.load_checkpoint(settings.CHECKPOINT_GEN, generator, generator_optimizer, settings.LEARNING_RATE)
        utilities.load_checkpoint(settings.CHECKPOINT_DISC, discriminator, discriminator_optimizer, settings.LEARNING_RATE)
    
    # 加载训练数据
    train_dataset = WatermarkDataset(root_directory=settings.TRAINING_DATA_DIRECTORY)
    train_loader = DataLoader(train_dataset, batch_size=settings.BATCH_SIZE, shuffle=True, num_workers=settings.NUM_WORKERS)
    
    # 根据设备类型创建相应的梯度缩放器
    if settings.DEVICE == 'cuda':
        generator_scaler = torch.amp.GradScaler('cuda')
        discriminator_scaler = torch.amp.GradScaler('cuda')
    else:
        # 对于MPS和CPU，使用通用的GradScaler（注意：某些旧版本PyTorch可能不支持MPS的混合精度）
        generator_scaler = torch.amp.GradScaler()
        discriminator_scaler = torch.amp.GradScaler()
    
    # 加载验证数据
    val_dataset = WatermarkDataset(root_directory=settings.VAL_DATA_DIRECTORY)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    
    # 根据配置选择不同的学习率调度器
    if settings.LR_SCHEDULER_TYPE == 'reduce_on_plateau':
        # 默认的基于损失的自适应衰减
        generator_scheduler = optim.lr_scheduler.ReduceLROnPlateau(generator_optimizer, 'min', patience=100, factor=0.5)
        discriminator_scheduler = optim.lr_scheduler.ReduceLROnPlateau(discriminator_optimizer, 'min', patience=100, factor=0.5)
    elif settings.LR_SCHEDULER_TYPE == 'step':
        # 阶梯式衰减
        generator_scheduler = optim.lr_scheduler.StepLR(generator_optimizer, step_size=settings.STEP_SIZE, gamma=settings.GAMMA)
        discriminator_scheduler = optim.lr_scheduler.StepLR(discriminator_optimizer, step_size=settings.STEP_SIZE, gamma=settings.GAMMA)
    elif settings.LR_SCHEDULER_TYPE == 'exponential':
        # 指数式衰减
        generator_scheduler = optim.lr_scheduler.ExponentialLR(generator_optimizer, gamma=settings.EXP_GAMMA)
        discriminator_scheduler = optim.lr_scheduler.ExponentialLR(discriminator_optimizer, gamma=settings.EXP_GAMMA)
    elif settings.LR_SCHEDULER_TYPE == 'cosine':
        # 余弦退火衰减
        generator_scheduler = optim.lr_scheduler.CosineAnnealingLR(generator_optimizer, T_max=settings.COSINE_T_MAX, eta_min=settings.COSINE_ETA_MIN)
        discriminator_scheduler = optim.lr_scheduler.CosineAnnealingLR(discriminator_optimizer, T_max=settings.COSINE_T_MAX, eta_min=settings.COSINE_ETA_MIN)
    elif settings.LR_SCHEDULER_TYPE == 'linear':
        # 线性衰减
        generator_scheduler = optim.lr_scheduler.LinearLR(generator_optimizer, start_factor=settings.LINEAR_START_FACTOR, end_factor=settings.LINEAR_END_FACTOR, total_iters=settings.LINEAR_TOTAL_ITERS)
        discriminator_scheduler = optim.lr_scheduler.LinearLR(discriminator_optimizer, start_factor=settings.LINEAR_START_FACTOR, end_factor=settings.LINEAR_END_FACTOR, total_iters=settings.LINEAR_TOTAL_ITERS)
    else:
        # 默认使用reduce_on_plateau
        print(f"警告: 未知的学习率调度器类型 '{settings.LR_SCHEDULER_TYPE}'，默认使用reduce_on_plateau")
        generator_scheduler = optim.lr_scheduler.ReduceLROnPlateau(generator_optimizer, 'min', patience=100, factor=0.5)
        discriminator_scheduler = optim.lr_scheduler.ReduceLROnPlateau(discriminator_optimizer, 'min', patience=100, factor=0.5)
    
    # 初始化Matplotlib在非交互式模式下运行
    plt.switch_backend('Agg')  # 使用非交互式后端，不弹出窗口
    loss_fig, loss_ax = plt.subplots(figsize=(12, 6))
    lr_fig, lr_ax = plt.subplots(figsize=(12, 6))
    
    # 定义绘图函数
    def update_plots(epoch):
        current_epochs = range(1, epoch + 2)
        
        # 更新损失曲线
        loss_ax.clear()
        loss_ax.plot(current_epochs, gen_losses[:epoch+1], 'b-', label='Generator Loss')
        loss_ax.plot(current_epochs, disc_losses[:epoch+1], 'r-', label='Discriminator Loss')
        loss_ax.plot(current_epochs, l1_losses[:epoch+1], 'g-', label='L1 Loss')
        loss_ax.plot(current_epochs, perceptual_losses[:epoch+1], 'm-', label='Perceptual Loss')
        loss_ax.set_title('Training Losses (Real-time)')
        loss_ax.set_xlabel('Epoch')
        loss_ax.set_ylabel('Loss')
        loss_ax.legend()
        loss_ax.grid(True)
        loss_ax.set_xlim(1, settings.NUM_EPOCHS)
        loss_fig.tight_layout()
        loss_fig.savefig(os.path.join(stats_dir, 'loss_curves_realtime.png'))
        
        # 更新学习率曲线
        lr_ax.clear()
        lr_ax.plot(current_epochs, generator_lrs[:epoch+1], 'b-', label='Generator Learning Rate')
        lr_ax.plot(current_epochs, discriminator_lrs[:epoch+1], 'r-', label='Discriminator Learning Rate')
        lr_ax.set_title('Learning Rates (Real-time)')
        lr_ax.set_xlabel('Epoch')
        lr_ax.set_ylabel('Learning Rate')
        lr_ax.set_yscale('log')  # 使用对数刻度更清晰地显示学习率变化
        lr_ax.legend()
        lr_ax.grid(True)
        lr_ax.set_xlim(1, settings.NUM_EPOCHS)
        lr_fig.tight_layout()
        lr_fig.savefig(os.path.join(stats_dir, 'learning_rate_curves_realtime.png'))
        
        # 在非交互式后端中不需要暂停，直接保存图表
    
    # 初始化早停相关变量
    early_stopping_counter = 0
    best_gen_loss = float('inf')
    best_l1_loss = float('inf')
    
    # 正常训练循环
    for epoch in range(settings.NUM_EPOCHS):
        # 获取当前学习率
        current_gen_lr = generator_optimizer.param_groups[0]['lr']
        current_disc_lr = discriminator_optimizer.param_groups[0]['lr']
        
        # 记录学习率
        generator_lrs.append(current_gen_lr)
        discriminator_lrs.append(current_disc_lr)
        
        # 训练一个epoch
        if settings.USE_ENHANCED_LOSS:
            total_gen_loss, total_disc_loss, total_l1_loss, total_perceptual_loss, total_color_loss, total_texture_loss = train_function(
                discriminator,
                generator,
                train_loader,
                discriminator_optimizer,
                generator_optimizer,
                combined_loss_fn,
                BCE,
                generator_scaler,
                discriminator_scaler
            )
        else:
            total_gen_loss, total_disc_loss, total_l1_loss, total_perceptual_loss = train_function(
                discriminator,
                generator,
                train_loader,
                discriminator_optimizer,
                generator_optimizer,
                combined_loss_fn,
                BCE,
                generator_scaler,
                discriminator_scaler
            )
        
        # 记录损失
        gen_losses.append(total_gen_loss)
        disc_losses.append(total_disc_loss)
        l1_losses.append(total_l1_loss)
        perceptual_losses.append(total_perceptual_loss)
        
        # 打印当前epoch的损失和学习率
        print(f"Epoch [{epoch+1}/{settings.NUM_EPOCHS}]")
        if settings.USE_ENHANCED_LOSS:
            print(f"Generator Loss: {total_gen_loss:.4f}, Discriminator Loss: {total_disc_loss:.4f}, L1 Loss: {total_l1_loss:.4f}, Perceptual Loss: {total_perceptual_loss:.4f}, Color Loss: {total_color_loss:.4f}, Texture Loss: {total_texture_loss:.4f}")
        else:
            print(f"Generator Loss: {total_gen_loss:.4f}, Discriminator Loss: {total_disc_loss:.4f}, L1 Loss: {total_l1_loss:.4f}, Perceptual Loss: {total_perceptual_loss:.4f}")
        print(f"Generator LR: {current_gen_lr:.6f}, Discriminator LR: {current_disc_lr:.6f}")
        print()
        
        # 早停检查
        if settings.EARLY_STOPPING_ENABLED:
            if settings.EARLY_STOPPING_MONITOR == 'l1_loss':
                monitor_loss = total_l1_loss
                best_loss = best_l1_loss
                monitor_name = 'L1 Loss'
            else:
                monitor_loss = total_gen_loss
                best_loss = best_gen_loss
                monitor_name = '生成器总损失'
            
            if monitor_loss < best_loss - settings.EARLY_STOPPING_DELTA:
                if settings.EARLY_STOPPING_MONITOR == 'l1_loss':
                    best_l1_loss = monitor_loss
                else:
                    best_gen_loss = monitor_loss
                early_stopping_counter = 0
                print(f"Early stopping: 找到了更好的模型，重置计数器。最佳{monitor_name}: {monitor_loss:.4f}")
            else:
                early_stopping_counter += 1
                print(f"Early stopping: 已无改善 {early_stopping_counter}/{settings.EARLY_STOPPING_PATIENCE} 轮（监控指标: {monitor_name}）")
                
            if early_stopping_counter >= settings.EARLY_STOPPING_PATIENCE:
                print(f"\n早停机制触发！训练在 {epoch+1} 轮后停止，没有观察到进一步的改善。")
                break
        
        if settings.SAVE_MODEL and epoch % settings.SAVE_CHECKPOINT_EVERY_EPOCH == 0:
            if settings.OVERWRITE_CHECKPOINTS:
                utilities.save_checkpoint(generator, generator_optimizer, filename=settings.CHECKPOINT_GEN)
                utilities.save_checkpoint(discriminator, discriminator_optimizer, filename=settings.CHECKPOINT_DISC)
            else:
                # 单独保存每个epoch
                import os
                from settings import CHECKPOINT_DIRECTORY
                disc_filename = os.path.join(CHECKPOINT_DIRECTORY, f'disc_epoch_{epoch}.pth.tar')
                gen_filename = os.path.join(CHECKPOINT_DIRECTORY, f'gen_epoch_{epoch}.pth.tar')
                utilities.save_checkpoint(generator, generator_optimizer, filename=gen_filename)
                utilities.save_checkpoint(discriminator, discriminator_optimizer, filename=disc_filename)
                # 同时保存为最新版本
                utilities.save_checkpoint(generator, generator_optimizer, filename=settings.CHECKPOINT_GEN)
                utilities.save_checkpoint(discriminator, discriminator_optimizer, filename=settings.CHECKPOINT_DISC)
        
        utilities.save_examples(generator, val_loader, epoch, folder=settings.EVALUATION_DIRECTORY)
        # 更新学习率
        if settings.LR_SCHEDULER_TYPE == 'reduce_on_plateau':
            # ReduceLROnPlateau 需要传入损失值
            generator_scheduler.step(total_gen_loss)
            discriminator_scheduler.step(total_gen_loss)
        else:
            # 其他调度器只需要调用 step() 方法
            generator_scheduler.step()
            discriminator_scheduler.step()
        
        # 实时更新图表
        if epoch % 10 == 0:  # 每10个epoch更新一次图表
            update_plots(epoch)

    # 训练循环结束后，保存最后一个epoch的模型
    if settings.SAVE_MODEL:
        if settings.OVERWRITE_CHECKPOINTS:
            utilities.save_checkpoint(generator, generator_optimizer, filename=settings.CHECKPOINT_GEN)
            utilities.save_checkpoint(discriminator, discriminator_optimizer, filename=settings.CHECKPOINT_DISC)
            print(f"训练结束，保存最终模型到: {settings.CHECKPOINT_GEN} 和 {settings.CHECKPOINT_DISC}")
        else:
            # 单独保存最后一个epoch
            import os
            from settings import CHECKPOINT_DIRECTORY
            final_epoch = settings.NUM_EPOCHS - 1
            disc_filename = os.path.join(CHECKPOINT_DIRECTORY, f'disc_epoch_{final_epoch}.pth.tar')
            gen_filename = os.path.join(CHECKPOINT_DIRECTORY, f'gen_epoch_{final_epoch}.pth.tar')
            utilities.save_checkpoint(generator, generator_optimizer, filename=gen_filename)
            utilities.save_checkpoint(discriminator, discriminator_optimizer, filename=disc_filename)
            # 同时保存为最新版本
            utilities.save_checkpoint(generator, generator_optimizer, filename=settings.CHECKPOINT_GEN)
            utilities.save_checkpoint(discriminator, discriminator_optimizer, filename=settings.CHECKPOINT_DISC)
            print(f"训练结束，保存最终模型到: {gen_filename}, {disc_filename} 和最新版本")

    # 初始化实时绘图
    plt.ion()  # 开启交互模式
    loss_fig, loss_ax = plt.subplots(figsize=(12, 6))
    lr_fig, lr_ax = plt.subplots(figsize=(12, 6))
    
    # 定义绘图函数
    def update_plots(epoch):
        current_epochs = range(1, epoch + 2)
        
        # 更新损失曲线
        loss_ax.clear()
        loss_ax.plot(current_epochs, gen_losses[:epoch+1], 'b-', label='Generator Loss')
        loss_ax.plot(current_epochs, disc_losses[:epoch+1], 'r-', label='Discriminator Loss')
        loss_ax.plot(current_epochs, l1_losses[:epoch+1], 'g-', label='L1 Loss')
        loss_ax.set_title('Training Losses (Real-time)')
        loss_ax.set_xlabel('Epoch')
        loss_ax.set_ylabel('Loss')
        loss_ax.legend()
        loss_ax.grid(True)
        loss_ax.set_xlim(1, settings.NUM_EPOCHS)
        loss_fig.tight_layout()
        loss_fig.savefig(os.path.join(stats_dir, 'loss_curves_realtime.png'))
        
        # 更新学习率曲线
        lr_ax.clear()
        lr_ax.plot(current_epochs, generator_lrs[:epoch+1], 'b-', label='Generator Learning Rate')
        lr_ax.plot(current_epochs, discriminator_lrs[:epoch+1], 'r-', label='Discriminator Learning Rate')
        lr_ax.set_title('Learning Rates (Real-time)')
        lr_ax.set_xlabel('Epoch')
        lr_ax.set_ylabel('Learning Rate')
        lr_ax.set_yscale('log')  # 使用对数刻度更清晰地显示学习率变化
        lr_ax.legend()
        lr_ax.grid(True)
        lr_ax.set_xlim(1, settings.NUM_EPOCHS)
        lr_fig.tight_layout()
        lr_fig.savefig(os.path.join(stats_dir, 'learning_rate_curves_realtime.png'))
        
        # 暂停一小段时间以更新图表
        plt.pause(0.1)
    
    # 生成并保存损失曲线
    epochs = range(1, settings.NUM_EPOCHS + 1)
    
    # 1. 损失曲线
    plt.figure(figsize=(12, 6))
    plt.plot(epochs, gen_losses, 'b-', label='Generator Loss')
    plt.plot(epochs, disc_losses, 'r-', label='Discriminator Loss')
    plt.plot(epochs, l1_losses, 'g-', label='L1 Loss')
    plt.title('Training Losses')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(stats_dir, 'loss_curves.png'))
    plt.close()
    
    # 2. 学习率曲线
    plt.figure(figsize=(12, 6))
    plt.plot(epochs, generator_lrs, 'b-', label='Generator Learning Rate')
    plt.plot(epochs, discriminator_lrs, 'r-', label='Discriminator Learning Rate')
    plt.title('Learning Rates')
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.yscale('log')  # 使用对数刻度更清晰地显示学习率变化
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(stats_dir, 'learning_rate_curves.png'))
    plt.close()
    
    # 3. 单独的损失曲线
    plt.figure(figsize=(12, 12))
    
    plt.subplot(4, 1, 1)
    plt.plot(epochs, gen_losses, 'b-')
    plt.title('Generator Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    
    plt.subplot(4, 1, 2)
    plt.plot(epochs, disc_losses, 'r-')
    plt.title('Discriminator Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    
    plt.subplot(4, 1, 3)
    plt.plot(epochs, l1_losses, 'g-')
    plt.title('L1 Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    
    plt.subplot(4, 1, 4)
    plt.plot(epochs, perceptual_losses, 'm-')
    plt.title('Perceptual Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(stats_dir, 'individual_loss_curves.png'))
    plt.close()
    
    # 保存统计数据到文件
    import json
    stats_data = {
        'generator_losses': gen_losses,
        'discriminator_losses': disc_losses,
        'l1_losses': l1_losses,
        'perceptual_losses': perceptual_losses,
        'generator_learning_rates': generator_lrs,
        'discriminator_learning_rates': discriminator_lrs,
        'epochs': list(epochs)  # 将range对象转换为列表，以便JSON序列化
    }
    
    with open(os.path.join(stats_dir, 'training_stats.json'), 'w') as f:
        json.dump(stats_data, f, indent=4)
    
    print(f"\n训练统计信息已保存到: {stats_dir}")
    print(f"- 损失曲线: loss_curves.png")
    print(f"- 学习率曲线: learning_rate_curves.png")
    print(f"- 单独损失曲线: individual_loss_curves.png")
    print(f"- 训练数据: training_stats.json")

    # 获取结束时间
    end_time = datetime.now()
    end_time = end_time.strftime("%m/%d/%Y, %H:%M:%S")
    # utilities.send_text_alert(f"Model training complete at {end_time}.", secret.TO_EMAIL_ADDRESS)

########################################
#              主代码                  #
########################################
if __name__ == "__main__":
    main()