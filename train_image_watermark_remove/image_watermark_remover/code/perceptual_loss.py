"""
这个模块包含了感知损失函数,用于保持生成图像的纹理和结构细节。
"""

import torch
import torch.nn as nn
import torchvision.models as models


class VGGPerceptualLoss(nn.Module):
    """基于VGG网络的感知损失函数"""
    
    def __init__(self, feature_layers=[3, 8, 15, 22], weights=[1.0, 1.0, 1.0, 1.0], vgg_weights_path=None):
        """
        初始化VGG感知损失
        
        参数:
            feature_layers: 要使用的VGG特征层索引
            weights: 各层损失的权重
            vgg_weights_path: VGG模型权重文件路径（如果为None，则从官方下载）
        """
        super(VGGPerceptualLoss, self).__init__()
        
        if vgg_weights_path is not None:
            import os
            
            # 检查文件是否存在
            if os.path.exists(vgg_weights_path):
                # 文件存在，直接加载
                vgg = models.vgg16(weights=None).features
                state_dict = torch.load(vgg_weights_path, map_location='cpu')
                
                if 'features.0.weight' in state_dict:
                    features_state_dict = {}
                    for key, value in state_dict.items():
                        if key.startswith('features.'):
                            new_key = key.replace('features.', '')
                            features_state_dict[new_key] = value
                    vgg.load_state_dict(features_state_dict)
                else:
                    vgg.load_state_dict(state_dict)
            else:
                # 文件不存在，从官方下载并保存
                print(f"VGG模型文件不存在: {vgg_weights_path}")
                print("正在从官方下载VGG16模型...")
                
                # 下载模型
                vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features
                
                # 保存模型
                os.makedirs(os.path.dirname(vgg_weights_path), exist_ok=True)
                # 保存完整的模型权重
                full_vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
                torch.save(full_vgg.state_dict(), vgg_weights_path)
                print(f"VGG模型已下载并保存到: {vgg_weights_path}")
        else:
            # 直接从官方下载
            vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features
        
        self.feature_extractor = nn.Sequential()
        self.feature_layers = feature_layers
        self.weights = weights
        
        current_layer = 0
        target_layer = 0
        
        for layer in vgg.children():
            self.feature_extractor.add_module(str(current_layer), layer)
            
            if current_layer in feature_layers:
                target_layer += 1
                if target_layer == len(feature_layers):
                    break
            
            current_layer += 1
        
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        
        self.feature_extractor.eval()
        
        # 将VGG特征提取器转换为float32以避免混合精度类型不匹配
        self.feature_extractor = self.feature_extractor.float()
        
        self.mse_loss = nn.MSELoss()
        
        # 注册前向钩子来收集中间层特征
        self.features = {}
        def get_features(name):
            def hook(model, input, output):
                self.features[name] = output
            return hook
        
        # 为指定的层注册钩子
        for layer_idx in feature_layers:
            self.feature_extractor[layer_idx].register_forward_hook(get_features(layer_idx))
    
    def forward(self, x, y):
        """
        计算感知损失
        
        参数:
            x: 生成的图像, 范围 [-1, 1]
            y: 目标图像, 范围 [-1, 1]
            
        返回:
            感知损失值
        """
        x_normalized = self._normalize(x)
        y_normalized = self._normalize(y)
        
        # 禁用自动混合精度，使用float32进行VGG特征提取
        device_type = 'cuda' if x_normalized.is_cuda else 'cpu'
        with torch.amp.autocast(device_type=device_type, enabled=False):
            x_normalized = x_normalized.float()
            y_normalized = y_normalized.float()
            
            # 清空特征缓存
            self.features = {}
            
            # 确保VGG特征提取器使用float32
            with torch.no_grad():
                _ = self.feature_extractor(x_normalized)
                x_features_list = [self.features[layer_idx] for layer_idx in self.feature_layers]
                
                self.features = {}
                _ = self.feature_extractor(y_normalized)
                y_features_list = [self.features[layer_idx] for layer_idx in self.feature_layers]
        
        loss = 0.0
        for i, (x_feat, y_feat) in enumerate(zip(x_features_list, y_features_list)):
            loss += self.weights[i] * self.mse_loss(x_feat, y_feat)
        
        return loss
    
    def _normalize(self, x):
        """将图像从 [-1, 1] 归一化到 ImageNet 的 [0, 1] 范围"""
        return (x + 1.0) / 2.0


class MultiScalePerceptualLoss(nn.Module):
    """多尺度感知损失,结合不同分辨率的特征"""
    
    def __init__(self, vgg_weights_path=None):
        super(MultiScalePerceptualLoss, self).__init__()
        
        self.vgg_loss = VGGPerceptualLoss(
            feature_layers=[3, 8, 15, 22],
            weights=[1.0, 1.0, 1.0, 1.0],
            vgg_weights_path=vgg_weights_path
        )
    
    def forward(self, x, y):
        """
        计算多尺度感知损失
        
        参数:
            x: 生成的图像
            y: 目标图像
            
        返回:
            感知损失值
        """
        loss = self.vgg_loss(x, y)
        
        return loss


class CombinedLoss(nn.Module):
    """组合损失函数,包含L1损失和感知损失"""
    
    def __init__(self, l1_lambda=100.0, perceptual_lambda=10.0, vgg_weights_path=None):
        """
        初始化组合损失
        
        参数:
            l1_lambda: L1损失的权重
            perceptual_lambda: 感知损失的权重
            vgg_weights_path: VGG模型权重文件路径（如果为None，则从官方下载）
        """
        super(CombinedLoss, self).__init__()
        
        self.l1_loss = nn.L1Loss()
        self.perceptual_loss = MultiScalePerceptualLoss(vgg_weights_path=vgg_weights_path)
        self.l1_lambda = l1_lambda
        self.perceptual_lambda = perceptual_lambda
    
    def forward(self, x, y):
        """
        计算组合损失
        
        参数:
            x: 生成的图像
            y: 目标图像
            
        返回:
            总损失值, L1损失, 感知损失
        """
        # 确保VGG特征提取器在正确的设备上
        device = x.device
        self.perceptual_loss.vgg_loss.feature_extractor = self.perceptual_loss.vgg_loss.feature_extractor.to(device)
        
        l1 = self.l1_loss(x, y)
        perceptual = self.perceptual_loss(x, y)
        
        total_loss = self.l1_lambda * l1 + self.perceptual_lambda * perceptual
        
        return total_loss, l1, perceptual