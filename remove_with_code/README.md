# 图片去水印工具

本工具实现了两种简单的图片去水印方法，适用于白色背景上的灰色水印图片（如文档图片）。

## 功能介绍

### 1. OpenCV + Numpy方法
- 使用线性转换公式去除水印
- 原理：通过调整图片的亮度和对比度，使水印消失
- 公式：`new_pixel = 1.4057577998008846 * old_pixel - 38.33089999653017`

### 2. PIL + itertools方法
- 逐个像素点处理
- 原理：将像素值总和超过阈值的像素点设置为白色
- 默认阈值：600（适用于RGB各通道值约为200的灰色水印）

## 依赖安装

```bash
pip install -r requirements.txt
```

依赖项：
- opencv-python: 用于图像处理
- numpy: 用于数值计算
- pillow: 用于图像处理

## 使用方法

1. 将需要处理的图片（如test.png）放在当前目录
2. 运行main.py文件
3. 处理后的图片将保存在当前目录

### 示例

```bash
python main.py
```

### 自定义设置

在main.py文件中，您可以修改以下参数：

```python
input_image = 'test.png'      # 输入图片路径
output_opencv = 'removed_opencv.png'  # OpenCV方法输出路径
output_pil = 'removed_pil.png'        # PIL方法输出路径
```

对于PIL方法，您还可以调整阈值：

```python
remove_watermark_pil(input_image, output_pil, threshold=650)  # 调整阈值为650
```

## 注意事项

1. 本工具仅适用于白色背景上的灰色水印图片
2. 对于其他类型的水印（如彩色水印、复杂背景水印），效果可能不佳
3. 使用前请确保测试图片存在于当前目录

## 参考资料

- [利用Python去除图片水印，太神奇了！](https://zhuanlan.zhihu.com/p/401075119)
- [How to remove watermark background in image Python](https://stackoverflow.com/questions/50792812/how-to-remove-watermark-background-in-image-python?answertab=oldest#tab-top)