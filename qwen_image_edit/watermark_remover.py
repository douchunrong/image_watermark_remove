import os
import torch
from PIL import Image
from modelscope import QwenImageEditPlusPipeline

pipeline = QwenImageEditPlusPipeline.from_pretrained("/data/qwen/models", torch_dtype=torch.bfloat16)
print("pipeline loaded")

pipeline.to('cuda')
pipeline.set_progress_bar_config(disable=None)
image1 = Image.open("/data/data/input/KYC_page_1.png")
# image2 = Image.open("input2.png")
prompt = "去除文档图片中的水印，保持文档文字绝对清晰锐利，笔画完整无缺失，字体边缘清晰，字符间距正常，图像高清细节完整，放大后文字依然清晰可见，文档内容完全可读。"
inputs = {
    "image": [image1],
    "prompt": prompt,
    "generator": torch.manual_seed(0),
    "true_cfg_scale": 8.0,
    "negative_prompt": "模糊，文字粘连，笔画缺失，伪影，重影，模糊边缘，字体变形，字符残缺，清晰度低，细节丢失",
    "num_inference_steps": 100,
    "guidance_scale": 10.0,
    "num_images_per_prompt": 1,
    "sampler_name": "euler_a",
}
with torch.inference_mode():
    output = pipeline(**inputs)
    output_image = output.images[0]
    output_image.save("output_image_edit_2511.png")
    print("image saved at", os.path.abspath("output_image_edit_2511.png"))

