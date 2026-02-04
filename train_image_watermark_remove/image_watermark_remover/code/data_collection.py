"""
这个模块从 https://unsplash.com/ 收集大量无水印图片。然后为每张图片创建带水印的副本，并将两张图片合并为一张用于训练的数据图片。

注意：由于API限制，每次搜索只能提供30张图片。但Unsplash API每小时允许最多5000次请求。

注意：某些功能已不再使用。在项目开发过程中，我发现了更优的方法和技巧来改进代码效率。例如，最初我使用Unsplash API下载图片，但这效率不高且文件较大。后来我改用Unsplash LITE数据集，可以更快地获取更多更小尺寸的图片。
"""

import os
import shutil
import requests
import random
import time
from datetime import datetime
import pandas as pd
from tqdm import tqdm
from PIL import Image, ImageDraw, ImageFont
from io import BytesIO

import settings
import secret
from utilities import send_text_alert



########################################
#              Functions               #
########################################
def check_directory(directory: str) -> None:
    """检查目录是否存在，如果不存在则创建该目录。

    参数：
        directory (str): 需要检查的目录路径，必须为字符串格式
    """
    current_directory = os.getcwd()
    output_directory = current_directory + '/' + directory
    if not os.path.isdir(output_directory):
        os.mkdir(output_directory)


def collect_images_from_dataset(photo_url: str, filename: str) -> None:
    """使用Unsplash数据集收集图片。该数据集中包含每张图片的动态链接，通过这些链接下载的图片会自动裁剪为600x600像素的标准尺寸，
    既可以加快下载速度，又能保证所有图片尺寸一致。

    参数：
        photo_url (str): 来自Unsplash数据集的图片动态URL
        filename (str): 保存图片时使用的文件名
    """
    try:
        image_bytes = requests.get(f"{photo_url}?fit=crop&w=600&h=600", timeout=30)
    
    except requests.exceptions.ConnectTimeout:
        with open("errors.txt", 'a') as f_obj:
            f_obj.write(f"{filename}, 连接超时，无法连接到图片\n")
        
    except requests.exceptions.ReadTimeout:
        with open("errors.txt", 'a') as f_obj:
            f_obj.write(f"{filename}, 响应超时，无法下载图片\n")
        
    # print(image_bytes.status_code)
    image_bytes = image_bytes.content
    image_stream = BytesIO(image_bytes)
    image = Image.open(image_stream)
    
    image.save(settings.ORIGINAL_IMAGE_DIRECTORY + '/' + filename + '.png')



def create_image_train_data(input_file: str, watermark_text: str, font_size: 10):
    """将原始图片创建为训练数据图片，左侧是原始无水印图片，右侧是带水印版本。新图片保存到训练数据目录中。

    参数：
        input_file (str): 原始图片文件名
        watermark_text (str): 水印使用的文本内容
        font_size (int): 水印文字的字体大小
    """
    try:
        # 打开原始图片
        image = Image.open(settings.ORIGINAL_IMAGE_DIRECTORY + "/" + input_file).convert('RGBA')
        text_obj = Image.new('RGBA', image.size, (255, 255, 255, 0))
        font = ImageFont.truetype('arial.ttf', font_size)
        
        # 创建水印层
        draw_obj = ImageDraw.Draw(text_obj)
        
        # 添加水印
        width, height = image.size
        
        y = 200
        for i in range(10):
            x = random.randint(0, width)
            y += random.randrange(0, int(height / 8), 19) + random.randint(0, 100)
            draw_obj.text((x, y), watermark_text, fill=(255, 255, 255, 175), font=font)
            
        # 合并原始图片和水印层
        watermarked_image = Image.alpha_composite(image, text_obj)
        
        # 创建新图片并粘贴两张图片
        new_image = Image.new('RGBA', (image.width + watermarked_image.width, image.height))
        new_image.paste(image, (0, 0))
        new_image.paste(watermarked_image, (image.width, 0))
        
        # 保存新图片
        new_image.save(settings.TRAINING_DATA_DIRECTORY + "/" + input_file)
    
    except:
        with open("errors.txt", 'a') as f_obj:
            f_obj.write(f"{input_file}, 图片创建错误，无法生成训练数据图片\n")



def collect_images(query: str) -> None:
    """这个函数不再使用。
    
    最初实现的版本，通过搜索关键词下载Unsplash API返回的前30张图片。图片保存到settings.py中ORIGINAL_IMAGE_DIRECTORY变量指定的目录。

    参数：
        query (str): 搜索关键词，例如“冲浪”或“美食”
    """
    # 清理查询字符串，准备用于URL
    query = query.strip().replace(" ", "-")
    
    # 使用Unsplash API进行搜索的URL
    api_url = f'https://api.unsplash.com/search/photos/?per_page=30&query={query}&client_id={secret.CLIENT_ID}'
    
    # 获取搜索结果的JSON数据
    r = requests.get(api_url)
    json_data = r.json()
    
    # 遍历搜索结果，找到图片URL并保存
    for index, image in enumerate(json_data['results']):
        image_url = image['urls']['raw']
        image_name = f"{query}_original_{index}.png"
        
        # 保存图片
        try:
            with open(settings.ORIGINAL_IMAGE_DIRECTORY + "/" + image_name, 'wb') as f_obj:
                r_image =  requests.get(image_url)
                f_obj.write(r_image.content)
        except:
            print("无法保存图片。")

        

def create_watermarked_image(filename: str, text: str, font_size=100)-> None:
    """这个函数不再使用。
    
    为原始图片创建带水印的副本并保存到settings.py中WATERMARKED_IMAGE_DIRECTORY变量指定的目录。

    参数：
        filename (str): 无水印图片的文件名
        text (str): 水印使用的文本，例如“shutterstock”
        font_size (int, 可选): 水印文字的字体大小，默认为100
    """
    # 创建带水印图片的文件名
    watermarked_filename = filename.replace("original", "watermarked")
    
    # 打开原始图片
    try:
        image = Image.open(settings.ORIGINAL_IMAGE_DIRECTORY + "/" + filename).convert('RGBA')
        text_obj = Image.new('RGBA', image.size, (255, 255, 255, 0))
        font = ImageFont.truetype('arial.ttf', font_size)
        
        # 创建水印层
        draw_obj = ImageDraw.Draw(text_obj)
        
        # 添加水印
        width, height = image.size
        
        y = 200
        for i in range(10):
            x = random.randint(0, width)
            y += random.randrange(0, int(height / 8), 19) + random.randint(0, 100)
            draw_obj.text((x, y), text, fill=(255, 255, 255, 175), font=font)
            
        # 合并原始图片和水印层
        watermarked_image = Image.alpha_composite(image, text_obj)
        watermarked_image.save(settings.WATERMARKED_IMAGE_DIRECTORY + "/" + watermarked_filename)
    except:
        pass



def combine_images(filename: str) -> None:
    """这个函数不再使用。
    
    将原始图片和带水印图片合并为一张训练数据图片，两张图片水平排列。新图片保存到settings.py中TRAINING_DATA_DIRECTORY变量指定的目录。

    参数：
        filename (str): 带水印图片的文件名
    """
    # 创建输出文件名
    original_filename = filename.replace("watermarked", "original")
    watermarked_filename = filename
    output_filename = original_filename.replace("original_", "")
    
    try:
        # 打开两张待合并的图片
        image_1 = Image.open(settings.ORIGINAL_IMAGE_DIRECTORY + "/" + original_filename)
        image_2 = Image.open(settings.WATERMARKED_IMAGE_DIRECTORY + "/" + watermarked_filename)
        
        # 创建新图片并粘贴两张图片
        new_image = Image.new('RGBA', (image_1.width + image_2.width, image_1.height))
        new_image.paste(image_1, (0, 0))
        new_image.paste(image_2, (image_1.width, 0))
        
        # 保存新图片
        new_image.save(settings.TRAINING_DATA_DIRECTORY + "/" + output_filename)
    except:
        pass




########################################
#              Main Code               #
########################################
needed_directories = [settings.ORIGINAL_IMAGE_DIRECTORY,
                      settings.TRAINING_DATA_DIRECTORY,
                      settings.VAL_DATA_DIRECTORY,
                      settings.CHECKPOINT_DIRECTORY,
                      settings.EVALUATION_DIRECTORY]

watermark_texts = ["Watermark.com", "Resplash.com", "Younivate.com",
                   "Lonprox.com", "shutterstock", "FalconStocks", 
                   "Guardians.com", "Youniworks.com", "OtterBox.com", "TopGun"]

# 检查并创建所需的目录
for directory in tqdm(needed_directories, desc="Checking Directories"):
    check_directory(directory)
    
# 使用Unsplash数据集创建DataFrame，只保留需要的字段
df = pd.read_csv(
    "../data/unsplash_dataset/photos.tsv000",
    sep="\t",
    header=0
)

df = df[['photo_id', 'photo_image_url']]

# 下载原始裁剪后的图片
for i in tqdm(range(settings.TOTAL_NUM_OF_IMAGES + 1), desc="Downloading original images", total=settings.TOTAL_NUM_OF_IMAGES + 1):
    try:
        image_url = df['photo_image_url'][i]
        image_name = df['photo_id'][i]
        collect_images_from_dataset(image_url, image_name)
        if i % 1000 == 0:
            time.sleep(5)
    except:
        with open("errors.txt", 'a') as f_obj:
            f_obj.write(f"{image_name}, 未知错误，无法下载图片\n")
        

# 发送进度更新
current_time = datetime.now()
current_time = current_time.strftime("%m/%d/%Y, %H:%M:%S")
send_text_alert(f"图片下载完成。{current_time} 开始创建数据集。", secret.TO_EMAIL_ADDRESS)

# 创建训练数据图片并保存到训练目录
original_files = os.listdir(settings.ORIGINAL_IMAGE_DIRECTORY)

for image_file in tqdm(original_files, desc="Creating training images", total=len(original_files)):
    watermark_text =  random.choice(watermark_texts)
    create_image_train_data(image_file, watermark_text, font_size=20)

# 将数据分为训练集和验证集（80%训练，20%验证）
total_data = os.listdir(settings.TRAINING_DATA_DIRECTORY)
val_quantity = int(0.2 * len(total_data))
val_files = random.sample(total_data, val_quantity)

for val_file in tqdm(val_files, desc="Splitting data", total=len(val_files)):
    shutil.move(settings.TRAINING_DATA_DIRECTORY + "/" + val_file,
                settings.VAL_DATA_DIRECTORY + "/" + val_file)


# 发送完成通知
end_time = datetime.now()
end_time = end_time.strftime("%m/%d/%Y, %H:%M:%S")
send_text_alert(f"'data_collection.py' 在 {end_time} 完成！数据集已准备好用于训练。", secret.TO_EMAIL_ADDRESS)




# ################################################################################
# # Ths code below is my old method of creating the data for training.           #
# ################################################################################

# required_directories = [settings.ORIGINAL_IMAGE_DIRECTORY,
#                         settings.WATERMARKED_IMAGE_DIRECTORY,
#                         settings.TRAINING_DATA_DIRECTORY,
#                         settings.VAL_DATA_DIRECTORY,
#                         settings.CHECKPOINT_DIRECTORY]

# search_queries = ["surfing", "san diego", "food", "wildlife", "dog", "skyline",
#                   "bridge", "alaska", "nature", "marine life", "abstract",
#                   "technologies", "aerial images", "buildings", "education", 
#                   "holidays", "objects", "interior", "miscellaneous", "outdoors",
#                   "people", "seasons", "arabic", "weather", "coast guard",
#                   "us army", "sports", "transport", "boats", "computers",
#                   "medical", "electric", "smile", "windsurf", "fitness"]

# watermark_texts = ["Watermark.com", "Resplash.com", "Younivate.com",
#                    "Lonprox.com", "shutterstock", "FalconStocks", 
#                    "Guardians.com", "Youniworks.com", "OtterBox.com", "TopGun"]


# # Checking and making the required directories.
# for directory in tqdm(required_directories, desc="Checking Directories"):
#     check_directory(directory)


# # Getting images needed.
# for index, search_query in enumerate(tqdm(search_queries, desc="Downloading Images")):
#     collect_images(search_query)
    
#     # Adding delays to that the API doesn't receive requests too fast. 
#     if index % 10 == 0:
#         time.sleep(30)
#     else:
#         time.sleep(1)


# # Getting a list of all original images.
# original_image_files = os.listdir(settings.ORIGINAL_IMAGE_DIRECTORY)

# # Creating watermarked image files.
# for image_file in tqdm(original_image_files, desc="Adding Watermarks"):
#     watermark_text = random.choice(watermark_texts)
#     create_watermarked_image(image_file, watermark_text)

# # Getting a list of all watermarked images.
# watermarked_image_files = os.listdir(settings.WATERMARKED_IMAGE_DIRECTORY)

# # Creating data image files.
# for image_file in tqdm(watermarked_image_files, desc="Combining Images"):
#     combine_images(image_file)


# # Split up data into train and val data.
# total_data = os.listdir(settings.TRAINING_DATA_DIRECTORY)

# # Creating 80%-20% split of data and moving the 20% to the val folder.
# val_quantity = int(0.2 * len(total_data))
# val_data = random.sample(total_data, val_quantity)

# for val_file in tqdm(val_data, desc="Splitting Data"):
#     shutil.move(settings.TRAINING_DATA_DIRECTORY + "/" + val_file,
#                 settings.VAL_DATA_DIRECTORY + "/" + val_file)