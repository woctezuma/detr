import cv2
import os
import math
import glob
import json
import random
import datetime
import pathlib
import numpy as np
from PIL import Image
import argparse
from typing import List, Dict, Any

def gamma_correction(img, gamma):
    # テーブルを作成する。
    table = (np.arange(256) / 255) ** gamma * 255
    # [0, 255] でクリップし、uint8 型にする。
    table = np.clip(table, 0, 255).astype(np.uint8)

    return cv2.LUT(img, table)

def image_paste(source_image_name, source_image_dir, bb_height, bb_width, left, top, size, num, background_images, mode, gammas):
    # バックグラウンドの読み込み
    if (mode=='all') or (mode=='person'):
        k = random.randint(0, len(background_images)-1)
        background_image = background_images[k]
        bg_img = cv2.imread(background_image)
        bg_height, bg_width = bg_img.shape[:2]
    
    elif mode=='black':
        background_image = './sources/background/black_background.jpg'
        bg_img = cv2.imread(background_image)
        bg_height, bg_width = bg_img.shape[:2]

    # 貼り付け画像の読み込み
    paste_image_path = os.path.join(source_image_dir, source_image_name)
    img = cv2.imread(paste_image_path)
    height, width = img.shape[:2]

    #明るさ調整(スマホと人の画像のみの明るさを調整する場合はこちらを使う)
    if (mode=='person') or (mode=='black'):
      img = gamma_correction(img, gammas[n])

    # サイズの決定(スマホの短い方に合わせる)
    ratio = size / min(bb_height, bb_width)
    resized_height = int(height * ratio)
    resized_width = int(width * ratio)
    resized_img = cv2.resize(img, dsize=(resized_width,resized_height))

    resized_top = int(top*ratio)
    resized_left = int(left*ratio)
    resized_bb_height = int(bb_height*ratio)
    resized_bb_width = int(bb_width*ratio)

    bg_region = np.empty(4)
    paste_region = np.empty(4)

    # 高さがバックグラウンドより大きい場合、バックグラウンド以下になるように切り出す
    while resized_height > 480:
      h0 = random.randint(0, resized_top)
      h1 = random.randint(resized_top+resized_bb_height+5, resized_height)

      resized_img = resized_img[h0:h1]
      
      resized_height = resized_img.shape[0]
      resized_top -= h0

    # 幅がバックグラウンドより大きい場合、バックグラウンド以下になるように切り出す
    while resized_width >640:
      w0 = random.randint(0, resized_left)
      w1 = random.randint(resized_left+resized_bb_width+5, resized_width)

      resized_img = resized_img[:,w0:w1]
      
      resized_width = resized_img.shape[1]
      resized_left -= w0

    # 貼り付ける座標を決める
    pasted_top = random.randint(0, bg_height-resized_height)
    pasted_left = random.randint(0, bg_width-resized_width)

    # 貼り付け
    bg_img[pasted_top:pasted_top+resized_height, pasted_left:pasted_left+resized_width] = resized_img

    # 明るさ調整(背景も全て明るさを調整する場合はこちらを使う)
    if mode=='all':
      bg_img = gamma_correction(bg_img, gammas[n])

    xmin = pasted_left + resized_left
    ymin = pasted_top + resized_top
    xmax = xmin + resized_bb_width
    ymax = ymin + resized_bb_height

    bbox = [int(xmin), int(ymin), int(xmax-xmin), int(ymax-ymin)]

    file_name = mode + '_' + str(size).zfill(3) + '_' + str(num).zfill(7)+'.jpg'

    return bg_img, file_name, bbox

def append_coco(pasted_image_name, coco_data, bbox, i):
    image_dic = {
        "file_name": pasted_image_name,
        "height": None,
        "width": None,
        "id": i
    }
    annotation_dic = {
        "segmentation": [[bbox[0], bbox[1], bbox[0], (bbox[1]+bbox[3]), (bbox[0]+bbox[2]), (bbox[1]+bbox[3]), (bbox[0]+bbox[2]), bbox[1]]],
        "area": float(bbox[2]*bbox[3]),
        "iscrowd": 0,
        "image_id": i,
        "bbox": bbox,
        "category_id": 77,
        "id": i+10000000
    }
    coco_data["images"].append(image_dic)
    coco_data["annotations"].append(annotation_dic)
    
        
if __name__=="__main__":
    parser = argparse.ArgumentParser(description=
                                    """
    ============================================================================================
    カメラ検知用のデータセットを生成してCOCO formatで保存します.
    データの生成方法はall, person, blackの三つ
    all: 背景画像と貼り付け画像のどちらもガンマ補正で暗くする
    person: 貼り付け画像のみを暗くする
    black: 黒い背景を使う
    デフォルトでは1枚の元画像に対して各サイズallが10枚, personが10枚, blackが10枚の30枚生成される.
    データセットのサイズは元画像の数の300倍になる.
    ============================================================================================
    """, formatter_class=argparse.RawTextHelpFormatter)

    parser.add_argument('-p', '--source_json_path', type=str, help='元画像のjsonのpath')
    parser.add_argument('-d', '--source_image_dir', type=str, help='元画像があるディレクトリ')
    parser.add_argument('-t', '--train_save_dir', type=str, help='生成したトレーニングデータ画像を保存するディレクトリ')
    parser.add_argument('-v', '--val_save_dir', type=str, help='生成した検証データ画像を保存するディレクトリ')
    args = parser.parse_args()
    
    json_open = open(args.source_json_path, 'r')
    source_json = json.load(json_open)
    gammas=np.arange(1, 2, 0.1)
    
    background_images = glob.glob('./sources/zoom_background/*.jpg')
    background_images.sort()
    
    train_coco = {
        "images": [],
        "annotations": [],
        "categories": {
            'supercategory': 'electronic',
            'id': 77,
            'name': "cell phone"
            }
    }
    
    val_coco = {
        "images": [],
        "annotations": [],
        "categories": {
            'supercategory': 'electronic',
            'id': 77,
            'name': "cell phone"
            }
    }

    random.seed(0)
    #欲しい長辺サイズのリスト
    size_list = [20,30,40,50,60,70,80,90,100,110]
    
    os.makedirs(args.train_save_dir, exist_ok=True)
    os.makedirs(args.val_save_dir, exist_ok=True)
    i = 0
    try:
        for mode in ['all', 'person', 'black']:
            for phone_size in size_list:
                for image_dic, ann_dic in zip(source_json["images"], source_json["annotations"]):
                    source_image_name = image_dic["file_name"]
                    left = ann_dic["bbox"][0]
                    top = ann_dic["bbox"][1]
                    bb_width = ann_dic["bbox"][2]
                    bb_height = ann_dic["bbox"][3]
                    n = 0
                    while n<10:
                        pasted_image, pasted_image_name, bbox = image_paste(source_image_name, 
                                                                            args.source_image_dir, 
                                                                            bb_height, bb_width, left, top, 
                                                                            phone_size, 
                                                                            i, 
                                                                            background_images,
                                                                            mode,
                                                                            gammas)
                        if np.random.binomial(1, 0.9, 1):
                            cv2.imwrite(os.path.join(args.train_save_dir, pasted_image_name), pasted_image)
                            append_coco(pasted_image_name, train_coco, bbox, i)
                        else:
                            cv2.imwrite(os.path.join(args.val_save_dir, pasted_image_name), pasted_image)
                            append_coco(pasted_image_name, val_coco, bbox, i)
                        i += 1
                        n += 1
                        
                print('success generate size: ', phone_size)
            
            print('success generate mode: ', mode)
            
                    
    except KeyboardInterrupt:
        train_json = json.dumps(train_coco, indent=4)
        with open('annotations/custom_train.json', 'w') as f:
            f.write(train_json)
        
        val_json = json.dumps(val_coco, indent=4)
        with open('annotations/custom_val.json', 'w') as f:
            f.write(val_json)
    
    train_json = json.dumps(train_coco, indent=4)
    with open('annotations/custom_train.json', 'w') as f:
        f.write(train_json)
    
    val_json = json.dumps(val_coco, indent=4)
    with open('annotations/custom_val.json', 'w') as f:
        f.write(val_json)