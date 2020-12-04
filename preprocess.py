# This preprocessing portion of the code is provided by foamliu on his github repo
# https://github.com/foamliu/Car-Recognition/blob/master/pre-process.py

import os
import random
import shutil
import tarfile
from tqdm import tqdm
import cv2 as cv
import numpy as np
import pandas as pd

def ensure_folder(folder):
    if not os.path.exists(folder):
        os.makedirs(folder)


if __name__ == '__main__':
    # parameters
    img_width, img_height = 224, 224

    df = pd.read_csv('data/train.csv')
    bbox = np.stack(df['bbox'].apply(lambda x: np.fromstring(x[1:-1], sep=',')))
    for i, column in enumerate(['x_min', 'y_min', 'w_box', 'h_box']):
        df[column] = bbox[:, i]
    # print(df.info())
    df.width = df.width.astype('float64')
    df.height = df.height.astype('float64')
    # print(df.info())

    df['class'] = 0  # object class for use by yolo all objects are wheat so class 0
    df['x_center_norm'] = ((df.x_min + 0.5 * df.w_box) / df.width).round(5)
    df['y_center_norm'] = ((df.y_min + 0.5 * df.h_box) / df.height).round(5)
    df['width_norm'] = (df.w_box / df.width).round(5)
    df['height_norm'] = (df.h_box / df.height).round(5)
    print(df.info())
    id_nr = df.image_id.unique()[0]
    for id_nr in tqdm(df.image_id.unique()):
        df[df.image_id == id_nr].iloc[:, 9:].to_csv(r'./data/labels/train/' + id_nr + r'.txt', sep=' ', index=False, header=False)
