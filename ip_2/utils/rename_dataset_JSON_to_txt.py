import json
import os
import re
import shutil  # 用於複製檔案

# 將影像側別的對應關係存入字典
new_sides = {
    'AP0': 'AP',
    'LA0': 'LA',
    'LAT0': 'LA',
    'LAT20': 'LA',
    'OB0': 'AP',
    'RAP0': 'R_AP',
    'RLA0': 'R_LA',
    'SC0': 'AP'
}

# 正則表達式模式，用於解析檔案名稱
pattern = r'^(\d+).?([LR])?.*[ -](\S+)\.json'


src_folder = '/home/yumi/image_processing/scaphoid_fracture_detection/ip_homework_data/fracture_detection/annotations'  
dest_folder = '/home/yumi/image_processing/scaphoid_fracture_detection/ip_2/custom_dataset_txt_final/fracture_detection/annotations' 


def rename_and_copy_images(src_folder, dest_folder):
    if not os.path.exists(dest_folder): 
        os.makedirs(dest_folder)
        
    # Get a list of files in the directory
    files = [f for f in os.listdir(dest_folder) if os.path.isfile(os.path.join(dest_folder, f))]

    # Print the number of files
    print(f"Number of files: {len(files)}")
    
    file_num = 0
    for filename in os.listdir(src_folder):  
        file_num += 1
        if filename.endswith('.json'):  
            match = re.search(pattern, filename)
            if match:
                number, hand, side = match.groups()
                if side in new_sides:  # 確保 side 能被字典匹配
                    new_side = new_sides[side]
                    # 建立新檔案名稱
                    new_filename = f'{number}_{new_side}.txt' if hand is None else f'{number}_{hand}_{new_side}.txt'
                    # 完整路徑
                    src_filepath = os.path.join(src_folder, filename)
                
                    # 指定儲存為 txt 檔案的路徑
                    txt_file_path = os.path.join(dest_folder, new_filename)
          
                            
                
                    # 打開並讀取 JSON 檔案
                    with open(src_filepath, 'r') as json_file:
                        data = json.load(json_file)
                        # 提取 "name" 的資料
                        name = data[0]["name"]
                        bbox = data[0]["bbox"]
                        
                        # 保留骨折的類別，並將其設為 0
                        if name == "Fracture":
                            class_index = 0
                        else:
                            class_index = 1  # 跳過此檔案，進入下一個檔案處理
                        
                        
                    
                    # 打開 txt 檔案進行寫入
                    with open(txt_file_path, 'w') as txt_file:
                        if class_index == 0:
                            line = f"{class_index} " + " ".join([f"{coord[0]} {coord[1]}" for coord in bbox])
                            txt_file.write(line)
                            pass
                        else:
                            txt_file.write("")

                    print(f'{file_num} : {filename} -> {new_filename}')



rename_and_copy_images(src_folder, dest_folder)

files = [f for f in os.listdir(src_folder) if os.path.isfile(os.path.join(src_folder, f))]
files = [f for f in os.listdir(dest_folder) if os.path.isfile(os.path.join(dest_folder, f))]
print(f"Number of files: {len(files)}")