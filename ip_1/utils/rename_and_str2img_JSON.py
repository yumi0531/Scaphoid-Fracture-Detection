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


src_json_folder = 'scaphoid_fracture_detection/ip_homework_data/scaphoid_detection/annotations'  
dest_folder = 'scaphoid_fracture_detection/custom_dataset/scaphoid_detection/annotations'
 


def rename_and_copy_images(src_folder, dest_folder):
    if not os.path.exists(dest_folder): 
        os.makedirs(dest_folder)
    
    file_num = 0
    for filename in os.listdir(src_folder):  
        file_num += 1
        if filename.endswith('.json'):  # 確保處理的是 JSON 檔案
            match = re.search(pattern, filename)
            if match:
                number, hand, side = match.groups()
                if side in new_sides:  # 確保 side 能被字典匹配
                    new_side = new_sides[side]
                    # 建立新檔案名稱
                    new_filename = f'{number}_{new_side}.json' if hand is None else f'{number}_{hand}_{new_side}.json'
                    # 完整路徑
                    src_filepath = os.path.join(src_folder, filename)
                    dest_filepath = os.path.join(dest_folder, new_filename)
                    

                    # 讀取 JSON 檔案
                    with open(src_filepath, 'r') as file:
                        data = json.load(file)
                    
                    
                    # 將 bbox 轉換為整數
                    for item in data:
                        if 'bbox' in item:
                            item['bbox'] = [int(float(coord)) for coord in item['bbox']]


                    
                    # 將結果寫回 JSON 檔案
                    with open(dest_filepath, 'w') as file:
                        json.dump(data, file, indent=4)

                    print("JSON 檔案已成功轉換並儲存為 {dest_filepath}")
                    
                    
                                        
                    # # 複製檔案到目標資料夾並重新命名
                    # shutil.copy2(src_filepath, dest_filepath)
                    # print(f'Copied and Renamed:{file_num} : {filename} -> {new_filename}')
                    
                    
                    # # 打開並讀取 JSON 檔案
                    # with open(src_json_filepath, 'r') as json_file:
                    #     data = json.load(json_file)
                    #     # 提取 "name" 的資料
                    #     name = data[0]["name"]
                            
                    #     if name == "Fracture":
                    #         # 複製檔案到目標資料夾並重新命名
                    #         shutil.copy2(src_filepath, dest_filepath)
                    #         print(f'Copied and Renamed:{file_num} : {filename} -> {new_filename}')
                    #     else:
                    #         continue  # 跳過此檔案，進入下一個檔案處理
                        
                        




rename_and_copy_images(src_json_folder, dest_folder)

# Get a list of files in the directory
files = [f for f in os.listdir(src_json_folder) if os.path.isfile(os.path.join(src_json_folder, f))]
files = [f for f in os.listdir(dest_folder) if os.path.isfile(os.path.join(dest_folder, f))]

# Print the number of files
print(f"Number of files: {len(files)}")