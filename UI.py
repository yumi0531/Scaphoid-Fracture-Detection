import json
import os
import tkinter as tk
from tkinter import filedialog, messagebox

import torch
import ip_1.scaphoid_detection as scaphoid_detection
from PIL import Image, ImageTk
import ip_2.fracture_detection as fracture_detection

 
# 建立主視窗
class ImageDetectionApp(tk.Tk):
    def __init__(self, demo_folder):
        super().__init__()
        self.title("Hand Image Detection")
        self.geometry("700x800")
        

        
        ## --- 圖片區域 --- ##
        self.image_frame = tk.LabelFrame(self, text="Image", padx=10, pady=10)
        self.image_frame.pack(fill="x", padx=10, pady=10)
        
        
        # 儲存圖片相關變數
        self.scaphoid_folder = os.path.join(demo_folder,"scaphoid_detection")
        self.fracture_folder = os.path.join(demo_folder,"fracture_detection")
        self.image_folder = os.path.join(self.scaphoid_folder,"images")
        self.frac_image_folder = os.path.join(self.fracture_folder,"extract_img")
        self.image_list = []
        self.current_index = 0
        self.full_img_path = ""
        self.scaphoid_annotation = []
        self.fracture_annotation = []
        

        # 載入圖片
        self.load_images_info()
        
        # 圖片顯示
        self.image_label = tk.Label(self, bg="gray", width=500, height=400)
        self.image_label.pack(pady=20)
        
        # Pre & Next button
        self.button_frame = tk.Frame(self.image_frame)
        self.button_frame.pack(pady=5)
        
        self.pre_button = tk.Button(self.button_frame, text="Pre", command=self.show_previous_image, width=15)
        self.pre_button.grid(row=0, column=0, padx=5)
        
        self.next_button = tk.Button(self.button_frame, text="Next", command=self.show_next_image, width=15)
        self.next_button.grid(row=0, column=1, padx=5)
        
        
        # 初始顯示第一張圖片
        if self.image_list:
            self.display_image(self.current_index)
        else:
            messagebox.showerror("Error", "No images found in the folder.")



        ## --- 偵測區域 --- ##
        self.detect_frame = tk.LabelFrame(self, text="Detect", padx=10, pady=10)
        self.detect_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Scaphoid 偵測
        self.scaphoid_frame = tk.LabelFrame(self.detect_frame, text="Detect Scaphoid", padx=10, pady=10)
        self.scaphoid_frame.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)
        
        self.scaphoid_button = tk.Button(self.scaphoid_frame, text="Detect Scaphoid", command=self.detect_scaphoid, height=1)
        self.scaphoid_button.pack(fill="x", pady=5)
        
        self.scaphoid_iou = tk.Label(self.scaphoid_frame, text="IoU : ")
        self.scaphoid_iou.pack(anchor="w", pady=2)
        self.scaphoid_accuracy = tk.Label(self.scaphoid_frame, text="Accuracy : ")
        self.scaphoid_accuracy.pack(anchor="w", pady=2)
        self.scaphoid_precision = tk.Label(self.scaphoid_frame, text="Precision : ")
        self.scaphoid_precision.pack(anchor="w", pady=2)
        self.scaphoid_recall = tk.Label(self.scaphoid_frame, text="Recall : ")
        self.scaphoid_recall.pack(anchor="w", pady=2)
        
        # Fracture 偵測
        self.fracture_frame = tk.LabelFrame(self.detect_frame, text="Detect Fracture", padx=10, pady=10)
        self.fracture_frame.grid(row=0, column=1, sticky="nsew", padx=5, pady=5)
        
        self.fracture_button = tk.Button(self.fracture_frame, text="Detect Fracture", command=self.detect_fracture, height=1)
        self.fracture_button.pack(fill="x", pady=5)
        
        self.fracture_iou = tk.Label(self.fracture_frame, text="IoU : ")
        self.fracture_iou.pack(anchor="w", pady=2)
        self.fracture_accuracy = tk.Label(self.fracture_frame, text="Accuracy : ")
        self.fracture_accuracy.pack(anchor="w", pady=2)
        self.fracture_precision = tk.Label(self.fracture_frame, text="Precision : ")
        self.fracture_precision.pack(anchor="w", pady=2)
        self.fracture_recall = tk.Label(self.fracture_frame, text="Recall : ")
        self.fracture_recall.pack(anchor="w", pady=2)
        
        # 設定 detect_frame 的 Grid 欄位比例
        self.detect_frame.grid_columnconfigure(0, weight=1)
        self.detect_frame.grid_columnconfigure(1, weight=1)
        
        
        ## --- 關閉視窗按鈕 --- ##
        self.close_button = tk.Button(self, text="Close Application", command=self.quit_app, bg="red", fg="white", height=2)
        self.close_button.pack(pady=5)

    ## --- 功能函數 --- ##
    def load_images_info(self):
        """
        將指定資料夾中的圖片檔案讀取到 list 中
        """
        supported_formats = (".png", ".jpg", ".jpeg", ".bmp", ".gif")
        if not os.path.isdir(self.image_folder):
            messagebox.showerror("Error", "The folder does not exist.")
            return
        
        # 儲存圖片檔名（不含路徑）
        self.image_list = [file 
                        for file in os.listdir(self.image_folder) 
                        if file.lower().endswith(supported_formats)]
        
        
        if not self.image_list:
            messagebox.showerror("Error", "No supported image files found in the folder.")
    
        self.full_img_path = os.path.join(self.image_folder, self.image_list[self.current_index])
        



    
    def display_image(self, index):
        """
        顯示指定索引的圖片
        """
        image_path = self.image_list[index]
        self.full_img_path = os.path.join(self.image_folder, image_path)
        
        scaphoid_annotation_path = os.path.join(self.scaphoid_folder, "annotations", f"{os.path.splitext(image_path)[0]}.json")
        fracture_annotation_path = os.path.join(self.fracture_folder, "annotations", f"{os.path.splitext(image_path)[0]}.json")
        
        # annotation
        with open(scaphoid_annotation_path, 'r') as f:
            annotations = json.load(f) 

        self.scaphoid_annotation = annotations
        
        
        with open(fracture_annotation_path, 'r') as f:
            annotations = json.load(f) 
        
        self.fracture_annotation = annotations
        
        
        image = Image.open(self.full_img_path)
        image = image.resize((500, 400))
        self.tk_image = ImageTk.PhotoImage(image)
        self.image_label.config(image=self.tk_image)
        self.title(self.image_list[index])
        
    
    def show_previous_image(self):
        """
        顯示上一張圖片，循環回到最後一張
        """
        self.current_index = (self.current_index - 1) % len(self.image_list)
        self.display_image(self.current_index)
    
    def show_next_image(self):
        """
        顯示下一張圖片，循環回到第一張
        """
        self.current_index = (self.current_index + 1) % len(self.image_list)
        self.display_image(self.current_index)
    
    def detect_scaphoid(self):
        # Scaphoid 偵測結果
        scaphoid_img, iou, metrics  = scaphoid_detection.detection(self.image_list[self.current_index], self.full_img_path, self.scaphoid_annotation)
        
        print("偵測 Scaphoid 完成 結果回傳中...")
        new_window = tk.Toplevel(self)
        new_window.title(self.image_list[self.current_index] + "Scaphoid Detection Result")
        new_window.geometry("400x400")
        
        # 載入圖片
        image = Image.open(scaphoid_img)  # 替換成你的圖片路徑
        image = image.resize((600, 600))  # 調整圖片大小
        img = ImageTk.PhotoImage(image)
        
        # 顯示圖片
        img_label = tk.Label(new_window, image=img)
        img_label.image = img  # 保留對圖片的引用，防止被垃圾回收
        img_label.pack(pady=20)

        
        # 添加關閉按鈕
        close_btn = tk.Button(new_window, text="close", command=new_window.destroy)
        close_btn.pack(pady=5)

        
        self.scaphoid_iou.config(text=f"IoU : {iou:.2f}")
        self.scaphoid_accuracy.config(text=f"Accuracy: {metrics['Accuracy']:.2f}")
        self.scaphoid_precision.config(text=f"Precision: {metrics['Precision']:.2f}")
        self.scaphoid_recall.config(text=f"Recall: {metrics['Recall']:.2f}")
        
        

    
    def detect_fracture(self):

        fracture_img, iou, metrics = fracture_detection.detection(self.image_list[self.current_index], self.frac_image_folder, self.fracture_annotation)
        
        print("偵測 Fracure 完成 結果回傳中...")
        
        new_window = tk.Toplevel(self)
        new_window.title(self.image_list[self.current_index] + "Fracture Detection Result")
        new_window.geometry("400x400")
        
        # 載入圖片
        image = Image.open(fracture_img)  # 替換成你的圖片路徑
        image = image.resize((600, 600))  # 調整圖片大小
        img = ImageTk.PhotoImage(image)
        
        # 顯示圖片
        img_label = tk.Label(new_window, image=img)
        img_label.image = img  # 保留對圖片的引用，防止被垃圾回收
        img_label.pack(pady=20)

        
        # 添加關閉按鈕
        close_btn = tk.Button(new_window, text="close", command=new_window.destroy)
        close_btn.pack(pady=5)
        


        
        # 模擬 Fracture 偵測結果
        self.fracture_iou.config(text=f"IoU : {iou:.2f}")
        self.fracture_accuracy.config(text=f"Accuracy: {metrics['Accuracy']:.2f}")
        self.fracture_precision.config(text=f"Precision: {metrics['Precision']:.2f}")
        self.fracture_recall.config(text=f"Recall: {metrics['Recall']:.2f}")
        
        
    def quit_app(self):
        """
        正確退出應用程式
        """
        self.destroy()
        self.quit()
        os._exit(0)  # 強制退出 Python 進程

# 啟動應用程式
if __name__ == "__main__":
    demo_folder = "scaphoid_fracture_detection/ip_homework_demo" 
    app = ImageDetectionApp(demo_folder)
    app.mainloop()