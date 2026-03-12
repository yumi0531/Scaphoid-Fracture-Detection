from shapely.geometry import Polygon

def calculate_iou(box1, box2):
    """
    計算兩個 OBB 的 IoU（Intersection over Union）。
    :param box1: 第一個 OBB 的四點座標 (NumPy 格式)
    :param box2: 第二個 OBB 的四點座標 (NumPy 格式)
    :return: IoU 值
    """
    
    poly1 = Polygon(box1)
    poly2 = Polygon(box2)
    
    if not poly1.is_valid or not poly2.is_valid:
        return 0.0
    
    intersection = poly1.intersection(poly2).area
    union = poly1.union(poly2).area
    
    return intersection / union if union > 0 else 0



# # 定義兩個多邊形
# polygon1 = Polygon([(0, 0), (2, 0), (2, 2), (0, 2)])  # 正方形 (2x2)
# polygon2 = Polygon([(1, 1), (3, 1), (3, 3), (1, 3)])  # 正方形 (2x2)

# # 計算 IOU
# iou = calculate_iou(polygon1, polygon2)
# print(f"IOU: {iou}")