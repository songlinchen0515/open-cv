import cv2
import os

# 1. 定義輸入與輸出資料夾路徑
input_folder = "face"
output_folder = "face_output"

# 如果輸出資料夾不存在，則自動建立
if not os.path.exists(output_folder):
    os.makedirs(output_folder)
    print(f"已建立輸出資料夾：{output_folder}")

# 2. 載入 OpenCV 內建的 Haar Cascade 人臉偵測模型
# 使用的是正面人臉偵測特徵檔案
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascode_frontalface_default.xml"
)

# 檢查模型是否成功載入
if face_cascade.empty():
    print("錯誤：無法載入 Haar Cascade 模型的 XML 檔案！")
    exit()

# 支援的圖片副檔名
valid_extensions = (".jpg", ".jpeg", ".png", ".bmp")

# 3. 讀取資料夾內的所有檔案並過濾出圖片
if os.path.exists(input_folder):
    image_files = [
        f for f in os.listdir(input_folder) if f.lower().endswith(valid_extensions)
    ]
else:
    print(f"錯誤：找不到輸入資料夾 '{input_folder}'，請確認路徑是否正確。")
    image_files = []

# 4. 開始依序處理每張圖片
for file_name in image_files:
    img_path = os.path.join(input_folder, file_name)

    # 讀取圖片
    img = cv2.imread(img_path)
    if img is None:
        print(f"無法讀取圖片：{file_name}")
        continue

    # 將圖片轉換為灰階（Haar Cascade 偵測必須使用灰階圖以提高運算效率）
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 進行人臉偵測
    # scaleFactor: 每次圖像尺寸減小的比例
    # minNeighbors: 每一個候選矩形應該保留多少個鄰近點
    # minSize: 檢測目標的最小尺寸
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )

    print(f"圖片 {file_name} 中偵測到 {len(faces)} 張人臉")

    # 5. 在偵測到的人臉上畫出方框並標註 "face"
    for x, y, w, h in faces:
        # 畫出綠色方框 (BGR: 0, 255, 0)，線條粗細為 2
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # 在方框上方寫上 "face" 標籤文本
        cv2.putText(
            img,
            "face",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

    # 6. 儲存結果到 face_output 資料夾
    output_path = os.path.join(output_folder, file_name)
    cv2.imwrite(output_path, img)
    print(f"已儲存處理後的圖片至：{output_path}\n")

print("所有圖片處理完畢！")