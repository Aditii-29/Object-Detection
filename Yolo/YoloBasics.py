from ultralytics import YOLO
import cv2

model = YOLO('../Yolo-Weights/yolov8n.pt')

results = model("Images/img.png")

annotated_frame = results[0].plot()

cv2.imshow("YOLO Detection", annotated_frame)
cv2.waitKey(0)
cv2.destroyAllWindows()