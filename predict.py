from ultralytics import YOLO


# Load pretrained YOLO model
model = YOLO("yolo11n.pt")


# Image
image_path = input("ENTER PATH: ")


# Prediction
results = model(
    image_path,
    conf=0.25
)


# Display result
for result in results:

    result.show()

    print("\nDetected objects:")

    for box in result.boxes:

        class_id = int(box.cls[0])

        confidence = float(box.conf[0])

        class_name = result.names[class_id]

        print(
            f"{class_name}: "
            f"{confidence * 100:.2f}%"
        )
