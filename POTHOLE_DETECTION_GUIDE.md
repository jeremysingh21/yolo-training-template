# Pothole Detection - Best Practices Guide

## 🎯 Your Model Performance

After 100 epochs of training on MWPD dataset:
- **mAP50**: 76.1%
- **Precision**: 81.4%
- **Recall**: 70.0%
- **Model**: YOLOv8m trained for 100 epochs at 640x640 resolution

## 🚀 How to Run Inference (UPDATED)

### Basic Inference (Default Settings)
```bash
python scripts/inference.py --model runs/train/yolo_train/weights/best.pt --input test/imh.png --output test/result.png
```
- Default confidence: **0.15** (optimized for potholes)
- Default IOU: **0.45**

### Best Results: With Test-Time Augmentation
```bash
python scripts/inference.py --model runs/train/yolo_train/weights/best.pt --input test/imh.png --augment --output test/result.png
```
**Recommended for best detection accuracy!**

### For More Sensitive Detection
```bash
python scripts/inference.py --model runs/train/yolo_train/weights/best.pt --input test/imh.png --conf 0.1 --output test/result.png
```

### All Options
```bash
python scripts/inference.py \
    --model runs/train/yolo_train/weights/best.pt \
    --input test/imh.png \
    --conf 0.15 \           # Confidence threshold (0.1-0.5)
    --iou 0.45 \            # IOU threshold for NMS
    --augment \             # Enable test-time augmentation
    --output test/result.png
```

## 📊 Confidence Threshold Guide

| Threshold | Use Case | Trade-off |
|-----------|----------|-----------|
| **0.1** | Maximum recall, catch all potholes | More false positives |
| **0.15** | Balanced (default) | Good balance |
| **0.25** | Fewer false positives | Might miss some potholes |
| **0.5** | High precision only | Will miss many potholes |

## 🔍 Test-Time Augmentation

**What it does:** Runs inference on multiple augmented versions of the image and combines results

**Benefits:**
- Detects potholes from different angles/scales
- Improves detection on challenging cases
- Increases recall significantly

**Trade-off:**
- Slower inference (~3x slower)
- Use for: Images, videos, batch processing
- Skip for: Real-time webcam (too slow)

## 📈 Improving Detection Further

### 1. Retrain with More Data Augmentation
Add to `scripts/main.py` in the `train_model()` function:
```python
'degrees': 5.0,           # Rotation for camera angles
'translate': 0.2,         # Handle different positions
'scale': 0.7,             # Different distances
'perspective': 0.0005,    # Road perspective
'mixup': 0.15,           # Mix images
'copy_paste': 0.3,       # Copy-paste potholes
```

### 2. Try a Larger Model
```bash
python scripts/main.py \
    --dataset jocelyndumlao/multi-weather-pothole-detection-mwpd \
    --nc 1 \
    --names Potholes \
    --epochs 100 \
    --batch 8 \
    --imgsz 640 \
    --weights yolov8l.pt    # Or yolov8x.pt for even better accuracy
```

### 3. Train Longer
Your model plateaued around epoch 90. Consider:
- Training for 120-150 epochs
- Early stopping with `--patience 50`

### 4. Ensemble Predictions
Combine predictions from multiple models:
- YOLOv8m (current)
- YOLOv8l (larger)
- YOLO11n (latest architecture)

## 🎥 Video Inference
```bash
python scripts/inference.py \
    --model runs/train/yolo_train/weights/best.pt \
    --input path/to/video.mp4 \
    --conf 0.15 \
    --augment \
    --output path/to/output.mp4
```

## 📷 Webcam Inference (Real-time)
```bash
python scripts/inference.py \
    --model runs/train/yolo_train/weights/best.pt \
    --input webcam \
    --conf 0.15
```
**Note:** Don't use `--augment` for webcam (too slow for real-time)

## 🧪 Testing Different Configurations
Use the diagnostic script to find the best settings:
```bash
python scripts/test_inference.py \
    --model runs/train/yolo_train/weights/best.pt \
    --input test/imh.png \
    --mode multi_threshold
```

This tests confidence thresholds from 0.1 to 0.5 and saves all results.

## 📝 Key Takeaways

✅ **Your model is working well** (76% mAP)  
✅ **Use `--augment` for best results**  
✅ **Use conf=0.15 as default** (or 0.1 for more detections)  
✅ **Training for 100 epochs made HUGE difference** (6.8% → 76% mAP)  

## 🐛 Troubleshooting

**"No detections"**
1. Lower confidence: `--conf 0.1`
2. Enable augmentation: `--augment`
3. Check if image is similar to training data

**"Too many false positives"**
1. Raise confidence: `--conf 0.25` or `--conf 0.3`
2. Disable augmentation
3. Train longer for better precision

**"Model is slow"**
1. Remove `--augment` flag
2. Use smaller model (yolov8s.pt or yolov8n.pt)
3. Reduce image size: `--imgsz 512`

## 📧 Next Steps

1. ✅ Model trained successfully (100 epochs)
2. ✅ Inference script updated with optimal defaults
3. ⏭️ Test on more images/videos
4. ⏭️ Consider training with enhanced augmentation
5. ⏭️ Try larger model (YOLOv8l) for better accuracy

