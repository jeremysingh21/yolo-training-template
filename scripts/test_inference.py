import argparse
import logging
import cv2
import os
from ultralytics import YOLO

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def test_multiple_thresholds(model_path, image_path, output_dir="test/confidence_tests"):
    """Test inference with multiple confidence thresholds to find optimal value."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    model = YOLO(model_path)
    logging.info(f"Model loaded from {model_path}")
    
    # Test different confidence thresholds
    confidence_thresholds = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]
    
    img = cv2.imread(image_path)
    img_name = os.path.splitext(os.path.basename(image_path))[0]
    
    logging.info("\n" + "="*70)
    logging.info("TESTING MULTIPLE CONFIDENCE THRESHOLDS")
    logging.info("="*70)
    
    for conf in confidence_thresholds:
        logging.info(f"\n--- Testing with confidence={conf} ---")
        
        # Run inference
        results = model(img, conf=conf, iou=0.45, imgsz=640, verbose=False)
        
        # Get detections
        boxes = results[0].boxes
        num_detections = len(boxes)
        
        logging.info(f"Detections: {num_detections}")
        
        if num_detections > 0:
            confidences = boxes.conf.cpu().numpy()
            logging.info(f"Confidence scores: {[f'{c:.3f}' for c in confidences]}")
            
            # Get box coordinates
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                w, h = x2 - x1, y2 - y1
                area = w * h
                logging.info(f"  Box {i+1}: conf={confidences[i]:.3f}, "
                           f"size={int(w)}x{int(h)}, area={int(area)}px²")
        
        # Save annotated image
        annotated = results[0].plot(conf=True, line_width=3, font_size=2)
        output_path = os.path.join(output_dir, f"{img_name}_conf_{conf:.2f}.png")
        cv2.imwrite(output_path, annotated)
        logging.info(f"Saved: {output_path}")
    
    logging.info("\n" + "="*70)
    logging.info(f"All test images saved to: {output_dir}")
    logging.info("="*70 + "\n")


def test_with_augmentation(model_path, image_path, conf=0.25, output_path=None):
    """Test inference with test-time augmentation."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    model = YOLO(model_path)
    logging.info(f"Model loaded from {model_path}")
    
    logging.info("\n" + "="*70)
    logging.info("TESTING WITH TEST-TIME AUGMENTATION")
    logging.info("="*70)
    
    # Run with augmentation
    results = model(image_path, conf=conf, iou=0.45, imgsz=640, augment=True)
    
    boxes = results[0].boxes
    num_detections = len(boxes)
    
    logging.info(f"Detections with augmentation: {num_detections}")
    
    if num_detections > 0:
        confidences = boxes.conf.cpu().numpy()
        logging.info(f"Confidence scores: {[f'{c:.3f}' for c in confidences]}")
    
    annotated = results[0].plot(conf=True, line_width=3, font_size=2)
    
    if output_path:
        cv2.imwrite(output_path, annotated)
        logging.info(f"Saved augmented result to: {output_path}")
    else:
        cv2.imshow("Inference with Augmentation", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    logging.info("="*70 + "\n")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Test YOLO inference with various configurations"
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Path to trained model weights"
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Input image path"
    )
    parser.add_argument(
        "--mode",
        choices=["multi_threshold", "augmented", "both"],
        default="multi_threshold",
        help="Test mode: multi_threshold, augmented, or both"
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold (for augmented mode)"
    )
    parser.add_argument(
        "--output",
        help="Output directory for results"
    )
    
    args = parser.parse_args()
    
    try:
        if args.mode in ["multi_threshold", "both"]:
            output_dir = args.output if args.output else "test/confidence_tests"
            test_multiple_thresholds(args.model, args.input, output_dir)
        
        if args.mode in ["augmented", "both"]:
            output_path = None
            if args.output:
                os.makedirs(args.output, exist_ok=True)
                img_name = os.path.splitext(os.path.basename(args.input))[0]
                output_path = os.path.join(args.output, f"{img_name}_augmented.png")
            test_with_augmentation(args.model, args.input, args.conf, output_path)
        
        logging.info("Testing completed successfully")
    except Exception as e:
        logging.error(f"Testing failed: {e}")
        raise


if __name__ == "__main__":
    main()

