import argparse
import logging
from ultralytics import YOLO

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def evaluate_model(model_path, data_yaml, conf=0.25, iou=0.45, imgsz=640):
    """Evaluate the YOLO model on validation/test set."""
    logging.info(f"Loading model from: {model_path}")
    model = YOLO(model_path)
    
    logging.info("\n" + "="*70)
    logging.info("EVALUATING MODEL ON VALIDATION SET")
    logging.info("="*70)
    
    # Run validation
    metrics = model.val(
        data=data_yaml,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        split='val',
        save_json=True,
        plots=True
    )
    
    # Print results
    logging.info("\n" + "="*70)
    logging.info("EVALUATION RESULTS")
    logging.info("="*70)
    logging.info(f"mAP50: {metrics.box.map50:.4f} ({metrics.box.map50*100:.2f}%)")
    logging.info(f"mAP50-95: {metrics.box.map:.4f} ({metrics.box.map*100:.2f}%)")
    logging.info(f"Precision: {metrics.box.mp:.4f} ({metrics.box.mp*100:.2f}%)")
    logging.info(f"Recall: {metrics.box.mr:.4f} ({metrics.box.mr*100:.2f}%)")
    
    # Per-class metrics
    if hasattr(metrics.box, 'all_ap'):
        logging.info("\nPer-class AP:")
        for i, ap in enumerate(metrics.box.all_ap):
            logging.info(f"  Class {i}: AP50={ap:.4f} ({ap*100:.2f}%)")
    
    logging.info("="*70 + "\n")
    
    return metrics


def compare_models(model_paths, data_yaml, conf=0.25, iou=0.45, imgsz=640):
    """Compare multiple models on the same validation set."""
    logging.info("\n" + "="*70)
    logging.info("COMPARING MODELS")
    logging.info("="*70 + "\n")
    
    results = []
    
    for model_path in model_paths:
        logging.info(f"\nEvaluating: {model_path}")
        model = YOLO(model_path)
        
        metrics = model.val(
            data=data_yaml,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            split='val',
            verbose=False
        )
        
        results.append({
            'model': model_path,
            'map50': metrics.box.map50,
            'map50_95': metrics.box.map,
            'precision': metrics.box.mp,
            'recall': metrics.box.mr
        })
    
    # Print comparison table
    logging.info("\n" + "="*70)
    logging.info("COMPARISON RESULTS")
    logging.info("="*70)
    logging.info(f"{'Model':<40} {'mAP50':<10} {'mAP50-95':<10} {'Precision':<10} {'Recall':<10}")
    logging.info("-"*70)
    
    for r in results:
        logging.info(
            f"{r['model']:<40} "
            f"{r['map50']:.4f}    "
            f"{r['map50_95']:.4f}     "
            f"{r['precision']:.4f}     "
            f"{r['recall']:.4f}"
        )
    
    # Find best model
    best_by_map = max(results, key=lambda x: x['map50'])
    logging.info(f"\n🏆 Best model by mAP50: {best_by_map['model']}")
    logging.info("="*70 + "\n")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate YOLO model on validation/test set"
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Path to model weights or comma-separated list for comparison"
    )
    parser.add_argument(
        "--data",
        required=True,
        help="Path to data.yaml file"
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for evaluation (default: 0.25)"
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="IOU threshold for NMS (default: 0.45)"
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Image size for evaluation (default: 640)"
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare multiple models (provide comma-separated paths)"
    )
    
    args = parser.parse_args()
    
    try:
        if args.compare or ',' in args.model:
            # Compare multiple models
            model_paths = [m.strip() for m in args.model.split(',')]
            compare_models(model_paths, args.data, args.conf, args.iou, args.imgsz)
        else:
            # Single model evaluation
            evaluate_model(args.model, args.data, args.conf, args.iou, args.imgsz)
        
        logging.info("Evaluation completed successfully")
    except Exception as e:
        logging.error(f"Evaluation failed: {e}")
        raise


if __name__ == "__main__":
    main()


