"""Specialized fine-tuning script for finance chatbot."""
import argparse
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from training.fine_tune import fine_tune_model, load_and_prepare_data
from training.finance_data_collector import FinanceNewsCollector
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    """Main function for finance chatbot fine-tuning."""
    parser = argparse.ArgumentParser(description="Fine-tune GPT-2 for finance chatbot")
    
    parser.add_argument(
        "--model_name",
        type=str,
        default="gpt2",
        help="Base model name (default: gpt2)"
    )
    
    parser.add_argument(
        "--data_path",
        type=str,
        default="data/finance_train.json",
        help="Path to training data"
    )
    
    parser.add_argument(
        "--output_dir",
        type=str,
        default="models/finance_chatbot",
        help="Output directory for fine-tuned model"
    )
    
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Number of training epochs (default: 5)"
    )
    
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Training batch size"
    )
    
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=5e-5,
        help="Learning rate"
    )
    
    parser.add_argument(
        "--max_length",
        type=int,
        default=512,
        help="Maximum sequence length"
    )
    
    parser.add_argument(
        "--collect_data",
        action="store_true",
        help="Collect finance news data before training"
    )
    
    parser.add_argument(
        "--data_count",
        type=int,
        default=200,
        help="Number of articles to collect (if --collect_data)"
    )
    
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="API key for finance news (optional)"
    )
    
    args = parser.parse_args()
    
    # Collect data if requested
    if args.collect_data:
        logger.info("Collecting finance news data...")
        collector = FinanceNewsCollector(api_key=args.api_key)
        collector.collect_and_save(
            output_path=args.data_path,
            use_mock=True,  # Use mock data by default
            api_key=args.api_key,
            count=args.data_count
        )
        logger.info(f"Data collected and saved to {args.data_path}")
    
    # Check if data exists
    if not Path(args.data_path).exists():
        logger.error(f"Training data not found at {args.data_path}")
        logger.info("Run with --collect_data to generate training data first")
        return
    
    # Load and prepare data
    texts = load_and_prepare_data(args.data_path, data_type="chatbot")
    
    if len(texts) == 0:
        logger.error("No training data found!")
        return
    
    logger.info(f"Loaded {len(texts)} training examples")
    
    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Fine-tune model
    logger.info("Starting fine-tuning...")
    fine_tune_model(
        model_name=args.model_name,
        texts=texts,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_length=args.max_length
    )
    
    logger.info(f"Fine-tuning completed! Model saved to {args.output_dir}")


if __name__ == "__main__":
    main()

