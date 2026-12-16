"""Configuration for the lightweight ModelOps experiment."""

MODEL_NAME = "sshleifer/tiny-gpt2"
TRAIN_PATH = "data/train.json"
TEST_PATH = "data/test.json"
OUTPUT_DIR = "artifacts/model"
NUM_EPOCHS = 1
LEARNING_RATE = 2e-4
MAX_LENGTH = 128
BATCH_SIZE = 2


def get_training_config():
    """Return the training settings used by the assignment."""
    return {
        "model_name": MODEL_NAME,
        "train_path": TRAIN_PATH,
        "test_path": TEST_PATH,
        "output_dir": OUTPUT_DIR,
        "num_epochs": NUM_EPOCHS,
        "learning_rate": LEARNING_RATE,
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
    }
