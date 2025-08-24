import torch
import triton


def main():
    """Simple test to verify PyTorch and Triton installation."""
    print("Hello from kernel!")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Triton version: {triton.__version__}")
    
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name()}")
        print(f"CUDA version: {torch.version.cuda}")


if __name__ == "__main__":
    main()
