import os
import torch
import argparse
import numpy as np
from datetime import datetime

import config
from model import load_model


def export_to_onnx(
    checkpoint_path: str,
    output_path: str = None,
    input_size: tuple = (1, 3, 224, 224),
    opset_version: int = 14,
    simplify: bool = True,
    verify: bool = True
):
    device = torch.device('cpu')
    
    print(f"Loading model from: {checkpoint_path}")
    model = load_model(checkpoint_path, device)
    model.eval()
    
    if output_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = str(config.OUTPUT_DIR / f"model_{model.model_name}_{timestamp}.onnx")
    
    print(f"\nExporting to ONNX format...")
    print(f"  Input size: {input_size}")
    print(f"  Opset version: {opset_version}")
    
    dummy_input = torch.randn(input_size)
    
    with torch.no_grad():
        outputs = model(dummy_input)
    
    total_classes = sum(config.NUM_CLASSES_PER_TASK)
    
    class ONNXWrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
        
        def forward(self, x):
            outputs = self.model(x)
            return torch.cat([torch.nn.functional.softmax(o, dim=-1) for o in outputs], dim=-1)
    
    wrapper = ONNXWrapper(model)
    wrapper.eval()
    
    torch.onnx.export(
        wrapper,
        dummy_input,
        output_path,
        input_names=[config.ONNX_INPUT_NAME],
        output_names=[config.ONNX_OUTPUT_NAME],
        opset_version=opset_version,
        dynamic_axes={
            config.ONNX_INPUT_NAME: {0: 'batch_size'},
            config.ONNX_OUTPUT_NAME: {0: 'batch_size'}
        },
        do_constant_folding=True,
        export_params=True
    )
    
    print(f"\nONNX model exported to: {output_path}")
    
    if verify:
        print("\nVerifying ONNX model...")
        verify_onnx_model(output_path, model, dummy_input)
    
    if simplify:
        try:
            import onnx
            from onnxsim import simplify as onnx_simplify
            
            print("\nSimplifying ONNX model...")
            onnx_model = onnx.load(output_path)
            simplified_model, check = onnx_simplify(onnx_model)
            
            if check:
                simplified_path = output_path.replace('.onnx', '_simplified.onnx')
                onnx.save(simplified_model, simplified_path)
                print(f"Simplified ONNX model saved to: {simplified_path}")
            else:
                print("Simplification check failed, keeping original model")
        except ImportError:
            print("onnx-simplifier not installed, skipping simplification")
            print("Install with: pip install onnx-simplifier")
    
    file_size = os.path.getsize(output_path) / (1024 * 1024)
    print(f"\nONNX model size: {file_size:.2f} MB")
    
    print(f"\nOutput format:")
    print(f"  - Single concatenated output tensor of shape [batch_size, {total_classes}]")
    print(f"  - Contains softmax probabilities for all {config.NUM_TASKS} tasks")
    print(f"  - Task output sizes: {config.NUM_CLASSES_PER_TASK}")
    
    return output_path


def verify_onnx_model(onnx_path: str, pytorch_model, dummy_input):
    try:
        import onnx
        import onnxruntime as ort
        
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)
        print("  ONNX model is valid")
        
        with torch.no_grad():
            pytorch_output = pytorch_model(dummy_input)
            pytorch_output = torch.cat([torch.nn.functional.softmax(o, dim=-1) for o in pytorch_output], dim=-1)
        
        session = ort.InferenceSession(onnx_path)
        onnx_output = session.run(None, {config.ONNX_INPUT_NAME: dummy_input.numpy()})[0]
        
        max_diff = np.max(np.abs(pytorch_output.numpy() - onnx_output))
        print(f"  Max difference between PyTorch and ONNX: {max_diff:.6f}")
        
        if max_diff < 1e-5:
            print("  Verification PASSED: outputs match!")
        else:
            print("  Warning: outputs differ significantly")
        
    except ImportError as e:
        print(f"  Skipping verification: {e}")
        print("  Install with: pip install onnx onnxruntime")


def get_output_mapping():
    mapping = {}
    offset = 0
    
    for i, task_def in enumerate(config.TASK_DEFINITIONS):
        num_classes = task_def['num_classes']
        mapping[task_def['name']] = {
            'name_cn': task_def['name_cn'],
            'start_idx': offset,
            'end_idx': offset + num_classes,
            'classes': task_def['classes'],
            'num_classes': num_classes
        }
        offset += num_classes
    
    return mapping


def main():
    parser = argparse.ArgumentParser(description='Export PyTorch model to ONNX format')
    parser.add_argument('--checkpoint', type=str, default=None, help='Path to checkpoint file')
    parser.add_argument('--output', type=str, default=None, help='Output ONNX file path')
    parser.add_argument('--batch-size', type=int, default=1, help='Batch size for export')
    parser.add_argument('--opset', type=int, default=config.ONNX_OPSET_VERSION, help='ONNX opset version')
    parser.add_argument('--no-simplify', action='store_true', help='Skip ONNX simplification')
    parser.add_argument('--no-verify', action='store_true', help='Skip ONNX verification')
    args = parser.parse_args()
    
    if args.checkpoint:
        checkpoint_path = args.checkpoint
    else:
        checkpoint_files = list(config.CHECKPOINT_DIR.glob("*.pth"))
        if not checkpoint_files:
            print("No checkpoint found! Please run train.py first or specify --checkpoint.")
            return
        checkpoint_path = max(checkpoint_files, key=os.path.getmtime)
    
    input_size = (args.batch_size, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    
    output_path = export_to_onnx(
        checkpoint_path=checkpoint_path,
        output_path=args.output,
        input_size=input_size,
        opset_version=args.opset,
        simplify=not args.no_simplify,
        verify=not args.no_verify
    )
    
    import json
    mapping = get_output_mapping()
    mapping_path = output_path.replace('.onnx', '_output_mapping.json')
    with open(mapping_path, 'w', encoding='utf-8') as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)
    print(f"\nOutput mapping saved to: {mapping_path}")
    
    print("\n" + "=" * 60)
    print("Export completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
