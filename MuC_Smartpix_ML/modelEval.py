import sys
sys.path.append('../MuC_Smartpix_ML/')
sys.path.append('../daniel/')
sys.path.append('../ryan/')
sys.path.append('../eric/')
import argparse
import os
import tf2onnx
import pandas as pd

from utils import buildFromConfig, load_config

def main():

    parser = argparse.ArgumentParser(description="Evaluate SmartPix ML Models with Quantization")
    add_arg = parser.add_argument
    add_arg('--config', type=str, default=None, help='Path to model config')
    add_arg('--training_dir', type=str, default=None, help='Path to training directory')
    add_arg('--quantization', type=int, default=-1, help='Which version of quantization to use. -1 for no quantization')
    add_arg('--onnx', action='store_true', default=False, help='Convert to ONNX')

    args = parser.parse_args()

    config = load_config(args.config)
    if args.training_dir is not None:
        config['TrainingDirectory'] = args.training_dir

    quantization_tag = 'unquantized' 
    if args.quantization > 0:
        quantization_tag = f'quantized_{args.quantization}bit'

    config['Model']['args']['loadModel'] = True
    config['Model']['args']['modelPath'] = os.path.join(config['TrainingDirectory'], f"models/{config['Model']['class']}_{quantization_tag}.h5")

    model = buildFromConfig(config['Model'])
    eval_results = model.runEval(False)
    eval_results = {'predictions': eval_results['predictions'].ravel(), 'index_in_tracklist': eval_results['index_in_tracklist']}
    print(eval_results)
    pd.DataFrame(eval_results).to_parquet(os.path.join(config['TrainingDirectory'], f'eval_{quantization_tag}.parquet'))
    
    if args.onnx:
        onnx_model_path = os.path.join(config['TrainingDirectory'], f"models/{config['Model']['class']}_{quantization_tag}.onnx")
        spec = (tf2onnx.tf_loader.from_keras(model.models["Unquantized"]), model.models["Unquantized"].inputs, model.models["Unquantized"].outputs)
        output_path = onnx_model_path
        model_proto, _ = tf2onnx.convert.from_keras(model.models["Unquantized"], output_path=output_path)

if __name__== "__main__":
    main()
