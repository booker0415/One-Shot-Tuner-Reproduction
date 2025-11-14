# How Install one-shot-tuner on your own devcie
## 1. Download the one-shot-tuner source files from GitHub.
`git clone --recursive https://github.com/ryujaehun/one-shot-tuner.git ost`

## 2. Building with a Conda Environment to install the these minimal pre-requisites

Updated `build-environment.yaml`

```yaml
name: ost
dependencies:
  - python==3.8.0
  # other existing dependencies...
```
Building with a Conda Environment 
```
conda env create --file conda/build-environment.yaml
conda activate tvm-build
```

## 3. Build TVM
Edit build/config.cmake to customize the compilation options (`set(USE_LLVM ON), set(USE_CUDA ON), set(USE_PROFILER ON) and set(USE_GRAPH_EXECUTOR ON)`)
```
mkdir build
cp cmake/config.cmake build
```

```
cd build
cmake ..
make -j4
```

## 4. set the environment variable
```
export TVM_HOME=/path/to/one-shot-tuner
export PYTHONPATH=$TVM_HOME/python:${PYTHONPATH}
```

## 5. Python dependencies
```
pip3 install tornado psutil xgboost cloudpickle decorator pytest
pip3 install  -r requirements.txt
```

## 6. prior-guided task sampilng(PBS) and Exploration Based code Sampling(EBS)

- `-p` activates Prior Guided Task Sampling.
- `-e` activates Exploration Based code sampling.

```
python3 dataset_generate/sampling.py -p -e
```

## 7. Training a cost model
```
python3 train_model/train.py --dataset_dir <dataset path (e.g. /root/ost/dataset_generate)> --layout NCHW --batch 1
```

## 8. Evaluating and collecting results
We can modify `--network` to other models (e.g., Bert_base, Bert_tiny, Resnet_50, Mobilenet_v2) and `--target` to llvm (CPU) or CUDA (GPU).
```
python3 eval_tuner/tune.py --model_path `pwd`/train_model/model_best.pth --optimizer sa  --batch 1 --network resnext_50 --target llvm 
```