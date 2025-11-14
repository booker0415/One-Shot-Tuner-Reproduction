from tvm.relay import testing
import tvm
from tvm import relay
import os
import transformers
from transformers import *
import torch
import pickle
from transformers import logging

logging.set_verbosity_warning()

def dtype2torch(x):
    import torch

    return {
        'float32': torch.float32
    }[x]


def get_network(name, batch_size, layout="NHWC", dtype="float32"):
    """Get the symbol definition and random weight of a network"""
    from mxnet.gluon.model_zoo.vision import get_model
    import tvm
    from tvm import relay
    from gluoncv2.model_provider import get_model as glcv2_get_model

    if layout == "NHWC":
        image_shape = (224, 224, 3)
    elif layout == "NCHW":
        image_shape = (3, 224, 224)
    else:
        raise ValueError("Invalid layout: " + layout)

    input_shape = (batch_size,) + image_shape
    output_shape = (batch_size, 1000)

    if "resnet_50" in name:

        block = get_model("resnet50_v1", pretrained=True)
        mod, params = relay.frontend.from_mxnet(
            block, shape={"data": (batch_size, 3, 224, 224)}, dtype=dtype
        )
        net = mod["main"]
        net = relay.Function(
            net.params, relay.nn.softmax(net.body), None, net.type_params, net.attrs
        )
        mod = tvm.IRModule.from_expr(net)
        if layout == "NHWC":
            desired_layouts = {"nn.conv2d": ["NHWC", "default"]}
            seq = tvm.transform.Sequential(
                [
                    relay.transform.RemoveUnusedFunctions(),
                    relay.transform.ConvertLayout(desired_layouts),
                ]
            )
            with tvm.transform.PassContext(opt_level=3):
                mod = seq(mod)
    elif "densenet" in name:
        mod, params = relay.testing.densenet.get_workload(batch_size=batch_size, dtype=dtype)
        if layout == "NHWC":
            desired_layouts = {"nn.conv2d": ["NHWC", "default"]}
            seq = tvm.transform.Sequential(
                [
                    relay.transform.RemoveUnusedFunctions(),
                    relay.transform.ConvertLayout(desired_layouts),
                ]
            )
            with tvm.transform.PassContext(opt_level=3):
                mod = seq(mod)
    elif "resnext_50" in name:
        import torchvision.models as models 
        model = getattr(models, 'resnext50_32x4d')(pretrained=False)
        dtype = 'float32'
        input_shape_2=(batch_size, 3, 224, 224)
        input_data = torch.randn(input_shape_2).type(dtype2torch(dtype))
        scripted_model = torch.jit.trace(model, input_data).eval()
        input_name = 'data'
        shape_list = [(input_name, input_shape_2)]
        mod, params = relay.frontend.from_pytorch(scripted_model, shape_list)
        net = mod["main"]
        net = relay.Function(
            net.params, relay.nn.softmax(net.body), None, net.type_params, net.attrs
        )
        mod = tvm.IRModule.from_expr(net)
        if layout == "NHWC":
            desired_layouts = {"nn.conv2d": ["NHWC", "default"]}
            seq = tvm.transform.Sequential(
                [
                    relay.transform.RemoveUnusedFunctions(),
                    relay.transform.ConvertLayout(desired_layouts),
                ]
            )
            with tvm.transform.PassContext(opt_level=3):
                mod = seq(mod)
    elif "alexnet" in name:
        block = get_model("alexnet", pretrained=True)
        mod, params = relay.frontend.from_mxnet(
            block, shape={"data": (batch_size, 3, 224, 224)}, dtype=dtype
        )
        net = mod["main"]
        net = relay.Function(
            net.params, relay.nn.softmax(net.body), None, net.type_params, net.attrs
        )
        mod = tvm.IRModule.from_expr(net)
        if layout == "NHWC":
            desired_layouts = {"nn.conv2d": ["NHWC", "default"]}
            seq = tvm.transform.Sequential(
                [
                    relay.transform.RemoveUnusedFunctions(),
                    relay.transform.ConvertLayout(desired_layouts),
                ]
            )
            with tvm.transform.PassContext(opt_level=3):
                mod = seq(mod)
    elif "vgg" in name:
        n_layer = int(name.split("-")[1])
        mod, params = relay.testing.vgg.get_workload(
            num_layers=n_layer,
            batch_size=batch_size,
            dtype=dtype,
        )
        if layout == "NHWC":
            desired_layouts = {"nn.conv2d": ["NHWC", "default"]}
            seq = tvm.transform.Sequential(
                [
                    relay.transform.RemoveUnusedFunctions(),
                    relay.transform.ConvertLayout(desired_layouts),
                ]
            )
            with tvm.transform.PassContext(opt_level=3):
                mod = seq(mod)
    elif name == "mobilenetv2":
        block = get_model("mobilenetv2_1.0", pretrained=True)
        mod, params = relay.frontend.from_mxnet(
            block, shape={"data": (batch_size, 3, 224, 224)}, dtype=dtype
        )
        net = mod["main"]
        net = relay.Function(
            net.params, relay.nn.softmax(net.body), None, net.type_params, net.attrs
        )
        mod = tvm.IRModule.from_expr(net)
        if layout == "NHWC":
            desired_layouts = {"nn.conv2d": ["NHWC", "default"]}
            seq = tvm.transform.Sequential(
                [
                    relay.transform.RemoveUnusedFunctions(),
                    relay.transform.ConvertLayout(desired_layouts),
                ]
            )
            with tvm.transform.PassContext(opt_level=3):
                mod = seq(mod)
    elif name == "mobilenet":
        mod, params = relay.testing.mobilenet.get_workload(
            batch_size=batch_size, dtype=dtype, layout=layout
        )
    elif name == "bert_tiny":
        from transformers import BertTokenizer
        from transformers import BertConfig
        from transformers import BertModel
        import numpy
	

        model = transformers.BertModel(transformers.BertConfig(num_hidden_layers=6, hidden_size=512,
                                                 intermediate_size=2048, num_attention_heads=8))
        
        input_shape = (1,128)
        input_name = 'input_ids'
        input_dtype = 'int64'
        A = torch.randint(10000, input_shape)
        model.eval()
        scripted_model = torch.jit.trace(model, [A], strict=False)
        shape_list = [
            (i.debugName().split(".")[0], i.type().sizes())
            for i in list(scripted_model.graph.inputs())[1:]
        ]

        mod, params = relay.frontend.from_pytorch(scripted_model, shape_list, default_dtype="float32")
        
        mod = relay.transform.FastMath()(mod)
        mod = relay.transform.CombineParallelBatchMatmul()(mod)
        
        input_shape = numpy.random.randint(0, 2, size=(1, 128))
        output_shape = numpy.random.randint(0, 2, size=(1, 128))
    elif name == "bert_base":
        from transformers import BertTokenizer
        from transformers import BertConfig
        from transformers import BertModel
        import numpy
	

        model = transformers.BertModel(transformers.BertConfig(num_hidden_layers=12, hidden_size=768,
                                                 intermediate_size=3072, num_attention_heads=12))
        
        input_shape = (1,128)
        input_name = 'input_ids'
        input_dtype = 'int64'
        A = torch.randint(10000, input_shape)
        model.eval()
        scripted_model = torch.jit.trace(model, [A], strict=False)
        shape_list = [
            (i.debugName().split(".")[0], i.type().sizes())
            for i in list(scripted_model.graph.inputs())[1:]
        ]

        mod, params = relay.frontend.from_pytorch(scripted_model, shape_list, default_dtype="float32")
        
        mod = relay.transform.FastMath()(mod)
        mod = relay.transform.CombineParallelBatchMatmul()(mod)
        
        input_shape = numpy.random.randint(0, 2, size=(1, 128))
        output_shape = numpy.random.randint(0, 2, size=(1, 128))
    elif name == "squeezenet_v1.0":
        mod, params = relay.testing.squeezenet.get_workload(
            batch_size=batch_size,
            version="1.0",
            dtype=dtype,
        )
        if layout == "NHWC":
            desired_layouts = {"nn.conv2d": ["NHWC", "default"]}
            seq = tvm.transform.Sequential(
                [
                    relay.transform.RemoveUnusedFunctions(),
                    relay.transform.ConvertLayout(desired_layouts),
                ]
            )
            with tvm.transform.PassContext(opt_level=3):
                mod = seq(mod)
    elif name == "inception_v3":
        input_shape = (batch_size, 3, 299, 299)
        mod, params = relay.testing.inception_v3.get_workload(batch_size=batch_size, dtype=dtype)
    elif name == "efficientnet":

        block = net = glcv2_get_model("EfficientNet_B0", pretrained=True)
        mod, params = relay.frontend.from_mxnet(
            block, shape={"data": (batch_size, 3, 224, 224)}, dtype=dtype
        )
        net = mod["main"]
        net = relay.Function(
            net.params, relay.nn.softmax(net.body), None, net.type_params, net.attrs
        )
        mod = tvm.IRModule.from_expr(net)
        if layout == "NHWC":
            desired_layouts = {"nn.conv2d": ["NHWC", "default"]}
            seq = tvm.transform.Sequential(
                [
                    relay.transform.RemoveUnusedFunctions(),
                    relay.transform.ConvertLayout(desired_layouts),
                ]
            )
            with tvm.transform.PassContext(opt_level=3):
                mod = seq(mod)
    elif name == "mxnet":
        # an example for mxnet model
        block = get_model("resnet18_v1", pretrained=True)
        mod, params = relay.frontend.from_mxnet(block, shape={"data": input_shape}, dtype=dtype)
        net = mod["main"]
        net = relay.Function(
            net.params, relay.nn.softmax(net.body), None, net.type_params, net.attrs
        )
        mod = tvm.IRModule.from_expr(net)
    else:
        raise ValueError("Unsupported network: " + name)

    return mod, params, input_shape, output_shape
