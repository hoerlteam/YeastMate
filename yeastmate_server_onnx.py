"""
YeastMate detection server using the ONNX export (onnxruntime + numpy, no torch needed).
Drop-in replacement for yeastmate_server.py: same endpoints, request and response format.

Needs the exported model, by default models/yeastmate.onnx; export it with (needs torch):
    pip install yeastmatedetector[onnx]
    python -c "from yeastmatedetector.onnx_model import export_onnx; export_onnx('yeastmatedetector/configs/yeastmate.yaml', 'models/yeastmate.onnx')"
(see also examples/onnx_export.ipynb)
"""
import argparse
import base64
import json
import logging
import os
import platform
import sys
from http import HTTPStatus
from io import BytesIO

# prevent ugly errors on Windows when we quit with Ctrl-C
# see https://stackoverflow.com/questions/15457786/ctrl-c-crashes-python-after-importing-scipy-stats
if platform.system() == 'Windows':
    os.environ['FOR_DISABLE_CONSOLE_CTRL_HANDLER'] = '1'

import numpy as np
import onnxruntime as ort
from flask import Flask, request
from tifffile import imread
from tifffile import imwrite as imsave
from waitress import serve

from yeastmatedetector import __version__ as yeastmate_version
from yeastmatedetector.onnx_model import OnnxPredictor


def select_providers(use_gpu, gpu_index):
    # CoreML (Apple GPU / Neural Engine) does not work with this model (dynamic, sometimes empty tensors),
    # so on Macs this is CPU only. CUDA is untested.
    if use_gpu:
        if 'CUDAExecutionProvider' in ort.get_available_providers():
            return [('CUDAExecutionProvider', {'device_id': gpu_index}), 'CPUExecutionProvider']
        logging.warning(f'GPU:{gpu_index} is not available (needs onnxruntime-gpu with CUDA), falling back to CPU detection.')
    return ['CPUExecutionProvider']


if __name__ == '__main__':

    argparser = argparse.ArgumentParser()
    argparser.add_argument('--gpu', action='store_true', help='use CUDA via onnxruntime-gpu if available (untested)')
    argparser.add_argument('--gpu_index', type=int, default=0)
    argparser.add_argument('--port', type=int, default=11005)
    argparser.add_argument('--config', type=str, default=os.path.join(os.path.split(__file__)[0], 'yeastmatedetector/configs/yeastmate.yaml'))
    argparser.add_argument('--model', type=str, default=os.path.join(os.path.split(__file__)[0], 'models/yeastmate.onnx'))
    args = argparser.parse_args()

    if not os.path.exists(args.model):
        sys.exit(f'ONNX model {args.model} not found. Export it first, see the top of {os.path.basename(__file__)}.')

    # init app
    app = Flask(__name__)

    # setup predictor with given config (postprocessing settings) and ONNX model
    pred = OnnxPredictor(args.model, args.config, providers=select_providers(args.gpu, args.gpu_index))

    @app.route('/status', methods=['GET'])
    def get_status():
        # simple endpoint to check if server is running
        return {
            'name': 'YeastMate',
            'version': yeastmate_version
        }, HTTPStatus.OK

    @app.route('/predict', methods=['POST'])
    def predict_endpoint():

        # check that we actually received a valid multipart request
        if not ('annotations' in request.files and 'image' in request.files):
            return '', HTTPStatus.BAD_REQUEST

        try:
            # read thresholds and image from request
            # (image is expected to be normalized by the client already)
            threshs = json.load(request.files['annotations'])
            img = imread(request.files['image']).astype(np.float32)

            # run network and postprocessing
            things, mask = pred.predict(img, score_thresholds=threshs)

            # encode mask image as base64
            maskbytes = BytesIO()
            imsave(maskbytes, mask)
            mask_data = base64.b64encode(maskbytes.getvalue())

            # make sure boxes are JSON-serializable
            for v in things.values():
                v['box'] = tuple(map(float, v['box']))

        # something went wrong on the server side
        except Exception as e:
            logging.exception(e)
            return '', HTTPStatus.INTERNAL_SERVER_ERROR

        return {"detections": things, "mask": mask_data.decode('utf-8')}, HTTPStatus.OK

    # run server, listen for external connections as well
    print(f'Running YeastMate detection server (ONNX, {pred.session.get_providers()[0]}) on port {args.port}. Press Ctrl-C to quit.', flush=True)
    serve(app, host='0.0.0.0', port=args.port)
    print('Shutting down...')
