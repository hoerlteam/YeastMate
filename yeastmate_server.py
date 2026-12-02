import json
import base64
import logging
import os
from io import BytesIO
from http import HTTPStatus
import argparse
import platform

# prevent ugly errors on Windows when we quit with Ctrl-C
# see https://stackoverflow.com/questions/15457786/ctrl-c-crashes-python-after-importing-scipy-stats
if platform.system() == 'Windows':
    os.environ['FOR_DISABLE_CONSOLE_CTRL_HANDLER'] = '1'

import torch
import numpy as np
from flask import Flask, request
from waitress import serve
from tifffile import imread
from tifffile import imwrite as imsave
from yeastmatedetector import __version__ as yeastmate_version
from yeastmatedetector.inference import YeastMatePredictor


def select_device(use_gpu, gpu_index):
    if not use_gpu:
        return torch.device('cpu')
    # check if we have a CUDA GPU and the specified GPU index is valid
    if torch.cuda.is_available() and torch.cuda.device_count() > gpu_index:
        return torch.device(f'cuda:{gpu_index}')
    # Apple Silicon GPU (MPS); getattr guards older torch versions without torch.backends.mps
    if getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
        return torch.device('mps')
    logging.warning(f'GPU:{gpu_index} is not available, falling back to CPU detection.')
    return torch.device('cpu')


if __name__ == '__main__':

    argparser = argparse.ArgumentParser()
    argparser.add_argument('--gpu', action='store_true')
    argparser.add_argument('--gpu_index', type=int, default=0)
    argparser.add_argument('--port', type=int, default=11005)
    argparser.add_argument('--config', type=str, default=os.path.join(os.path.split(__file__)[0], 'yeastmatedetector/configs/yeastmate.yaml'))
    argparser.add_argument('--model', type=str, default=os.path.join(os.path.split(__file__)[0], 'models/yeastmate_weights.pth'))

    args = argparser.parse_args()

    # init app
    app = Flask(__name__)

    # setup predictor with given config, model on GPU (CUDA or Apple Silicon MPS) or CPU
    pred = YeastMatePredictor(args.config, args.model, device=select_device(args.gpu, args.gpu_index))

    @app.route('/status', methods=['GET'])
    def get_status():
        # simple endpoint to check if server is running
        # also get some simple stats
        return {
            'name': 'YeastMate',
            'version': yeastmate_version
        }, HTTPStatus.OK

    @app.route('/predict', methods=['POST'])
    def predict():

        # check that we actually received a valid multipart request
        if not ('annotations' in request.files and 'image' in request.files):
            return '', HTTPStatus.BAD_REQUEST

        try:
            # read thresholds from request
            threshs = json.load(request.files['annotations'])

            # read image from request
            # (normalized and rescaled by the client already)
            img = imread(request.files['image'])
            img = img.astype(np.float32)

            # run network and postprocessing (settings from config)
            things, mask = pred.predict(img, score_thresholds=threshs)

            # encode mask image as base64
            maskbytes = BytesIO()
            imsave(maskbytes, mask)
            mask_data = base64.b64encode(maskbytes.getvalue())

            # box is still tuple of np.float32
            # convert to tuple of standard float so it is JSON-serializeable
            # TODO: fix upstream
            for v in things.values():
                v['box'] = tuple(map(float, v['box']))

        # something went wrong on the server side
        # TODO: more fine-grained error handling?
        except Exception as e:
            logging.exception(e)
            return '', HTTPStatus.INTERNAL_SERVER_ERROR

        # return with 200
        return {"detections": things, "mask": mask_data.decode('utf-8')}, HTTPStatus.OK

    # run server, listen for external connections as well
    # TODO: make port settable
    # app.run(host='0.0.0.0', port=args.port, debug=False)
    print(f'Running YeastMate detection server ({pred.device}) on port {args.port}. Press Ctrl-C to quit.')

    serve(app, host='0.0.0.0', port=args.port)

    print('Shutting down...')
