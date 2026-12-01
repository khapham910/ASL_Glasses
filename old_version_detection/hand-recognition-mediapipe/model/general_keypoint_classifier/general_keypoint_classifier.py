#!/usr/bin/env python
# -*- coding: utf-8 -*-

import numpy as np
import tensorflow as tf  # or tflite_runtime.interpreter if that is what you use


class GeneralKeyPointClassifier(object):
    """
    Wrapper around a TFLite model for general hand-sign classification
    (e.g. 'hello', 'goodbye', 'friend', 'I love you', etc.).

    Input is the same pre-processed landmark_list you already use
    for KeyPointClassifier in the alphabet mode.
    """

    def __init__(
        self,
        model_path='model/general_keypoint_classifier/keypoint_classifier.tflite',
        num_threads=1,
    ):
        # Load TFLite interpreter
        self.interpreter = tf.lite.Interpreter(
            model_path=model_path,
            num_threads=num_threads
        )
        self.interpreter.allocate_tensors()

        # Cache input / output tensor info
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

    def __call__(self, landmark_list):
        """
        Run inference on a single pre-processed landmark_list.

        landmark_list: 1D list/array of floats (same format you pass
        into KeyPointClassifier).

        Returns: integer class index (0, 1, 2, ...)
        """
        # Convert to np.float32 and shape to (1, N)
        input_data = np.array(landmark_list, dtype=np.float32)
        input_data = input_data.reshape(1, -1)

        # Feed into TFLite model
        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        self.interpreter.invoke()

        # Read output and take argmax
        output_data = self.interpreter.get_tensor(self.output_details[0]['index'])
        result_index = int(np.argmax(np.squeeze(output_data)))

        return result_index
