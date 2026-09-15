#!/usr/bin/env python
# -*- coding: utf-8 -*-
import numpy as np
import tensorflow as tf


class JZMotionClassifier(object):
    def __init__(
        self,
        model_path='model/jz_motion_classifier/jz_classifier.tflite',
        score_th=0.5,
        invalid_value=-1,
        num_threads=1,
    ):
        """
        model_path    : path to your .tflite file
        score_th      : minimum probability to accept a class
        invalid_value : what to return if confidence < score_th
        num_threads   : TFLite interpreter threads
        """
        self.interpreter = tf.lite.Interpreter(
            model_path=model_path,
            num_threads=num_threads
        )
        self.interpreter.allocate_tensors()

        # Cache I/O tensor metadata (same pattern as author)
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        self.score_th = score_th
        self.invalid_value = invalid_value

    def __call__(self, feature_vector):
        """
        feature_vector: 1D list/np.array of length 64
                        (32 points * 2 coords) from path_to_feature()

        Returns:
            class_index (int): 0, 1, ... or invalid_value if low confidence
        """
        # Ensure shape (1, 64) and float32
        x = np.array([feature_vector], dtype=np.float32)

        input_index = self.input_details[0]['index']
        self.interpreter.set_tensor(input_index, x)
        self.interpreter.invoke()

        output_index = self.output_details[0]['index']
        result = self.interpreter.get_tensor(output_index)  # shape (1, num_classes)

        probs = np.squeeze(result)          # shape (num_classes,)
        class_id = int(np.argmax(probs))    # best class

        if probs[class_id] < self.score_th:
            return self.invalid_value

        return class_id
