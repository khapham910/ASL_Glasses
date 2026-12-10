"""Letters to sentence pipeline for the ASL reader (RQ1).

Pure Python: no OpenCV, MediaPipe or camera code, so every part can be
tested on scripted input and replayed on recorded clips.

    camera frame -> letter + confidence (letter model, outside this package)
                 -> Stabiliser      one sign becomes one letter
                 -> BounceDetector  sideways bounce repeats the letter (double letters)
                 -> Segmenter       letters into words, words into a sentence
                 -> correction      merge wrong word breaks, fix known letter mistakes
"""
from .stabiliser import Stabiliser
from .bounce import BounceDetector, palm_length
from .trie import Trie
from .correction import candidates, correct_word, merge_pieces, finalize
from .segmenter import Segmenter
from .pipeline import Pipeline, Settings
